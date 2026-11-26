#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
01_build_sample_matrix.py  —  路线 B 的地基
================================================================
从每个受试者的 *_sample_top600_fusion.txt 重建"样本 × motif"的 z_fusion 矩阵，
按队列输出 X_<cohort>.csv（行=样本, 列=motif, 值=zscore_fusion）与
y_<cohort>.csv（sample_id, group ∈ {ASD, CTRL}）。

为什么要它：
  - dealmortifs 里用的 whole_fusion_A/C.txt 是"跨样本聚合平均"后的表，丢了被试维度，
    还出现了 data2≡data4 撞车。per-sample 文件是原始未污染的，用它重建可一次性解决两件事：
    (a) 恢复被试级维度 → 才能做 Wilcoxon / Hedges'g / 被试级 bootstrap / ComBat / LODO；
    (b) 绕开 data2 撞车（不再读被污染的聚合表）。

设计要点（稳健性）：
  - 分组【只信 A.txt / C.txt】：每个库根目录下手工整理的 A.txt(ASD 样本号) 与
    C.txt(CTRL 样本号) 是最可信的分组真值（与原始 resultA2C.py 一致）。不读 SraRunTable。
  - 收集 resultA/ 与 resultC/ 下所有 *_sample_top600_fusion.txt，按 A.txt/C.txt 赋组。
  - 缺失填 0（与论文 missing→0 一致），也另存一份"缺失=NaN"版本备用。
  - 打印 QC：每队列每组样本数、矩阵维度、稀疏度、跨样本 motif 覆盖分布。

用法：
  1) 编辑下面 COHORTS 配置（只需每个库的根目录 dir）。
  2) python 01_build_sample_matrix.py
输出：OUT_DIR/{X_<cohort>.csv, y_<cohort>.csv, matrix_QC.csv}
"""

from pathlib import Path
import glob, re, sys
import numpy as np
import pandas as pd

# ========================== 配置区（改这里）==========================
BASE = Path("/mnt/hpc/home/liyafei/06_Sena/ASD")      # ASD 根目录
RESULTS = Path("/mnt/hpc/home/liyafei/06_Sena/dealmortifs/results")
OUT_DIR = RESULTS / "pathB_matrix"        # 矩阵留子目录
FLAT    = RESULTS                          # 汇总表平铺
OUT_DIR.mkdir(parents=True, exist_ok=True)

FUSION_GLOB = "*_sample_top600_fusion.txt"            # per-sample 文件命名
VALUE_COL   = "zscore_fusion"                          # 用哪列做矩阵值
SAMPLE_FROM_FILENAME = lambda fn: Path(fn).name.split("_")[0]  # SRRxxxx_...→SRRxxxx

# 分组真值来源 = 每个库手工整理的 A.txt(ASD) / C.txt(CTRL)。
# 这与原始 resultA2C.py 的逻辑一致，是最可信的分组来源；不再读 SraRunTable。
# 每个队列：dir=库根目录（含 A.txt/C.txt 与 resultA/[resultC]）。
COHORTS = {
    "data2": dict(dir=BASE/"DATA2_PRJNA644763"),
    "data3": dict(dir=BASE/"DATA3_Son2015"),
    "data4": dict(dir=BASE/"DATA4_Kang2017"),
    "data5": dict(dir=BASE/"DATA5_Evans2022"),
}
# ===================================================================


def _load_AC_labels(cohort_dir: Path) -> dict:
    """读 A.txt(→ASD) / C.txt(→CTRL)，返回 {SRR: 'ASD'/'CTRL'}。
       样本号取每行第一个空白/点前的 token（兼容 'SRRxxxx' 与 'SRRxxxx.1'）。"""
    cohort_dir = Path(cohort_dir)
    def _read(name, grp):
        m = {}
        for cand in [cohort_dir/name, cohort_dir/"data-example"/name, cohort_dir/"过程文件"/name]:
            if cand.exists():
                with open(cand) as f:
                    for line in f:
                        tok = line.strip().split()[0] if line.strip() else ""
                        srr = tok.split(".")[0]           # SRRxxxx.1 → SRRxxxx
                        if srr:
                            m[srr] = grp
                break
        return m
    lab = {}
    lab.update(_read("A.txt", "ASD"))
    lab.update(_read("C.txt", "CTRL"))
    n_a = sum(v == "ASD" for v in lab.values())
    n_c = sum(v == "CTRL" for v in lab.values())
    print(f"   [label] A.txt→ASD={n_a}, C.txt→CTRL={n_c} (来源: A.txt/C.txt)")
    return lab


def _collect_sample_files(roots):
    files = []
    for r in roots:
        r = Path(r)
        if r.exists():
            files += sorted(glob.glob(str(r / FUSION_GLOB)))
    # 去重（同一 SRR 可能在多个目录出现，保留第一个）
    seen, uniq = set(), []
    for f in files:
        sid = SAMPLE_FROM_FILENAME(f)
        if sid not in seen:
            seen.add(sid); uniq.append(f)
    return uniq


def build_cohort(cohort, cfg):
    print(f"\n===== {cohort} =====")
    cohort_dir = Path(cfg["dir"])
    roots = [cohort_dir/"resultA", cohort_dir/"resultC"]
    files = _collect_sample_files(roots)
    print(f"   发现 per-sample 文件: {len(files)}")
    if not files:
        print(f"   [SKIP] {cohort} 没有样本文件"); return None

    lab_map = _load_AC_labels(cohort_dir)

    # 逐样本读 motif→value，拼成宽矩阵
    series_list, groups, kept_ids, dropped = [], [], [], []
    for f in files:
        sid = SAMPLE_FROM_FILENAME(f)
        grp = lab_map.get(sid, np.nan)
        try:
            df = pd.read_csv(f, sep="\t", usecols=["motif", VALUE_COL])
        except Exception as e:
            print(f"   [WARN] 读失败 {Path(f).name}: {e}"); continue
        df[VALUE_COL] = pd.to_numeric(df[VALUE_COL], errors="coerce")
        # 同一样本内若 motif 重复，保留 z 最大
        s = (df.sort_values(VALUE_COL, ascending=False)
               .drop_duplicates("motif", keep="first")
               .set_index("motif")[VALUE_COL])
        s.name = sid
        series_list.append(s); kept_ids.append(sid); groups.append(grp)
        if pd.isna(grp): dropped.append(sid)

    X = pd.concat(series_list, axis=1).T          # 行=样本, 列=motif
    X.index.name = "sample_id"
    y = pd.DataFrame({"sample_id": kept_ids, "group": groups}).set_index("sample_id")

    # QC
    n_asd  = (y["group"] == "ASD").sum()
    n_ctrl = (y["group"] == "CTRL").sum()
    n_unk  = y["group"].isna().sum()
    coverage = X.notna().mean(axis=0)             # 每个 motif 在多少比例样本出现
    print(f"   矩阵: {X.shape[0]} 样本 × {X.shape[1]} motif | "
          f"ASD={n_asd} CTRL={n_ctrl} 未定组={n_unk}")
    print(f"   motif 覆盖率中位={coverage.median():.2f}; "
          f"≥20%样本出现的 motif={ (coverage>=0.2).sum() }")
    if n_unk:
        print(f"   [注意] {n_unk} 个样本未匹配到分组（label 表缺该 SRR 或列没选对）。"
              f" 前几个: {dropped[:8]}")

    # 落盘：X 缺失=0（主用）；另存 NaN 版本供需要"仅共同 motif"的分析
    X_filled = X.fillna(0.0)
    X_filled.to_csv(OUT_DIR / f"X_{cohort}.csv")
    X.to_csv(OUT_DIR / f"X_{cohort}_NA.csv")
    y.to_csv(OUT_DIR / f"y_{cohort}.csv")
    print(f"   [OK] 写出 X_{cohort}.csv / X_{cohort}_NA.csv / y_{cohort}.csv")

    return dict(cohort=cohort, n_samples=X.shape[0], n_motifs=X.shape[1],
                n_asd=int(n_asd), n_ctrl=int(n_ctrl), n_unknown=int(n_unk),
                motif_cov_median=float(coverage.median()),
                n_motif_cov20=int((coverage>=0.2).sum()))


def _disjointness_check():
    """确认四个队列的样本 ID 两两不重叠（各库应为独立数据库）。"""
    ids = {}
    for cohort in COHORTS:
        p = OUT_DIR / f"y_{cohort}.csv"
        if p.exists():
            ids[cohort] = set(pd.read_csv(p)["sample_id"].astype(str))
    print("\n================ 样本互斥自检 ================")
    names = list(ids)
    all_ok = True
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            ov = ids[a] & ids[b]
            flag = "OK ✅" if not ov else f"⚠️ 重叠 {len(ov)} 个: {sorted(ov)[:5]}"
            if ov: all_ok = False
            print(f"   {a} ∩ {b}: {flag}")
    print("   → 四库样本完全互斥（独立数据库）" if all_ok
          else "   → 存在重叠，请核查是否路径/label 串了")


def main():
    qc = []
    for cohort, cfg in COHORTS.items():
        r = build_cohort(cohort, cfg)
        if r: qc.append(r)
    if qc:
        qcdf = pd.DataFrame(qc)
        qcdf.to_csv(OUT_DIR / "matrix_QC.csv", index=False)
        qcdf.to_csv(FLAT / "tbl1_matrix_QC.csv", index=False)   # 平铺副本
        print("\n================ QC 汇总 ================")
        print(qcdf.to_string(index=False))
        _disjointness_check()
        print(f"\n[DONE] 全部输出在: {OUT_DIR}")
    else:
        print("[DONE] 没有任何队列成功构建，请检查路径与 label 表。")


if __name__ == "__main__":
    main()
