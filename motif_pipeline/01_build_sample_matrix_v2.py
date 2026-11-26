#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
01_build_sample_matrix.py  —  路线 B 的地基（v2：支持 Data4 基线分组 + 剔除未定组样本）
================================================================
从每个受试者的 *_sample_top600_fusion.txt 重建"样本 × motif"的 z_fusion 矩阵，
按队列输出 X_<cohort>.csv（行=样本, 列=motif, 值=zscore_fusion）与
y_<cohort>.csv（sample_id, group ∈ {ASD, CTRL}）。

v2 改动（2026-10，Data4 基线修正）：
  (1) COHORTS 支持 label_dir：分组表 A.txt/C.txt 可从指定子目录读取。
      Data4 指向 DATA4_Kang2017/baseline/（由 00d_data4_baseline_labels.py 生成），
      即每位受试者只保留 1 个干预前基线 run。
  (2) 未匹配到分组的样本【直接剔除】，不再写入 X/y。
      旧版会把它们以 group=NaN 写入 y；而 04_lodo 中 (y=="ASD").astype(int) 会把 NaN
      当成 CTRL。缩小 A/C 后若不剔除，非基线 run 会被误算为对照。
  (3) 设 MIN_GROUP_N 下限，样本过少时给出警告。

设计要点（沿用）：
  - 分组【只信 A.txt / C.txt】；不读 SraRunTable。
  - 缺失填 0（与论文 missing→0 一致），另存一份"缺失=NaN"版本备用。
  - 打印 QC：每队列每组样本数、矩阵维度、稀疏度、跨样本 motif 覆盖分布。

用法：python 01_build_sample_matrix.py
输出：OUT_DIR/{X_<cohort>.csv, X_<cohort>_NA.csv, y_<cohort>.csv, matrix_QC.csv}
"""

from pathlib import Path
import glob
import numpy as np
import pandas as pd

# ========================== 配置区（改这里）==========================
BASE = Path("/mnt/hpc/home/liyafei/06_Sena/ASD")      # ASD 根目录
RESULTS = Path("/mnt/hpc/home/liyafei/06_Sena/dealmortifs/results")
OUT_DIR = RESULTS / "pathB_matrix"        # 矩阵留子目录（建议先备份旧版 pathB_matrix_v25/）
FLAT    = RESULTS                          # 汇总表平铺
OUT_DIR.mkdir(parents=True, exist_ok=True)

FUSION_GLOB = "*_sample_top600_fusion.txt"
VALUE_COL   = "zscore_fusion"
SAMPLE_FROM_FILENAME = lambda fn: Path(fn).name.split("_")[0]  # SRRxxxx_...→SRRxxxx
MIN_GROUP_N = 10                                              # 每组样本数低于此值时警告

# dir       = 库根目录（含 resultA/ resultC/）
# label_dir = A.txt/C.txt 所在目录（缺省 = dir）
COHORTS = {
    "data2": dict(dir=BASE/"DATA2_PRJNA644763"),
    "data3": dict(dir=BASE/"DATA3_Son2015"),
    "data4": dict(dir=BASE/"DATA4_Kang2017",
                  label_dir=BASE/"DATA4_Kang2017"/"baseline"),   # ← 基线分组
    "data5": dict(dir=BASE/"DATA5_Evans2022"),
}
# ===================================================================


def _load_AC_labels(label_dir: Path) -> dict:
    """读 A.txt(→ASD) / C.txt(→CTRL)，返回 {SRR: 'ASD'/'CTRL'}。"""
    label_dir = Path(label_dir)
    def _read(name, grp):
        m = {}
        for cand in [label_dir/name, label_dir/"data-example"/name, label_dir/"过程文件"/name]:
            if cand.exists():
                with open(cand) as f:
                    for line in f:
                        tok = line.strip().split()[0] if line.strip() else ""
                        srr = tok.split(".")[0]
                        if srr:
                            m[srr] = grp
                print(f"   [label] 读取 {cand}")
                break
        else:
            raise FileNotFoundError(f"找不到 {name}（label_dir={label_dir}）")
        return m
    a = _read("A.txt", "ASD")
    c = _read("C.txt", "CTRL")
    both = set(a) & set(c)
    if both:
        raise ValueError(f"{len(both)} 个样本同时出现在 A.txt 与 C.txt: {sorted(both)[:5]}")
    lab = {**a, **c}
    print(f"   [label] A.txt→ASD={len(a)}, C.txt→CTRL={len(c)}")
    return lab


def _collect_sample_files(roots):
    files = []
    for r in roots:
        r = Path(r)
        if r.exists():
            files += sorted(glob.glob(str(r / FUSION_GLOB)))
    seen, uniq = set(), []
    for f in files:
        sid = SAMPLE_FROM_FILENAME(f)
        if sid not in seen:
            seen.add(sid); uniq.append(f)
    return uniq


def build_cohort(cohort, cfg):
    print(f"\n===== {cohort} =====")
    cohort_dir = Path(cfg["dir"])
    files = _collect_sample_files([cohort_dir/"resultA", cohort_dir/"resultC"])
    print(f"   发现 per-sample 文件: {len(files)}")
    if not files:
        print(f"   [SKIP] {cohort} 没有样本文件"); return None

    lab_map = _load_AC_labels(cfg.get("label_dir", cohort_dir))

    series_list, groups, kept_ids, dropped = [], [], [], []
    for f in files:
        sid = SAMPLE_FROM_FILENAME(f)
        grp = lab_map.get(sid)
        if grp is None:                       # v2：未定组 → 剔除
            dropped.append(sid); continue
        try:
            df = pd.read_csv(f, sep="\t", usecols=["motif", VALUE_COL])
        except Exception as e:
            print(f"   [WARN] 读失败 {Path(f).name}: {e}"); continue
        df[VALUE_COL] = pd.to_numeric(df[VALUE_COL], errors="coerce")
        s = (df.sort_values(VALUE_COL, ascending=False)
               .drop_duplicates("motif", keep="first")
               .set_index("motif")[VALUE_COL])
        s.name = sid
        series_list.append(s); kept_ids.append(sid); groups.append(grp)

    missing_files = sorted(set(lab_map) - set(kept_ids))
    X = pd.concat(series_list, axis=1).T
    X.index.name = "sample_id"
    y = pd.DataFrame({"sample_id": kept_ids, "group": groups}).set_index("sample_id")

    n_asd, n_ctrl = int((y.group == "ASD").sum()), int((y.group == "CTRL").sum())
    coverage = X.notna().mean(axis=0)
    print(f"   矩阵: {X.shape[0]} 样本 × {X.shape[1]} motif | ASD={n_asd} CTRL={n_ctrl}")
    print(f"   剔除(不在分组表中)={len(dropped)} | 分组表中但缺结果文件={len(missing_files)}")
    if missing_files:
        print(f"   [注意] 缺结果文件示例: {missing_files[:8]}")
    if min(n_asd, n_ctrl) < MIN_GROUP_N:
        print(f"   [警告] 某组样本数 < {MIN_GROUP_N}，效应量 CI 会很宽，元分析权重很低。")
    print(f"   motif 覆盖率中位={coverage.median():.2f}; ≥20%样本出现的 motif={(coverage>=0.2).sum()}")

    X.fillna(0.0).to_csv(OUT_DIR / f"X_{cohort}.csv")
    X.to_csv(OUT_DIR / f"X_{cohort}_NA.csv")
    y.to_csv(OUT_DIR / f"y_{cohort}.csv")
    print(f"   [OK] 写出 X_{cohort}.csv / X_{cohort}_NA.csv / y_{cohort}.csv")

    return dict(cohort=cohort, n_samples=X.shape[0], n_motifs=X.shape[1],
                n_asd=n_asd, n_ctrl=n_ctrl, n_dropped_unlabeled=len(dropped),
                n_label_missing_file=len(missing_files),
                motif_cov_median=float(coverage.median()),
                n_motif_cov20=int((coverage >= 0.2).sum()))


def _disjointness_check():
    ids = {}
    for cohort in COHORTS:
        p = OUT_DIR / f"y_{cohort}.csv"
        if p.exists():
            ids[cohort] = set(pd.read_csv(p)["sample_id"].astype(str))
    print("\n================ 样本互斥自检 ================")
    names, all_ok = list(ids), True
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ov = ids[names[i]] & ids[names[j]]
            if ov: all_ok = False
            print(f"   {names[i]} ∩ {names[j]}: " + ("OK ✅" if not ov else f"⚠️ 重叠 {len(ov)}: {sorted(ov)[:5]}"))
    print("   → 四库样本完全互斥" if all_ok else "   → 存在重叠，请核查路径/label")


def main():
    qc = [r for r in (build_cohort(c, cfg) for c, cfg in COHORTS.items()) if r]
    if not qc:
        print("[DONE] 没有任何队列成功构建，请检查路径与 label 表。"); return
    qcdf = pd.DataFrame(qc)
    qcdf.to_csv(OUT_DIR / "matrix_QC.csv", index=False)
    qcdf.to_csv(FLAT / "tbl1_matrix_QC.csv", index=False)
    print("\n================ QC 汇总 ================")
    print(qcdf.to_string(index=False))
    _disjointness_check()
    print(f"\n[DONE] 全部输出在: {OUT_DIR}")


if __name__ == "__main__":
    main()
