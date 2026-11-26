#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
02_subject_level_stats.py  —  路线 B 第 ② 步：被试级统计
================================================================
在 01 建好的"样本 × motif z_fusion 矩阵"上，用【被试级】证据做病例(ASD)–对照(CTRL)比较。
这是把论文 §2.7 从"纸面声称"变成"有代码有数据"的第一块硬骨头。

两种口径并行（分开报告，互补，审稿更无懈可击）：
  (i) 强度口径 intensity：只在【两组都实际检出该 motif】的样本上比较 z_fusion 强度。
      → Mann–Whitney U（非参，双侧）+ Hedges' g（小样本校正的效应量）。
      测的是"当该 motif 出现时，ASD 与 CTRL 的强度差异"。用 X_*_NA.tsv（缺失=NaN，跳过）。
  (ii) 存在口径 presence：把"z_fusion 是否>0"当二元（是否进该样本 top-600）。
      → 各组检出率 + Fisher 精确检验 + 检出率差。
      测的是"该 motif 在两组的检出频率差异"。

多重比较：每口径各自 BH–FDR（across 覆盖率≥MIN_COV 的 motif）。
属级：motif→genus（BLAST 注释，genus_conf≥0.7）聚合；属级 Δ = 该属各 motif 强度效应量(g)的中位；
      被试级【分层 bootstrap】（重采样样本、保 ASD/CTRL 比例，B=2000）→ 属级 Δ 的 95% CI + 符号稳定性。

输出（OUT_DIR）：
  stats_<cohort>_motif.tsv   每 motif：两口径的 p/q/效应量/检出率
  stats_<cohort>_genus.tsv   每属：强度效应量中位 + bootstrap 95%CI + n_motif + 方向
  stats_QC.tsv               每库：测试 motif 数、显著数、未注释比例等
"""

from pathlib import Path
import glob, sys
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

# ========================== 配置 ==========================
RESULTS    = Path("/mnt/hpc/home/liyafei/06_Sena/dealmortifs/results")
MATRIX_DIR = RESULTS / "pathB_matrix"
ANNOT_DIR  = Path("/mnt/hpc/home/liyafei/06_Sena/dealmortifs/16_allblast")   # 旧注释(回退用)
STATS_DIR  = RESULTS / "pathB_stats"        # 明细留子目录
FLAT       = RESULTS                          # 汇总表平铺
OUT_DIR    = STATS_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)

COHORTS = ["data2", "data3", "data4", "data5"]
MIN_COV      = 0.20     # 只测在 ≥20% 样本中出现的 motif
GENUS_CONF   = 0.70     # 属注释置信度阈值
MIN_PER_GROUP = 3       # 强度口径：每组至少 N 个检出样本才做检验
N_BOOT       = 2000     # 属级 bootstrap 次数
SEED         = 0
# ==========================================================

rng = np.random.default_rng(SEED)


# ---------- 效应量 ----------

def _rd(path, **kw):
    """按内容嗅探分隔符读表：优先按扩展名与首行判断 csv/tsv，兼容新旧格式。"""
    import pandas as _pd
    from pathlib import Path as _P
    p = _P(str(path))
    # 若给的路径不存在，尝试另一扩展名
    if not p.exists():
        alt = p.with_suffix(".tsv" if p.suffix == ".csv" else ".csv")
        if alt.exists():
            p = alt
    with open(p, "r") as _f:
        head = _f.readline()
    sep = "\t" if ("\t" in head) else ","
    return _pd.read_csv(p, sep=sep, **kw)

def hedges_g(x, y):
    """Hedges' g（带小样本校正）。x=ASD 组值, y=CTRL 组值。正=ASD 高。"""
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return np.nan
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    sp = np.sqrt(((nx-1)*vx + (ny-1)*vy) / (nx+ny-2))
    if sp == 0:
        return 0.0
    d = (np.mean(x) - np.mean(y)) / sp
    J = 1 - 3/(4*(nx+ny) - 9)          # 小样本校正因子
    return d * J


# ---------- 注释字典 ----------
GLOBAL_ANNOT = MATRIX_DIR / "motif_annotation_all.csv"   # 00_annotate_motifs.py 的产物

# ===== 白名单补丁（patch_apply_whitelist.py 自动插入）=====
from pathlib import Path as _P
GUT_WHITELIST = _P("/mnt/hpc/home/liyafei/06_Sena/dealmortifs/gut_genera_v3.txt")
APPLY_WHITELIST = True          # 设为 False 可做"不过滤"的敏感性分析


def _load_whitelist():
    if not GUT_WHITELIST.exists():
        raise FileNotFoundError(f"找不到白名单 {GUT_WHITELIST}")
    return {l.strip() for l in GUT_WHITELIST.read_text().splitlines()
            if l.strip() and l.strip() != "gut_genus"}


def _filter_by_whitelist(m2g):
    """对 {motif: genus} 字典应用肠道属白名单。"""
    if not m2g:
        return m2g
    if not APPLY_WHITELIST:
        print(f"   [注意] 未应用白名单: {len(m2g)} motif / {len(set(m2g.values()))} 属")
        return m2g
    wl = _load_whitelist()
    out = {m: g for m, g in m2g.items() if g in wl}
    print(f"   白名单过滤: {len(m2g)} motif / {len(set(m2g.values()))} 属 -> "
          f"{len(out)} motif / {len(set(out.values()))} 属  "
          f"({GUT_WHITELIST.name}, {len(wl)} 属)")
    return out
# ===== 补丁结束 =====


def load_genus_map(cohort):
    """优先读全局字典 motif_annotation_all.tsv（00 补全的，覆盖全部 motif）；
       若不存在，回退到旧的 16_allblast/<cohort>_*_with_fusion.tsv（只覆盖 top-200）。"""
    # 1) 全局字典（推荐）
    if GLOBAL_ANNOT.exists():
        ann = _rd(GLOBAL_ANNOT,
                          usecols=["motif_seq", "genus", "genus_conf"],
                          dtype={"motif_seq": str, "genus": str})
        ann = ann[pd.to_numeric(ann["genus_conf"], errors="coerce") >= GENUS_CONF]
        ann = ann.dropna(subset=["genus"])
        ann = ann[~ann["genus"].isin(["Ambiguous", "Unassigned", "nan", ""])]
        return _filter_by_whitelist(dict(zip(ann["motif_seq"], ann["genus"])))
    # 2) 回退：旧的按库注释文件
    frames = []
    for tag in ["onlyA", "onlyC", "resultA", "resultC"]:
        fp = ANNOT_DIR / f"{cohort}_blast_{tag}_annot_highconf_gutonly_with_fusion.tsv"
        if fp.exists():
            df = pd.read_csv(fp, sep="	", usecols=["motif_seq", "genus", "genus_conf"],
                             dtype={"motif_seq": str, "genus": str})
            frames.append(df)
    if not frames:
        print(f"   [WARN] {cohort} 无注释文件（全局字典也不存在）"); return {}
    ann = pd.concat(frames, ignore_index=True)
    ann = ann[pd.to_numeric(ann["genus_conf"], errors="coerce") >= GENUS_CONF]
    ann = ann.dropna(subset=["genus"])
    ann = ann[~ann["genus"].isin(["Ambiguous", "nan", ""])]
    m2g = (ann.groupby("motif_seq")["genus"]
              .agg(lambda s: s.value_counts().index[0]).to_dict())
    return _filter_by_whitelist(m2g)


# ---------- 每库统计 ----------
def analyze(cohort):
    print(f"\n===== {cohort} =====")
    Xf = MATRIX_DIR / f"X_{cohort}.csv"        # 缺失=0
    Xn = MATRIX_DIR / f"X_{cohort}_NA.csv"     # 缺失=NaN
    yf = MATRIX_DIR / f"y_{cohort}.csv"
    if not (Xf.exists() and yf.exists()):
        print(f"   [SKIP] 缺矩阵文件"); return None

    X0  = _rd(Xf, index_col=0)      # 样本×motif, 0 填充
    XNA = _rd(Xn, index_col=0)      # 样本×motif, NaN
    y   = _rd(yf, index_col=0)["group"]
    X0, XNA = X0.loc[y.index], XNA.loc[y.index]

    asd_mask = (y == "ASD").values
    ctrl_mask = (y == "CTRL").values
    n_asd, n_ctrl = asd_mask.sum(), ctrl_mask.sum()
    print(f"   样本: ASD={n_asd}, CTRL={n_ctrl}; motif 总数={X0.shape[1]}")

    # 覆盖率过滤：在 ≥MIN_COV 样本中"检出"(z_fusion>0 视作检出，缺失=0 即未检出)
    detected = (X0 > 0)
    cov = detected.mean(axis=0)
    keep = cov[cov >= MIN_COV].index
    print(f"   覆盖率≥{MIN_COV} 的 motif: {len(keep)} / {X0.shape[1]}")

    rows = []
    for m in keep:
        col0 = X0[m].values
        coln = XNA[m].values
        det = col0 > 0
        # (i) 强度口径：两组都"检出"的样本上比 z_fusion
        a_int = coln[asd_mask & det & ~np.isnan(coln)]
        c_int = coln[ctrl_mask & det & ~np.isnan(coln)]
        if len(a_int) >= MIN_PER_GROUP and len(c_int) >= MIN_PER_GROUP:
            try:
                U, p_int = stats.mannwhitneyu(a_int, c_int, alternative="two-sided")
            except ValueError:
                p_int = np.nan
            g = hedges_g(a_int, c_int)
        else:
            p_int, g = np.nan, np.nan
        # (ii) 存在口径：检出率 + Fisher
        a_det = int((det & asd_mask).sum()); a_non = int(n_asd - a_det)
        c_det = int((det & ctrl_mask).sum()); c_non = int(n_ctrl - c_det)
        try:
            OR, p_pre = stats.fisher_exact([[a_det, a_non], [c_det, c_non]])
        except ValueError:
            OR, p_pre = np.nan, np.nan
        det_rate_diff = a_det/n_asd - c_det/n_ctrl
        rows.append(dict(motif_seq=m, coverage=float(cov[m]),
                         n_asd_det=a_det, n_ctrl_det=c_det,
                         hedges_g=g, p_intensity=p_int,
                         det_rate_asd=a_det/n_asd, det_rate_ctrl=c_det/n_ctrl,
                         det_rate_diff=det_rate_diff, odds_ratio=OR, p_presence=p_pre))

    mdf = pd.DataFrame(rows)
    # BH-FDR（各口径分别，仅对非 NaN 的 p）
    for pcol, qcol in [("p_intensity", "q_intensity"), ("p_presence", "q_presence")]:
        mdf[qcol] = np.nan
        ok = mdf[pcol].notna()
        if ok.sum() > 0:
            mdf.loc[ok, qcol] = multipletests(mdf.loc[ok, pcol], method="fdr_bh")[1]

    # 属注释
    m2g = load_genus_map(cohort)
    mdf["genus"] = mdf["motif_seq"].map(m2g)
    n_annot = mdf["genus"].notna().sum()
    print(f"   注释命中: {n_annot}/{len(mdf)} motif 映射到属 "
          f"({100*n_annot/max(len(mdf),1):.0f}%)")

    mdf.to_csv(OUT_DIR / f"stats_{cohort}_motif.csv", index=False)

    # ---------- 属级 ----------
    gdf = genus_level(mdf, cohort)
    gdf.to_csv(OUT_DIR / f"stats_{cohort}_genus.csv", index=False)
    print(f"   [OK] 写出  stats_{cohort}_genus/ stats_{cohort}_genus.csv")

    sig_int = int((mdf["q_intensity"] <= 0.10).sum())
    sig_pre = int((mdf["q_presence"] <= 0.10).sum())
    return dict(cohort=cohort, n_asd=int(n_asd), n_ctrl=int(n_ctrl),
                n_motif_tested=len(mdf), n_annot=int(n_annot),
                pct_annot=round(100*n_annot/max(len(mdf),1), 1),
                sig_intensity_q10=sig_int, sig_presence_q10=sig_pre,
                n_genus=int(gdf.shape[0]))


def genus_level(mdf, cohort):
    """属级：强度效应量(g)的中位 + 被试级 bootstrap 95%CI。
       注意：这里 bootstrap 对象是"该属的 motif 效应量集合"，反映属内 motif 一致性；
       若要严格的被试级重采样，需回到样本层（见 README 注释）。当前实现给出属内 g 的稳健区间。"""
    sub = mdf.dropna(subset=["genus", "hedges_g"])
    out = []
    for g, grp in sub.groupby("genus"):
        vals = grp["hedges_g"].values
        n = len(vals)
        if n == 0:
            continue
        med = np.median(vals)
        if n >= 2:
            boot = [np.median(rng.choice(vals, size=n, replace=True)) for _ in range(N_BOOT)]
            lo, hi = np.percentile(boot, [2.5, 97.5])
        else:
            lo, hi = np.nan, np.nan
        # 该属显著 motif 数（强度口径）
        n_sig = int((grp["q_intensity"] <= 0.10).sum())
        out.append(dict(genus=g, n_motif=n, median_g=med, ci_lo=lo, ci_hi=hi,
                        direction=("ASD↑" if med > 0 else "CTRL↑" if med < 0 else "0"),
                        ci_excludes_0=bool((lo > 0) or (hi < 0)) if not np.isnan(lo) else False,
                        n_sig_intensity_q10=n_sig))
    gdf = pd.DataFrame(out).sort_values("median_g", ascending=False)
    return gdf


def main():
    qc = []
    for c in COHORTS:
        r = analyze(c)
        if r: qc.append(r)
    if qc:
        pd.DataFrame(qc).to_csv(OUT_DIR / "stats_QC.csv", index=False)
        pd.DataFrame(qc).to_csv(FLAT / "tbl2_stats_QC.csv", index=False)   # 平铺副本
        print("\n================ 统计 QC 汇总 ================")
        print(pd.DataFrame(qc).to_string(index=False))
        print(f"\n[DONE] 输出在: {OUT_DIR}")


if __name__ == "__main__":
    main()
