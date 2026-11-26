#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
02b_genus_subject_bootstrap.py  —  属级【真·被试级】bootstrap CI   (v2, 2026-10-10)
================================================================
为什么需要：02 里的属级 CI 是"对该属的 motif 效应量重采样"，反映的是属内 motif 一致性，
   不是病例/对照【受试者】抽样的不确定性 —— motif 多的属 CI 会虚窄，容易假显著。
   本脚本改成正确做法：重采样【样本】（分层保 ASD/CTRL 比例）→ 每次重算该属所有 motif 的
   Hedges' g → 取属中位 → B 次得到属级中位 g 的被试级 95% CI。

v2 改动：
  (1) 每个队列使用【独立固定的随机种子】(SEED + 队列序号)。
      旧版四个队列共用一个随机数流：前一个队列样本数一变（如 Data4 改为基线 18/20），
      后面队列（Data5）的 bootstrap 抽样也跟着变，导致 Data5 结果在数据未变时也会漂移。
  (2) 关键属汇总表加入 Alistipes / Eubacterium / Megamonas / Clostridium。

输出：../pathB_stats/stats_<cohort>_genus_subjboot.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd

RESULTS    = Path("/mnt/hpc/home/liyafei/06_Sena/dealmortifs/results")
MATRIX_DIR = RESULTS / "pathB_matrix"
STATS_DIR  = RESULTS / "pathB_stats"
GLOBAL_ANNOT = MATRIX_DIR / "motif_annotation_all.csv"
# v3 改动：应用肠道属白名单（Methods §2.5 已这样描述，但旧代码从未执行）
GUT_WHITELIST = Path("/mnt/hpc/home/liyafei/06_Sena/dealmortifs/gut_genera_v3.txt")
APPLY_WHITELIST = True        # 设为 False 可做"不过滤"的敏感性分析

COHORTS = ["data2", "data3", "data4", "data5"]
MIN_COV = 0.20
GENUS_CONF = 0.70
MIN_PER_GROUP = 3
MIN_MOTIF_PER_GENUS = 2      # 属至少这么多 motif 才算 CI
N_BOOT = 2000
SEED = 0


def _rd(path, **kw):
    """按内容嗅探分隔符读表，兼容 csv/tsv。"""
    p = Path(str(path))
    if not p.exists():
        alt = p.with_suffix(".tsv" if p.suffix == ".csv" else ".csv")
        if alt.exists():
            p = alt
    with open(p, "r") as _f:
        head = _f.readline()
    return pd.read_csv(p, sep=("\t" if "\t" in head else ","), **kw)


def hedges_g_vec(Xa, Xc):
    """按列算 Hedges' g（可含 NaN）；任一组有效样本 < MIN_PER_GROUP → NaN。"""
    with np.errstate(invalid="ignore", divide="ignore"):
        na = (~np.isnan(Xa)).sum(0); nc = (~np.isnan(Xc)).sum(0)
        ma = np.nanmean(Xa, 0); mc = np.nanmean(Xc, 0)
        va = np.nanvar(Xa, 0, ddof=1); vc = np.nanvar(Xc, 0, ddof=1)
        sp = np.sqrt(((na-1)*va + (nc-1)*vc) / (na+nc-2))
        d = (ma - mc) / sp
        J = 1 - 3/(4*(na+nc) - 9)
        g = d * J
    g[(na < MIN_PER_GROUP) | (nc < MIN_PER_GROUP)] = np.nan
    g[sp == 0] = 0.0
    return g


def load_whitelist():
    if not GUT_WHITELIST.exists():
        raise FileNotFoundError(f"找不到白名单 {GUT_WHITELIST}")
    return {l.strip() for l in GUT_WHITELIST.read_text().splitlines()
            if l.strip() and l.strip() != "gut_genus"}


def load_annot():
    ann = _rd(GLOBAL_ANNOT, usecols=["motif_seq", "genus", "genus_conf"],
              dtype={"motif_seq": str, "genus": str})
    ann = ann[pd.to_numeric(ann["genus_conf"], errors="coerce") >= GENUS_CONF]
    ann = ann[~ann["genus"].isin(["Ambiguous", "Unassigned", "nan", ""])].dropna(subset=["genus"])
    n_before, g_before = len(ann), ann["genus"].nunique()
    if APPLY_WHITELIST:
        wl = load_whitelist()
        ann = ann[ann["genus"].isin(wl)]
        print(f"   白名单过滤: {n_before} motif / {g_before} 属 → "
              f"{len(ann)} motif / {ann['genus'].nunique()} 属  ({GUT_WHITELIST.name}, {len(wl)} 属)")
    else:
        print(f"   [注意] 未应用白名单: {n_before} motif / {g_before} 属")
    return dict(zip(ann["motif_seq"], ann["genus"]))


def run_cohort(cohort, m2g, seed):
    rng = np.random.default_rng(seed)            # v2：每队列独立种子
    XNA = _rd(MATRIX_DIR / f"X_{cohort}_NA.csv", index_col=0)
    X0  = _rd(MATRIX_DIR / f"X_{cohort}.csv", index_col=0)
    y   = _rd(MATRIX_DIR / f"y_{cohort}.csv", index_col=0)["group"]
    XNA, X0 = XNA.loc[y.index], X0.loc[y.index]

    cov = (X0 > 0).mean(0)
    keep = [m for m in cov.index if cov[m] >= MIN_COV and m in m2g]
    XNA = XNA[keep].values
    genera = np.array([m2g[m] for m in keep])
    asd_idx = np.where((y == "ASD").values)[0]
    ctrl_idx = np.where((y == "CTRL").values)[0]

    uniq = pd.unique(genera)
    g_point = hedges_g_vec(XNA[asd_idx], XNA[ctrl_idx])

    boot_med = {gname: np.empty(N_BOOT) for gname in uniq}
    for b in range(N_BOOT):
        a = rng.choice(asd_idx, size=len(asd_idx), replace=True)
        c = rng.choice(ctrl_idx, size=len(ctrl_idx), replace=True)
        gb = hedges_g_vec(XNA[a], XNA[c])
        for gname in uniq:
            vals = gb[genera == gname]
            vals = vals[~np.isnan(vals)]
            boot_med[gname][b] = np.median(vals) if len(vals) else np.nan

    rows = []
    for gname in uniq:
        mask = genera == gname
        n_motif = int(mask.sum())
        pt_vals = g_point[mask]; pt_vals = pt_vals[~np.isnan(pt_vals)]
        if n_motif < MIN_MOTIF_PER_GENUS or len(pt_vals) == 0:
            continue
        med = float(np.median(pt_vals))
        bd = boot_med[gname]; bd = bd[~np.isnan(bd)]
        if len(bd) < N_BOOT * 0.5:
            lo = hi = np.nan
        else:
            lo, hi = np.percentile(bd, [2.5, 97.5])
        rows.append(dict(genus=gname, n_motif=n_motif, n_asd=len(asd_idx), n_ctrl=len(ctrl_idx),
                         median_g=round(med, 4),
                         subj_ci_lo=round(float(lo), 4) if not np.isnan(lo) else np.nan,
                         subj_ci_hi=round(float(hi), 4) if not np.isnan(hi) else np.nan,
                         direction=("ASD" if med > 0 else "CTRL"),
                         subj_ci_excludes_0=bool((lo > 0) or (hi < 0)) if not np.isnan(lo) else False))
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values("median_g", ascending=False)
    df.to_csv(STATS_DIR / f"stats_{cohort}_genus_subjboot.csv", index=False)
    print(f"   {cohort}: {len(df)} 属, CI(被试级)不跨0 的: {int(df['subj_ci_excludes_0'].sum())}  (seed={seed})")
    return df


def main():
    m2g = load_annot()
    print(f"注释字典: {len(m2g)} motif→genus")
    key = ["Bifidobacterium", "Alistipes", "Parabacteroides", "Akkermansia", "Bacteroides",
           "Faecalibacterium", "Roseburia", "Eubacterium", "Megamonas", "Clostridium",
           "Desulfovibrio", "Prevotella"]
    allc = {}
    for i, c in enumerate(COHORTS):
        print(f"\n===== {c} =====")
        allc[c] = run_cohort(c, m2g, seed=SEED + i)
    print("\n================ 关键属 · 被试级 CI · 跨库对照 ================")
    for g in key:
        line = f"{g:18}"
        for c in COHORTS:
            r = allc[c][allc[c]["genus"] == g]
            if len(r):
                r = r.iloc[0]
                star = "*" if r["subj_ci_excludes_0"] else " "
                line += f" | {c}:{r['median_g']:+.2f}{star}"
            else:
                line += f" | {c}:  --  "
        print(line)
    print("\n(* = 被试级 bootstrap 95%CI 不跨 0；-- = 该库无足够注释 motif)")
    print(f"[DONE] 输出: {STATS_DIR}/stats_*_genus_subjboot.csv")


if __name__ == "__main__":
    main()
