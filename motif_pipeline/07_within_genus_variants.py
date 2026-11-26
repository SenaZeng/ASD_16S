#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
07_within_genus_variants.py  —  第 2 步：属内序列变体（motif）分析
================================================================
核心问题：跨队列“方向翻转/方向不一致”的属，是
   (i)  同一条序列变体（同一 30-mer）在不同队列方向相反？——“同一变体翻转”
   (ii) 不同队列由不同的序列变体主导，属级中位被成分差异拉向不同方向？——“变体组成不同”
   (iii) 属内 motif 本身就分成方向相反的两群，属级中位只是二者的平均？——“属内分裂”
回答这三个问题，就是本文“序列分辨率解释跨队列矛盾”这一创新点能否成立的直接证据。

输入（全部来自已有输出，无需重跑 DNABERT-2 / BLAST）：
  pathB_stats/stats_<cohort>_motif.csv        02 产出：每 motif 的 hedges_g / q_intensity / det_rate_diff / genus
  pathB_stats/stats_<cohort>_genus_subjboot.csv 02b 产出：属级中位 g 与被试级 CI（作对照）
  pathB_matrix/motif_annotation_all.csv        00 产出：species / sscinames_top1 / in_gut

输出（results/pathB_variants/）：
  A_motif_overlap_by_cohort.csv   各队列可检验 motif 的两两共享数（判断跨队列可比性，也决定第 3 步可行性）
  B_variant_motifs_long.csv       焦点属 × 队列 × motif 明细（含物种命中、在几个队列出现）
  C_variant_summary.csv           焦点属 × 队列：motif 数、正/负个数、显著正/负个数、中位 g、IQR、属内分裂指数
  D_shared_motifs_wide.csv        焦点属中出现在 ≥2 队列的 motif：各队列 g 并排 + 方向是否一致
  E_pairwise_decomposition.csv    焦点属 × 队列对：共享 motif vs 各自独有 motif 的中位 g（判断 i / ii）
  F_species_breakdown.csv         焦点属 × BLAST 物种命中 × 队列：中位 g
  fig_variants_<genus>.png        每个焦点属：各队列 motif 效应量散点，共享 motif 用连线连接
用法：python 07_within_genus_variants.py
"""
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS   = Path("/mnt/hpc/home/liyafei/06_Sena/dealmortifs/results")
STATS_DIR = RESULTS / "pathB_stats"
ANNOT     = RESULTS / "pathB_matrix" / "motif_annotation_all.csv"
OUT       = RESULTS / "pathB_variants"
OUT.mkdir(parents=True, exist_ok=True)

COHORTS = ["data2", "data3", "data4", "data5"]
FOCUS = ["Bifidobacterium", "Alistipes", "Bacteroides", "Parabacteroides", "Eubacterium"]
Q_SIG = 0.10            # motif 级显著阈值（强度口径 BH-q）
TOP_SPECIES = 6         # 作图时单独上色的物种数


def _rd(path, **kw):
    p = Path(str(path))
    if not p.exists():
        alt = p.with_suffix(".tsv" if p.suffix == ".csv" else ".csv")
        if alt.exists():
            p = alt
    with open(p) as f:
        head = f.readline()
    return pd.read_csv(p, sep=("\t" if "\t" in head else ","), **kw)


def load():
    ann = _rd(ANNOT, dtype={"motif_seq": str})
    keep = [c for c in ["motif_seq", "species", "sscinames_top1", "pident_top1", "in_gut"] if c in ann.columns]
    ann = ann[keep].drop_duplicates("motif_seq")
    if "sscinames_top1" in ann.columns:
        ann["species_hit"] = ann["sscinames_top1"].fillna("").astype(str).str.split().str[:2].str.join(" ")
    else:
        ann["species_hit"] = ann.get("species", "").fillna("")
    frames, genus_boot = [], {}
    for c in COHORTS:
        m = _rd(STATS_DIR / f"stats_{c}_motif.csv", dtype={"motif_seq": str})
        m["cohort"] = c
        frames.append(m)
        gb = STATS_DIR / f"stats_{c}_genus_subjboot.csv"
        if gb.exists() or gb.with_suffix(".tsv").exists():
            b = _rd(gb)
            genus_boot[c] = dict(zip(b["genus"], b["median_g"]))
    mot = pd.concat(frames, ignore_index=True)
    mot = mot.merge(ann, on="motif_seq", how="left")
    return mot, genus_boot


def overlap_table(mot):
    """所有可检验 motif（有 hedges_g）在队列间的两两共享数。"""
    tested = {c: set(mot.loc[(mot.cohort == c) & mot.hedges_g.notna(), "motif_seq"]) for c in COHORTS}
    rows = []
    for a, b in itertools.combinations(COHORTS, 2):
        inter = tested[a] & tested[b]
        rows.append(dict(cohort_a=a, cohort_b=b, n_a=len(tested[a]), n_b=len(tested[b]),
                         n_shared=len(inter),
                         jaccard=round(len(inter) / max(len(tested[a] | tested[b]), 1), 3)))
    n_all = len(set.intersection(*tested.values())) if tested else 0
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "A_motif_overlap_by_cohort.csv", index=False)
    print("\n================ A. 各队列可检验 motif 的共享情况 ================")
    print(df.to_string(index=False))
    print(f"   四个队列全部共享的 motif: {n_all}")
    return df


def split_index(g):
    """属内分裂指数：min(正, 负) / n。0 = 方向一致；0.5 = 正负各半。"""
    g = g[~np.isnan(g)]
    if len(g) == 0:
        return np.nan
    return round(min((g > 0).sum(), (g < 0).sum()) / len(g), 3)


def main():
    mot, genus_boot = load()
    overlap_table(mot)

    foc = mot[mot["genus"].isin(FOCUS) & mot["hedges_g"].notna()].copy()
    n_coh = foc.groupby(["genus", "motif_seq"])["cohort"].nunique().rename("n_cohorts_present")
    foc = foc.merge(n_coh, on=["genus", "motif_seq"], how="left")
    foc["sig"] = np.where(foc["q_intensity"] <= Q_SIG, np.sign(foc["hedges_g"]), 0)
    cols = ["genus", "cohort", "motif_seq", "hedges_g", "q_intensity", "det_rate_diff",
            "coverage", "species_hit", "n_cohorts_present", "sig"]
    foc[[c for c in cols if c in foc.columns]].sort_values(["genus", "cohort", "hedges_g"]) \
        .to_csv(OUT / "B_variant_motifs_long.csv", index=False)

    # ---------- C. 汇总 ----------
    rows = []
    for (gname, c), d in foc.groupby(["genus", "cohort"]):
        g = d["hedges_g"].values
        rows.append(dict(genus=gname, cohort=c, n_motif=len(g),
                         n_pos=int((g > 0).sum()), n_neg=int((g < 0).sum()),
                         n_sig_pos=int((d["sig"] > 0).sum()), n_sig_neg=int((d["sig"] < 0).sum()),
                         median_g=round(float(np.median(g)), 3),
                         q25=round(float(np.percentile(g, 25)), 3), q75=round(float(np.percentile(g, 75)), 3),
                         split_index=split_index(g),
                         genus_median_g_02b=genus_boot.get(c, {}).get(gname, np.nan)))
    summ = pd.DataFrame(rows).sort_values(["genus", "cohort"])
    summ.to_csv(OUT / "C_variant_summary.csv", index=False)
    print("\n================ C. 焦点属 × 队列：属内 motif 方向构成 ================")
    print("   split_index: 0 = 属内 motif 方向一致；0.5 = 正负各半（属内分裂）")
    print(summ.to_string(index=False))

    # ---------- D. 共享 motif ----------
    wide = foc.pivot_table(index=["genus", "motif_seq"], columns="cohort", values="hedges_g")
    wide = wide[wide.notna().sum(axis=1) >= 2].copy()
    def _agree(r):
        v = r.dropna().values
        return bool((v > 0).all() or (v < 0).all())
    wide["n_cohorts"] = wide[[c for c in COHORTS if c in wide.columns]].notna().sum(axis=1)
    wide["same_sign"] = wide[[c for c in COHORTS if c in wide.columns]].apply(_agree, axis=1)
    sp = foc.drop_duplicates("motif_seq").set_index("motif_seq")["species_hit"]
    wide = wide.reset_index()
    wide["species_hit"] = wide["motif_seq"].map(sp)
    wide.to_csv(OUT / "D_shared_motifs_wide.csv", index=False)
    print("\n================ D. 共享 motif（≥2 队列）方向一致率 ================")
    if len(wide):
        print(wide.groupby("genus").agg(n_shared=("motif_seq", "size"),
                                        frac_same_sign=("same_sign", "mean")).round(2).to_string())
    else:
        print("   焦点属中没有跨队列共享的 motif")

    # ---------- E. 队列对分解 ----------
    rows = []
    for gname in FOCUS:
        d = foc[foc.genus == gname]
        for a, b in itertools.combinations(COHORTS, 2):
            A = d[d.cohort == a].set_index("motif_seq")["hedges_g"]
            B = d[d.cohort == b].set_index("motif_seq")["hedges_g"]
            if len(A) == 0 or len(B) == 0:
                continue
            sh = A.index.intersection(B.index)
            ua, ub = A.index.difference(sh), B.index.difference(sh)
            med = lambda s: round(float(np.median(s)), 3) if len(s) else np.nan
            ga, gb = genus_boot.get(a, {}).get(gname, np.nan), genus_boot.get(b, {}).get(gname, np.nan)
            opp = (not np.isnan(ga)) and (not np.isnan(gb)) and np.sign(ga) != np.sign(gb)
            shared_same = float(np.mean(np.sign(A[sh]) == np.sign(B[sh]))) if len(sh) else np.nan
            rows.append(dict(genus=gname, cohort_a=a, cohort_b=b,
                             genus_g_a=ga, genus_g_b=gb, genus_opposite=opp,
                             n_shared=len(sh), shared_med_a=med(A[sh]), shared_med_b=med(B[sh]),
                             shared_frac_same_sign=round(shared_same, 2) if len(sh) else np.nan,
                             n_unique_a=len(ua), unique_med_a=med(A[ua]),
                             n_unique_b=len(ub), unique_med_b=med(B[ub])))
    dec = pd.DataFrame(rows)
    dec.to_csv(OUT / "E_pairwise_decomposition.csv", index=False)
    print("\n================ E. 属级方向相反的队列对：共享 vs 独有 motif ================")
    print("   读法：共享 motif 方向一致、而独有 motif 中位相反 → 支持“变体组成不同”(ii)")
    print("         共享 motif 本身方向相反                      → 支持“同一变体翻转”(i)")
    if len(dec):
        show = dec[dec.genus_opposite]
        print(show.to_string(index=False) if len(show) else "   （焦点属中没有属级方向相反的队列对）")

    # ---------- F. 物种命中 ----------
    sp_tab = (foc.assign(species_hit=foc["species_hit"].replace("", "unresolved").fillna("unresolved"))
                 .groupby(["genus", "species_hit", "cohort"])["hedges_g"]
                 .agg(n="size", median_g="median").round(3).reset_index())
    sp_tab.to_csv(OUT / "F_species_breakdown.csv", index=False)
    print("\n================ F. 焦点属 × 物种命中（仅供参考：30-mer 不能可靠定种）================")
    for gname in FOCUS:
        t = sp_tab[sp_tab.genus == gname]
        if len(t):
            piv = t.pivot_table(index="species_hit", columns="cohort", values="median_g")
            cnt = t.groupby("species_hit")["n"].sum().rename("n_total")
            print(f"\n--- {gname} ---")
            print(piv.join(cnt).sort_values("n_total", ascending=False).head(8).round(2).to_string())

    # ---------- 图 ----------
    for gname in FOCUS:
        d = foc[foc.genus == gname]
        if d.empty:
            continue
        top_sp = d["species_hit"].replace("", np.nan).dropna().value_counts().head(TOP_SPECIES).index.tolist()
        cmap = plt.get_cmap("tab10")
        colors = {s: cmap(i) for i, s in enumerate(top_sp)}
        xpos = {c: i for i, c in enumerate(COHORTS)}
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        rng = np.random.default_rng(0)
        jit = {m: rng.uniform(-0.18, 0.18) for m in d["motif_seq"].unique()}
        for m, dm in d.groupby("motif_seq"):          # 共享 motif 连线
            if dm["cohort"].nunique() >= 2:
                dm = dm.sort_values("cohort", key=lambda s: s.map(xpos))
                ax.plot([xpos[c] + jit[m] for c in dm.cohort], dm.hedges_g, "-", color="#999", lw=0.6, alpha=0.6)
        for r in d.itertuples():
            col = colors.get(r.species_hit, "#BBBBBB")
            ax.scatter(xpos[r.cohort] + jit[r.motif_seq], r.hedges_g, s=26 if r.sig != 0 else 14,
                       color=col, edgecolor="k" if r.sig != 0 else "none", lw=0.6, zorder=3)
        for c in COHORTS:
            gm = genus_boot.get(c, {}).get(gname, np.nan)
            if not np.isnan(gm):
                ax.plot([xpos[c] - 0.3, xpos[c] + 0.3], [gm, gm], color="#C44E52", lw=2.2, zorder=4)
        ax.axhline(0, color="#666", ls="--", lw=0.8)
        ax.set_xticks(range(len(COHORTS))); ax.set_xticklabels(COHORTS)
        ax.set_ylabel("motif Hedges' g (ASD − CTRL)")
        ax.set_title(f"{gname}: within-genus motif effects  (red bar = genus median; grey lines = shared motifs)",
                     fontsize=9)
        handles = [plt.Line2D([], [], marker="o", ls="", color=colors[s], label=s) for s in top_sp]
        if handles:
            ax.legend(handles=handles, fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(OUT / f"fig_variants_{gname}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    print(f"\n[DONE] 输出目录: {OUT}")


if __name__ == "__main__":
    main()
