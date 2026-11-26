#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
00h_regen_supp_tables.py  —  重新生成 Table S2 / S3，并汇总稿件需要改动的全部数字
================================================================
为什么需要：两处修正都改变了 motif 总量，v25 的补充表已全部过时。
  (1) Data4 基线修正：442 个 run → 38 名受试者，data4 的 motif 从 12,603 降至 3,368，
      四库去重总数因此从 20,969 降至 12,527。Table S3 的漏斗每一行都要重算。
  (2) 白名单更新：32 属（旧）→ 87 属（v3），分析集从 1,801 个 motif 变为新值。

重要：motif_annotation_all.csv 是在 Data4 修正【之前】生成的，覆盖旧的 20,969 个 motif。
      本脚本把统计【限定在当前 X_*.csv 实际存在的 motif】上，否则会沿用过时数字。

输出（results/pathB_supp/）：
  tableS2_gut_whitelist_v3.csv    新白名单（含是否为新分类名、在数据中的 motif 数）
  tableS3_annotation_funnel_v2.csv 重算后的注释漏斗
  S4_manuscript_number_changes.csv 稿件需改动的数字对照表（v25 → 当前）
  per_cohort_motif_counts.csv      各队列 motif 数（Table 1 用）

用法：python 00h_regen_supp_tables.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

RESULTS    = Path("/mnt/hpc/home/liyafei/06_Sena/dealmortifs/results")
MATRIX_DIR = RESULTS / "pathB_matrix"
STATS_DIR  = RESULTS / "pathB_stats"
ANNOT      = MATRIX_DIR / "motif_annotation_all.csv"
WL_OLD     = Path("/mnt/hpc/home/liyafei/06_Sena/dealmortifs/gut_genera.txt")
WL_NEW     = Path("/mnt/hpc/home/liyafei/06_Sena/dealmortifs/gut_genera_v3.txt")
OUT        = RESULTS / "pathB_supp"
OUT.mkdir(parents=True, exist_ok=True)

COHORTS = ["data2", "data3", "data4", "data5"]
GENUS_CONF = 0.70

# 2018–2024 年属级重分类（用于在 Table S2 中标注来源）
RECLASS = {
    "Phocaeicola": "Bacteroides", "Segatella": "Prevotella", "Hallella": "Prevotella",
    "Xylanibacter": "Prevotella", "Palleniella": "Prevotella", "Leyella": "Prevotella",
    "Mediterraneibacter": "Ruminococcus", "Enterocloster": "Clostridium",
    "Lacrimispora": "Clostridium", "Hungatella": "Clostridium",
    "Thomasclavelia": "Clostridium", "Anaerotignum": "Clostridium",
    "Agathobacter": "Eubacterium", "Anaerobutyricum": "Eubacterium",
}


def _rd(path, **kw):
    p = Path(str(path))
    if not p.exists():
        alt = p.with_suffix(".tsv" if p.suffix == ".csv" else ".csv")
        if alt.exists():
            p = alt
    with open(p) as f:
        head = f.readline()
    return pd.read_csv(p, sep=("\t" if "\t" in head else ","), **kw)


def read_wl(p):
    if not Path(p).exists():
        return set()
    return {l.strip() for l in Path(p).read_text().splitlines()
            if l.strip() and l.strip() != "gut_genus"}


def main():
    # ---------- 当前 motif 全集 ----------
    per, allm = {}, set()
    for c in COHORTS:
        fp = MATRIX_DIR / f"X_{c}.csv"
        if not fp.exists():
            print(f"   [WARN] 缺 {fp}"); continue
        cols = set(_rd(fp, index_col=0, nrows=0).columns)
        per[c] = cols
        allm |= cols
    print(f"当前四库去重 motif: {len(allm)}")

    pc = pd.DataFrame([dict(cohort=c, n_motif=len(per[c])) for c in COHORTS if c in per])
    pc.to_csv(OUT / "per_cohort_motif_counts.csv", index=False)
    print(pc.to_string(index=False))

    # ---------- 注释漏斗（限定当前 motif）----------
    ann = _rd(ANNOT, dtype={"motif_seq": str, "genus": str})
    n_ann_all = len(ann)
    ann = ann[ann["motif_seq"].isin(allm)].copy()
    print(f"\n注释文件共 {n_ann_all} 条，其中属于当前 motif 集的: {len(ann)}")
    if len(ann) < len(allm):
        print(f"   [注意] 有 {len(allm) - len(ann)} 个当前 motif 在注释文件中缺失"
              f"（注释是 Data4 修正前生成的，新矩阵若引入新 motif 需重跑 00）")

    conf = pd.to_numeric(ann["genus_conf"], errors="coerce")
    is_unassigned = ann["genus"] == "Unassigned"
    is_ambiguous = ann["genus"] == "Ambiguous"
    is_named = ~(is_unassigned | is_ambiguous) & ann["genus"].notna() & (ann["genus"] != "")
    named_lowconf = is_named & (conf < GENUS_CONF)
    named_hiconf = is_named & (conf >= GENUS_CONF)

    wl_old, wl_new = read_wl(WL_OLD), read_wl(WL_NEW)
    in_old = named_hiconf & ann["genus"].isin(wl_old)
    in_new = named_hiconf & ann["genus"].isin(wl_new)

    tot = len(ann)
    pct = lambda n: round(100 * n / tot, 1) if tot else np.nan
    funnel = pd.DataFrame([
        dict(stage="Total distinct motifs (current cohorts)", n_motifs=tot, pct_of_total=100.0),
        dict(stage="Unassigned (no reliable BLAST hit)", n_motifs=int(is_unassigned.sum()),
             pct_of_total=pct(int(is_unassigned.sum()))),
        dict(stage="Ambiguous (multi-genus hit)", n_motifs=int(is_ambiguous.sum()),
             pct_of_total=pct(int(is_ambiguous.sum()))),
        dict(stage="Named genus", n_motifs=int(is_named.sum()), pct_of_total=pct(int(is_named.sum()))),
        dict(stage="  of which genus_conf < 0.70", n_motifs=int(named_lowconf.sum()),
             pct_of_total=pct(int(named_lowconf.sum()))),
        dict(stage="Named & genus_conf >= 0.70", n_motifs=int(named_hiconf.sum()),
             pct_of_total=pct(int(named_hiconf.sum()))),
        dict(stage="Gut-whitelisted (OLD 32-genus list) & conf >= 0.70", n_motifs=int(in_old.sum()),
             pct_of_total=pct(int(in_old.sum()))),
        dict(stage="Gut-whitelisted (v3 list) & conf >= 0.70 (analysed set)", n_motifs=int(in_new.sum()),
             pct_of_total=pct(int(in_new.sum()))),
    ])
    funnel.to_csv(OUT / "tableS3_annotation_funnel_v2.csv", index=False)
    print("\n================ Table S3（重算）================")
    print(funnel.to_string(index=False))

    # ---------- Table S2：白名单 ----------
    cnt = ann.loc[named_hiconf, "genus"].value_counts()
    rows = []
    for g in sorted(wl_new):
        rows.append(dict(gut_genus=g,
                         on_old_list=g in wl_old,
                         reclassified_from=RECLASS.get(g, ""),
                         n_motifs_in_data=int(cnt.get(g, 0))))
    s2 = pd.DataFrame(rows)
    s2.to_csv(OUT / "tableS2_gut_whitelist_v3.csv", index=False)
    print(f"\n================ Table S2（v3）================")
    print(f"   白名单 {len(s2)} 属；其中在数据中有高置信 motif 的: {(s2.n_motifs_in_data > 0).sum()} 属")
    print(f"   新分类拆分属: {s2.reclassified_from.ne('').sum()} 个")
    print(s2[s2.n_motifs_in_data > 0].sort_values("n_motifs_in_data", ascending=False)
          .head(15).to_string(index=False))

    # ---------- S4：稿件数字对照 ----------
    meta_fp = STATS_DIR / "meta_genus_forest.csv"
    meta = _rd(meta_fp) if meta_fp.exists() else pd.DataFrame()
    n_k2 = int((meta["k"] >= 2).sum()) if len(meta) else np.nan
    n_k1 = int((meta["k"] == 1).sum()) if len(meta) else np.nan

    changes = pd.DataFrame([
        dict(location="Table 1 / §2.1", item="Data4 n_ASD / n_control",
             v25="263 / 179 (runs)", current="18 / 20 (subjects, week-0 stool)"),
        dict(location="Table 1 / Abstract", item="Total subjects",
             v25="934 (521 ASD / 413 control)", current="530 (276 ASD / 254 control)"),
        dict(location="Table 1", item="Data3 citation / region",
             v25="Wang et al. 2021; V3/V4", current="Huang et al. 2021 (PRJNA687773); V4–V5"),
        dict(location="Table 1 / §7", item="Data5 accession",
             v25="GSE113701 (SuperSeries)", current="PRJNA453621"),
        dict(location="§2.5 / Table S3", item="Total distinct motifs",
             v25="20,969", current=f"{tot:,}"),
        dict(location="§2.5 / Table S3", item="Named & conf>=0.70",
             v25="5,451 (26.0%)", current=f"{int(named_hiconf.sum()):,} ({pct(int(named_hiconf.sum()))}%)"),
        dict(location="§2.5 / §4.5 / Table S3", item="Analysed (gut-whitelisted) set",
             v25="1,801 (8.6%)", current=f"{int(in_new.sum()):,} ({pct(int(in_new.sum()))}%), v3 list"),
        dict(location="§2.5 / Table S2", item="Gut whitelist size",
             v25="32 genera", current=f"{len(wl_new)} genera (updated taxonomy)"),
        dict(location="§3.2", item="Genera meta-analysed (k>=2)",
             v25="38 of 65 assessed", current=f"{n_k2} of {len(meta)} assessed"),
        dict(location="§3.2", item="Genera in a single cohort only",
             v25="27", current=f"{n_k1}"),
        dict(location="§3.2 / Table 2 / Abstract", item="Bifidobacterium",
             v25="g=+0.29 [0.16,0.42], I2=31%, robust",
             current="g=+0.27 [0.06,0.48], I2=36%, NOT LOCO-stable"),
        dict(location="§3.2 / Table 2", item="Alistipes",
             v25="g=+0.18 [0.06,0.30], I2=0%, robust",
             current="g=+0.20 [0.04,0.36], I2=0%, 4/4 concordant, NOT LOCO-stable"),
        dict(location="§3.2 / Table 2 / Fig 2", item="Parabacteroides",
             v25="I2=78%, significant & opposite in 2 cohorts",
             current="I2=59%, no cohort individually significant"),
        dict(location="§3.2 / Table 2", item="Akkermansia / Roseburia",
             v25="ASD-favoured / suggestive", current="signal gone (was driven by Data4 post-treatment samples)"),
        dict(location="§3.2 (new)", item="Clearest sign-flipping genus",
             v25="Parabacteroides", current="Bacteroides (Data2 -0.25* vs Data5 +0.19*)"),
    ])
    changes.to_csv(OUT / "S4_manuscript_number_changes.csv", index=False)
    print("\n================ S4. 稿件需改动的数字 ================")
    pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 58)
    print(changes.to_string(index=False))
    print(f"\n[DONE] 输出目录: {OUT}")


if __name__ == "__main__":
    main()
