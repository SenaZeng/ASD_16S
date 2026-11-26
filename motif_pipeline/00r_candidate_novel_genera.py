#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
00r_candidate_novel_genera.py  —  列出"候选新发现"：我们方法中显著、但原文未报道的属
================================================================
按项目指导原则（Meng 2025 范式），"新发现"须满足：
  (1) 在我们的方法中显著（队列内被试级 95% CI 不跨 0）；
  (2) 原文未报道（本表用已核查到的原文报道清单；最终须对照原文补充表确认）；
  (3) 标准流程（3a，DADA2 → 相对丰度）中是否也显著 —— 待 3a；
  (4) 独立队列验证 —— 待扩充队列。
本脚本只完成 (1)(2) 的初筛，并标出跨队列同向显著的属。

原文报道清单来源：Chen 2020 全文；Huang 2021 全文；Kang 2017 全文；Dan 2020 全文 + BugSigDB 32312186
（Dan 的补充表 S3/S4 在 BugSigDB 中只列出部分示例，故 data5 的"未报道"须再对照原表）。

输入：results/pathB_stats/stats_<c>_genus_subjboot.csv
输出：results/pathB_novel/{candidates_by_cohort.csv, cross_cohort.csv, novel.log}
用法：python 00r_candidate_novel_genera.py
"""
from pathlib import Path
import re
import pandas as pd

RESULTS = Path("/mnt/hpc/home/liyafei/06_Sena/dealmortifs/results")
STATS   = RESULTS / "pathB_stats"
OUT     = RESULTS / "pathB_novel"
OUT.mkdir(parents=True, exist_ok=True)
COHORTS = ["data2", "data3", "data4", "data5"]

# 原文报道过的属（任意方向、含未校正结果）；含新旧分类名
REPORTED = {
    "data2": r"Bacteroides|Phocaeicola|Lachnospira|Blautia|Roseburia|Anaerostipes|Dorea|Coprococcus|Agathobacter|"
             r"Lachnoclostridium|Fusicatenibacter|Collinsella|Ruminococcus|Faecalibacterium|Subdoligranulum",
    "data3": r"Escherichia|Shigella|Phyllobacterium|Akkermansia|Lachnoclostridium|Erysipelatoclostridium|Tyzzerella",
    "data4": r"Bifidobacterium|Prevotella|Segatella|Desulfovibrio",
    "data5": r"Bifidobacterium|Escherichia|Shigella|Dialister|Parasutterella|Clostridioides|Prevotella|Segatella|"
             r"Hoylesella|Leyella|Megamonas|Ruminococcus|Mediterraneibacter|Megasphaera|Comamonas|Anaerostipes|"
             r"Ruminiclostridium|Fusobacterium|Lactobacillus|Haemophilus|Bacillus|Collinsella|Eggerthella|Dorea|"
             r"Turicibacter|Morganella|Weissella|Alloprevotella|Faecalibacterium|Alistipes|Odoribacter|"
             r"Phascolarctobacterium|Paraprevotella|Lachnospira|Butyricimonas|Christensenella|Stenotrophomonas|"
             r"Butyrivibrio|Parabacteroides|Desulfovibrio|Roseburia|Sutterella|Bacteroides|Phocaeicola|"
             r"Lachnospiraceae|Subdoligranulum|Barnesiella|Butyricicoccus|Acidaminococcus|Veillonella",
}

_LOG = open(OUT / "novel.log", "w")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); _LOG.write(s + "\n"); _LOG.flush()


def main():
    rows = []
    for c in COHORTS:
        fp = STATS / f"stats_{c}_genus_subjboot.csv"
        if not fp.exists():
            log(f"[WARN] 缺 {fp}"); continue
        st = pd.read_csv(fp)
        sig = st[(st["subj_ci_lo"] > 0) | (st["subj_ci_hi"] < 0)].copy()
        rx = re.compile(rf"^({REPORTED[c]})$", re.I)
        sig["cohort"] = c
        sig["dir"] = sig["median_g"].apply(lambda g: "ASD↑" if g > 0 else "ASD↓")
        sig["reported_in_original"] = sig["genus"].astype(str).str.match(rx)
        rows.append(sig)
        log(f"{c}: 可检验属 {len(st)}，显著 {len(sig)}，其中原文未报道 {int((~sig['reported_in_original']).sum())}")
    if not rows:
        return
    A = pd.concat(rows, ignore_index=True)
    cols = ["cohort", "genus", "n_motif", "median_g", "subj_ci_lo", "subj_ci_hi", "dir", "reported_in_original"]
    A = A[[c for c in cols if c in A.columns]].sort_values(["reported_in_original", "cohort", "median_g"])
    A.to_csv(OUT / "candidates_by_cohort.csv", index=False)

    log("\n================ 候选新发现（显著且原文未报道） ================")
    log(A[~A["reported_in_original"]].round(3).to_string(index=False))
    log("\n================ 显著且与原文报道吻合（供参照） ================")
    log(A[A["reported_in_original"]].round(3).to_string(index=False))

    log("\n================ 跨队列：≥2 个队列同向显著 ================")
    B = (A.groupby(["genus", "dir"]).agg(n_cohorts=("cohort", "nunique"), cohorts=("cohort", lambda x: ",".join(sorted(x))))
           .reset_index().query("n_cohorts >= 2").sort_values("n_cohorts", ascending=False))
    B.to_csv(OUT / "cross_cohort.csv", index=False)
    log(B.to_string(index=False) if len(B) else "   无")
    log("\n注：our g 为 motif z_fusion 的组间差异，非相对丰度；候选须经 3a（标准流程）与独立队列验证后，才能称为新发现。")
    log(f"[DONE] {OUT}")


if __name__ == "__main__":
    main()
