#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
00q_original_findings_check.py  —  逐队列核对：原文报道的菌属，在我们的结果中是否可检测、方向是否一致、是否显著
================================================================
原文结论（2026-10-14 核查，来源见 claude/四个队列来源核查.md）：
  data2  Chen 2020 mSphere      CAG16（Lachnospiraceae + Bacteroides ASV）在 ASD 中降低；CAG15（Lachnospiraceae）降低
  data3  Huang 2021 Front Psych Escherichia/Shigella、Phyllobacterium 在 ASD 中升高（对健康对照）
  data4  Kang 2017 Microbiome   基线 Bifidobacterium 在 ASD 中降低
  data5  Dan 2020 Gut Microbes  全队列 16S（LEfSe）：Bifidobacterium、Escherichia-Shigella、Dialister、Parasutterella 升高；
                                 Prevotella_9、Megamonas、Ruminococcus_2 降低；补充表 S3 另列 Alistipes、Faecalibacterium 降低

本脚本对每一条，报告三层信息：
  ① 注释层：该属在本队列 motif 中有多少个（任意置信度 / genus_conf≥0.70），是否在 87 属白名单内
  ② 统计层：02b 的被试级 bootstrap 结果（方向、95% CI、是否不跨 0）
  ③ 判读：可重复（同向且 CI 不跨 0）/ 同向未显著 / 反向 / 不可检测（未注释到或被白名单排除）

输入：results/pathB_matrix/{X_<c>.csv, motif_annotation_all.csv}，results/pathB_stats/stats_<c>_genus_subjboot.csv，
      dealmortifs/gut_genera_v3.txt
输出：results/pathB_origcheck/original_findings_check.csv（及 .log）
用法：python 00q_original_findings_check.py        （纯 CPU，几秒钟）
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd

DEAL    = Path("/mnt/hpc/home/liyafei/06_Sena/dealmortifs")
RESULTS = DEAL / "results"
MATRIX  = RESULTS / "pathB_matrix"
STATS   = RESULTS / "pathB_stats"
WL      = DEAL / "gut_genera_v3.txt"
OUT     = RESULTS / "pathB_origcheck"
OUT.mkdir(parents=True, exist_ok=True)

# (队列, 原文, 菌属标签, 原文方向 +1=ASD 升高 / -1=ASD 降低, 匹配用正则（含新旧分类名）)
CLAIMS = [
    ("data2", "Chen 2020", "Bacteroides (CAG16)",     -1, r"^(Bacteroides|Phocaeicola)$"),
    ("data2", "Chen 2020", "Lachnospiraceae 各属 (CAG15/16)", -1,
     r"^(Lachnospira|Blautia|Roseburia|Anaerostipes|Dorea|Coprococcus|Agathobacter|Lachnoclostridium|"
     r"Fusicatenibacter|Mediterraneibacter|Enterocloster|Eubacterium|Lachnospiraceae.*)$"),
    ("data3", "Huang 2021", "Escherichia/Shigella",   +1, r"^(Escherichia|Shigella|Escherichia.Shigella)$"),
    ("data3", "Huang 2021", "Phyllobacterium",        +1, r"^Phyllobacterium$"),
    ("data4", "Kang 2017",  "Bifidobacterium",        -1, r"^Bifidobacterium$"),
    ("data5", "Dan 2020",   "Bifidobacterium",        +1, r"^Bifidobacterium$"),
    ("data5", "Dan 2020",   "Escherichia-Shigella",   +1, r"^(Escherichia|Shigella|Escherichia.Shigella)$"),
    ("data5", "Dan 2020",   "Dialister",              +1, r"^Dialister$"),
    ("data5", "Dan 2020",   "Parasutterella",         +1, r"^Parasutterella$"),
    ("data5", "Dan 2020",   "Prevotella_9",           -1, r"^(Prevotella|Segatella|Hoylesella|Leyella|Prevotella.9)$"),
    ("data5", "Dan 2020",   "Megamonas",              -1, r"^Megamonas$"),
    ("data5", "Dan 2020",   "Ruminococcus_2",         -1, r"^(Ruminococcus|Mediterraneibacter)$"),
    ("data5", "Dan 2020",   "Alistipes（表 S3，未校正）", -1, r"^Alistipes$"),
    ("data5", "Dan 2020",   "Faecalibacterium（表 S3，未校正）", -1, r"^Faecalibacterium$"),
]

_LOG = open(OUT / "original_findings_check.log", "w")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); _LOG.write(s + "\n"); _LOG.flush()

def rd(path, **kw):
    with open(path) as f:
        head = f.readline()
    return pd.read_csv(path, sep=("\t" if "\t" in head else ","), **kw)

def pick(cols, *cands):
    low = {c.lower(): c for c in cols}
    for c in cands:
        if c.lower() in low:
            return low[c.lower()]
    return None


def main():
    wl = {l.strip() for l in open(WL) if l.strip() and l.strip() != "gut_genus"}
    ann = rd(MATRIX / "motif_annotation_all.csv")
    gcol = pick(ann.columns, "genus"); ccol = pick(ann.columns, "genus_conf"); mcol = pick(ann.columns, "motif_seq")
    ann = ann[[mcol, gcol, ccol]].rename(columns={mcol: "motif", gcol: "genus", ccol: "conf"})

    stats = {}
    for c in sorted({x[0] for x in CLAIMS}):
        fp = STATS / f"stats_{c}_genus_subjboot.csv"
        if fp.exists():
            stats[c] = rd(fp)
            if c == "data2":
                log(f"[02b 输出列] {list(stats[c].columns)}")
        else:
            log(f"[WARN] 缺 {fp}")

    rows = []
    for c, paper, label, odir, pat in CLAIMS:
        rx = re.compile(pat, re.I)
        motifs = set(rd(MATRIX / f"X_{c}.csv", index_col=0, nrows=0).columns)
        a = ann[ann["motif"].isin(motifs)]
        hit = a[a["genus"].astype(str).str.match(rx)]
        genera = sorted(hit["genus"].astype(str).unique())
        n_any, n_conf = len(hit), int((hit["conf"] >= 0.70).sum())
        in_wl = [g for g in genera if g in wl]

        r = dict(cohort=c, paper=paper, taxon=label, original_dir="ASD↑" if odir > 0 else "ASD↓",
                 genera_matched=";".join(genera) or "-", n_motif_any=n_any, n_motif_conf70=n_conf,
                 in_whitelist=";".join(in_wl) or "否")
        st = stats.get(c)
        if st is not None and len(st):
            gc = pick(st.columns, "genus")
            ec = pick(st.columns, "median_g", "g_median", "hedges_g", "effect")
            lo = pick(st.columns, "subj_ci_lo", "ci_lo", "lo")
            hi = pick(st.columns, "subj_ci_hi", "ci_hi", "hi")
            s = st[st[gc].astype(str).str.match(rx)] if gc else st.iloc[0:0]
            if len(s) and ec:
                s = s.iloc[(s[ec].abs()).argsort()[::-1]]       # 多个匹配属时取效应最大者，并全部列出
                best = s.iloc[0]
                g, l, h = float(best[ec]), (float(best[lo]) if lo else np.nan), (float(best[hi]) if hi else np.nan)
                r.update(our_genus=best[gc], our_g=round(g, 3), ci_lo=round(l, 3), ci_hi=round(h, 3),
                         all_matched=";".join(f"{x[gc]}:{x[ec]:+.2f}" for _, x in s.iterrows()))
                sig = np.isfinite(l) and np.isfinite(h) and (l > 0 or h < 0)
                same = np.sign(g) == odir
                r["verdict"] = ("可重复（同向且 CI 不跨 0）" if same and sig else
                                "同向但不显著" if same else
                                "反向且显著" if sig else "反向（不显著）")
            else:
                r["verdict"] = "不可检测：未进入属级统计" + ("（不在白名单）" if genera and not in_wl else
                                                     "（motif 太少或未注释到）")
        rows.append(r)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "original_findings_check.csv", index=False)
    show = ["cohort", "paper", "taxon", "original_dir", "n_motif_conf70", "in_whitelist",
            "our_genus", "our_g", "ci_lo", "ci_hi", "verdict"]
    log(df.reindex(columns=show).to_string(index=False))
    log("\n多属匹配的明细见 csv 的 all_matched 列。")
    log("注意：our_g 是属内 motif 的 z_fusion 组间 Hedges' g 取中位数，不是相对丰度；与原文比较时只看方向与显著性。")
    log(f"[DONE] {OUT}")


if __name__ == "__main__":
    main()
