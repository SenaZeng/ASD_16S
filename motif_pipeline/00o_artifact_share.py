#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
00o_artifact_share.py  —  现有结果中有多少 motif 来自"读段起点"窗口
================================================================
背景（00n，2026-10-13）：最高注意力窗口 100% 位于读段起点，前接随机序列后同样 100% 落在
随机前缀内；CLS 对起点扰动的敏感度是对 60 nt 处扰动的 4–24 倍。即窗口选择由位置决定。

本脚本量化这一位置效应在【已发表口径】结果中的占比：
  对每个抽样样本，把 detail_top30 中的每个窗口在原读段中定位，得到每个 motif 的起点分布；
  再看该样本 *_sample_top600_fusion.txt 中的 motif：
    start_motif = 该 motif 的出现中 ≥50% 起点 < 20 nt（即主要来自读段起点窗口）
  报告：
    A  每队列：top-600 中 start_motif 的比例；按 zscore_fusion 加权的比例
    B  属级分析集（genus_conf ≥ 0.70 且在 gut_genera_v3 白名单内）中 start_motif 的比例
    C  data2/data3（读段含引物）中，start_motif 与引物重叠（起点 < 20 nt 必然覆盖引物）

输入：ASD/<cohort>/result{A,C}/<SRR>_{detail_top30,sample_top600_fusion}.txt，data{a,c}*/<SRR>.fasta，
      results/pathB_matrix/motif_annotation_all.csv，dealmortifs/gut_genera_v3.txt
输出：results/pathB_artifact/{A_top600_share.csv, B_analysis_set_share.csv, artifact.log}
用法：python 00o_artifact_share.py        （纯 CPU，约 10–20 分钟）
"""
from pathlib import Path
from collections import defaultdict
import glob
import random
import numpy as np
import pandas as pd

BASE    = Path("/mnt/hpc/home/liyafei/06_Sena/ASD")
DEAL    = Path("/mnt/hpc/home/liyafei/06_Sena/dealmortifs")
RESULTS = DEAL / "results"
ANNOT   = RESULTS / "pathB_matrix" / "motif_annotation_all.csv"
WL      = DEAL / "gut_genera_v3.txt"
OUT     = RESULTS / "pathB_artifact"
OUT.mkdir(parents=True, exist_ok=True)

COHORTS = {"data2": "DATA2_PRJNA644763", "data3": "DATA3_Son2015",
           "data4": "DATA4_Kang2017",    "data5": "DATA5_Evans2022"}
N_SAMPLES, START_NT, SEED = 6, 20, 0

_LOG = open(OUT / "artifact.log", "w")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); _LOG.write(s + "\n"); _LOG.flush()


def fasta_by_id(path):
    d, cur, buf = defaultdict(list), None, []
    with open(path) as f:
        for line in f:
            if line.startswith(">"):
                if cur is not None: d[cur].append("".join(buf))
                cur, buf = line[1:].split()[0], []
            else:
                buf.append(line.strip())
    if cur is not None: d[cur].append("".join(buf))
    return d


def motif_starts(detail, fasta):
    """返回 {motif: [起点, ...]}（全部保留窗口）。"""
    seqs = fasta_by_id(fasta)
    starts = defaultdict(list)
    for ch in pd.read_csv(detail, sep="\t", usecols=["read_id", "motif"], dtype=str, chunksize=500_000):
        for rid, m in zip(ch["read_id"], ch["motif"]):
            for s in seqs.get(rid, ()):
                i = s.find(m)
                if i >= 0:
                    starts[m].append(i); break
    return starts


def main():
    ann = pd.read_csv(ANNOT)
    wl = {l.strip() for l in open(WL) if l.strip() and l.strip() != "gut_genus"}
    ana = set(ann.loc[(ann["genus_conf"] >= 0.70) & (ann["genus"].isin(wl)), "motif_seq"])
    log(f"属级分析集（conf≥0.70 且在白名单内）: {len(ana)} 个 motif（四库合计，含当前不用的旧 motif）")

    rng = random.Random(SEED)
    arows, brows = [], []
    for c, d in COHORTS.items():
        cdir = BASE / d
        fus = sorted(glob.glob(str(cdir / "result[AC]" / "*_sample_top600_fusion.txt")))
        rng.shuffle(fus)
        used = 0
        for fp in fus:
            if used >= N_SAMPLES: break
            srr = Path(fp).name.split("_")[0]
            det = Path(fp).with_name(f"{srr}_detail_top30.txt")
            fa = glob.glob(str(cdir / "data[ac][0-9]*" / f"{srr}.fasta"))
            if not det.exists() or not fa: continue
            st = motif_starts(det, fa[0])
            top = pd.read_csv(fp, sep="\t")
            frac = []
            for m in top["motif"]:
                v = st.get(m)
                frac.append(np.mean(np.array(v) < START_NT) if v else np.nan)
            top["start_frac"] = frac
            top["start_motif"] = top["start_frac"] >= 0.5
            ok = top["start_frac"].notna()
            w = top.loc[ok, "zscore_fusion"].clip(lower=0)
            arows.append(dict(cohort=c, sample=srr, n_top=len(top), n_located=int(ok.sum()),
                              pct_start_motif=round(100 * top.loc[ok, "start_motif"].mean(), 1),
                              pct_start_motif_zweighted=round(100 * float((w * top.loc[ok, "start_motif"]).sum() / w.sum()), 1) if w.sum() else np.nan,
                              pct_start_in_top50=round(100 * top.loc[ok].head(50)["start_motif"].mean(), 1)))
            sub = top.loc[ok & top["motif"].isin(ana)]
            brows.append(dict(cohort=c, sample=srr, n_analysis_motifs=len(sub),
                              pct_start_motif=round(100 * sub["start_motif"].mean(), 1) if len(sub) else np.nan))
            log(f"   {c} {srr}: top600 中起点 motif {arows[-1]['pct_start_motif']}%（z 加权 "
                f"{arows[-1]['pct_start_motif_zweighted']}%，前 50 名 {arows[-1]['pct_start_in_top50']}%）；"
                f"其中属级分析集 {len(sub)} 个，起点 motif {brows[-1]['pct_start_motif']}%")
            used += 1

    A = pd.DataFrame(arows); B = pd.DataFrame(brows)
    A.to_csv(OUT / "A_top600_share.csv", index=False); B.to_csv(OUT / "B_analysis_set_share.csv", index=False)
    log("\n================ 每队列中位数 ================")
    summ = A.groupby("cohort")[["pct_start_motif", "pct_start_motif_zweighted", "pct_start_in_top50"]].median()
    summ["analysis_set_pct_start"] = B.groupby("cohort")["pct_start_motif"].median()
    log(summ.round(1).to_string())
    log(f"\n   定义：start motif = 该 motif 的出现中 ≥50% 起点 < {START_NT} nt。")
    log("   data2/data3 读段含引物，起点 < 20 nt 的窗口必然覆盖引物序列。")
    log(f"\n[DONE] {OUT}")


if __name__ == "__main__":
    main()
