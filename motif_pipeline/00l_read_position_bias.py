#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
00l_read_position_bias.py  —  注意力选出的 30-mer 在【读段内】的位置是否偏向 5′ 端
================================================================
背景（00e v2，2026-10-13）：
  各队列 motif 在 16S 上的位置与"读段 5′ 端所在位置"高度吻合：
    data5 读段覆盖约 534–786，motif 中位数却在 582（距读段起点约 50 nt）；
    data2 两条 mate 都覆盖 V4（542–710），但只有 4.7% 的 motif 落在其中，
    且 motif 集中在 R1 起点附近（338→）和 R2 起点附近（806←）。
  如果注意力提取对读段内位置有系统偏好，那么队列间"motif 落在不同基因区段"
  有一部分是【读段布局 × 提取方法】造成的，而不是序列内容本身——这正是 3b 要区分的
  "选择效应"，而且会直接影响扩增区段相同的队列之间的可比性。

本脚本直接量化：从 *_detail_top30.txt 取每条读段被保留的窗口，在原读段中定位，
计算窗口起点相对读段长度的位置 rel = start / (L − 30)，0 = 5′ 端，1 = 3′ 端。
  若无位置偏好 → rel 近似均匀分布，中位数 ≈ 0.5，前 20% 的占比 ≈ 20%。
另报告：窗口起点在前 20 nt 内的比例（data2/data3 的读段含引物，这部分 motif 含引物序列）。

输入（每队列抽 N_SAMPLES 个样本，每样本前 N_READS 条读段）：
  ASD/<cohort>/result{A,C}/<SRR>_detail_top30.txt
  ASD/<cohort>/data{a,c}[1-5]/<SRR>.fasta
输出（results/pathB_readpos/）：
  A_read_position_summary.csv  每队列：窗口数、rel 分位数、前 20% 占比、起点 <20 nt 占比、读长中位数
  B_rel_histogram.csv          每队列 rel 的 10 等分直方
  fig_read_position.png
用法：python 00l_read_position_bias.py      （纯 CPU，数分钟）
"""
from pathlib import Path
import glob
import random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE    = Path("/mnt/hpc/home/liyafei/06_Sena/ASD")
RESULTS = Path("/mnt/hpc/home/liyafei/06_Sena/dealmortifs/results")
OUT     = RESULTS / "pathB_readpos"
OUT.mkdir(parents=True, exist_ok=True)

COHORTS = {"data2": "DATA2_PRJNA644763", "data3": "DATA3_Son2015",
           "data4": "DATA4_Kang2017",    "data5": "DATA5_Evans2022"}
SPAN, N_SAMPLES, N_READS, SEED = 30, 6, 5000, 0


def read_fasta_subset(path, wanted):
    """返回 {read_id: [seq, ...]}；同一 ID 可能对应 R1、R2 两条（fastq-dump --split-spot）。"""
    out, cur, buf = {}, None, []
    def flush():
        if cur is not None and cur in wanted:
            out.setdefault(cur, []).append("".join(buf))
    with open(path) as f:
        for line in f:
            if line.startswith(">"):
                flush(); cur = line[1:].split()[0]; buf = []
            else:
                buf.append(line.strip())
    flush()
    return out


def find_fasta(cdir, srr):
    hits = glob.glob(str(cdir / "data[ac][0-9]*" / f"{srr}.fasta"))
    return Path(hits[0]) if hits else None


def per_cohort(cohort, dname, rng):
    cdir = BASE / dname
    details = sorted(glob.glob(str(cdir / "result[AC]" / "*_detail_top30.txt")))
    rng.shuffle(details)
    rel, absstart, lens, used = [], [], [], 0
    for dp in details:
        if used >= N_SAMPLES:
            break
        srr = Path(dp).name.split("_")[0]
        fa = find_fasta(cdir, srr)
        if fa is None:
            continue
        det = pd.read_csv(dp, sep="\t", usecols=["read_id", "motif"], dtype=str, nrows=N_READS * 6)
        ids = list(dict.fromkeys(det["read_id"]))[:N_READS]
        det = det[det["read_id"].isin(set(ids))]
        seqs = read_fasta_subset(fa, set(ids))
        n_ok = 0
        for rid, m in zip(det["read_id"], det["motif"]):
            for s in seqs.get(rid, []):
                i = s.find(m)
                if i >= 0:
                    L = len(s)
                    rel.append(i / max(L - SPAN, 1)); absstart.append(i); lens.append(L); n_ok += 1
                    break
        print(f"   {cohort} {srr}: 窗口 {len(det)}，在读段中定位 {n_ok}")
        used += 1
    return np.array(rel), np.array(absstart), np.array(lens)


def main():
    rng = random.Random(SEED)
    rows, hrows, data = [], [], {}
    for c, d in COHORTS.items():
        print(f"===== {c} =====")
        r, a, L = per_cohort(c, d, rng)
        if len(r) == 0:
            print("   [WARN] 无数据"); continue
        data[c] = r
        q = np.percentile(r, [10, 25, 50, 75, 90])
        rows.append(dict(cohort=c, n_windows=len(r), read_len_median=int(np.median(L)),
                         rel_p10=round(q[0], 3), rel_p25=round(q[1], 3), rel_median=round(q[2], 3),
                         rel_p75=round(q[3], 3), rel_p90=round(q[4], 3),
                         pct_first20pct=round(100 * float((r < 0.2).mean()), 1),
                         pct_last20pct=round(100 * float((r > 0.8).mean()), 1),
                         pct_start_lt20nt=round(100 * float((a < 20).mean()), 1),
                         abs_start_median=int(np.median(a))))
        h, _ = np.histogram(r, bins=np.linspace(0, 1, 11))
        for k, v in enumerate(h):
            hrows.append(dict(cohort=c, bin=f"{k/10:.1f}-{(k+1)/10:.1f}", pct=round(100 * v / len(r), 1)))
    A = pd.DataFrame(rows); A.to_csv(OUT / "A_read_position_summary.csv", index=False)
    pd.DataFrame(hrows).to_csv(OUT / "B_rel_histogram.csv", index=False)
    print("\n================ 读段内位置汇总（rel: 0=5′端, 1=3′端；均匀时中位数≈0.5、前20%≈20%）================")
    print(A.to_string(index=False))

    if data:
        fig, ax = plt.subplots(figsize=(8, 4))
        for c, r in data.items():
            ax.hist(r, bins=np.linspace(0, 1, 21), density=True, histtype="step", lw=1.8, label=f"{c} (n={len(r)})")
        ax.axhline(1.0, color="#999", ls="--", lw=1, label="uniform")
        ax.set_xlabel("window start / (read length − 30)   (0 = 5′ end)")
        ax.set_ylabel("density")
        ax.set_title("Position of attention-selected 30-mers within reads", fontsize=11)
        ax.legend(fontsize=8, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(OUT / "fig_read_position.png", dpi=150); plt.close(fig)

    print("\n================ 判读 ================")
    for _, r in A.iterrows():
        tag = ("强 5′ 偏好" if r.pct_first20pct >= 40 else
               "中等 5′ 偏好" if r.pct_first20pct >= 28 else
               "3′ 偏好" if r.pct_last20pct >= 28 else "无明显偏好")
        print(f"   {r.cohort}: 前 20% 占 {r.pct_first20pct}%，后 20% 占 {r.pct_last20pct}%，中位 rel={r.rel_median} → {tag}")
    print("   若存在明显偏好：motif 所在基因区段部分由读段布局决定，跨队列可比性须以'读段内位置'为协变量重新评估，")
    print("   且 3b 第 2 层（ASV 全部 30-mer，无位置偏好）与第 3 层的差异中将包含这一位置效应。")
    print(f"\n[DONE] {OUT}")


if __name__ == "__main__":
    main()
