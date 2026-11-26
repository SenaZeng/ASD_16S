#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
00e_motif_position_check.py  —  各队列 motif 在 16S 基因上的位置分布   (v2, 2026-10-13)
================================================================
v2 修复（00k 检验发现）：
  v1 用"当前 X 矩阵的 sorted 去重 motif"重建 m{i} → 序列 的映射，但 BLAST 原始结果是
  2026-07-11 用 Data4 修正前的 20,969 个 motif 跑的，编号与当前 12,527 个 motif 不对应
  （qseq 子串一致率 0.0%）。v1 的位置、公共窗口 384–853、"四库位置几乎完全重合"均无效。
  v2 改为从 _annot_work/all_motifs.fasta（BLAST 实际使用的查询文件）读取编号，
  并在读入时逐条核对 qseq 是否为对应序列的子串。
  注意：属注释（motif_annotation_all.csv）按 motif 序列索引，不受此问题影响。
v2 新增：
  E_strand_composition.csv   每队列正/反链命中比例（sstart > send 记为反链）
  F_window_overlap.csv       仅用公共窗口内 motif、并做反向互补归一后的两两 Jaccard

目的：用【已有的 BLAST 结果】直接回答三个问题，为"是否采用统一 V4 窗口"提供依据。
  Q1 每个队列的 motif 实际落在 16S 的哪一段？（验证 V3–V4 / V4 / V4–V5 的推断）
  Q2 四个队列的位置分布是否存在公共重叠区？区间坐标是多少？
  Q3 若截取到该公共窗口，各队列还剩多少 motif？预期共享度能提高到什么程度？

关键优势：不需要原始 FASTQ，不需要 GPU，不需要重跑 BLAST。
  00_annotate_motifs.py 跑 BLAST 时已输出 sstart/send/slen（motif 在 16S 参考序列上的坐标），
  本脚本只是把这些坐标按队列汇总。

输入：
  pathB_matrix/_annot_work/all_motifs_blast.csv   00 的 BLAST 原始输出（含 sstart/send/slen）
  pathB_matrix/X_<cohort>.csv                      各队列的 motif 清单（只读表头）
  pathB_stats/stats_<cohort>_motif.csv             02 的可检验 motif（用于加权视角，可选）

输出（results/pathB_position/）：
  A_motif_positions.csv        每 motif：序列、归一化位置、来源队列
  B_cohort_position_summary.csv 每队列：motif 数、位置中位数、5/95 分位、推断区域
  C_common_window.csv          公共窗口估计 + 各队列在窗口内的 motif 数
  D_shared_motif_positions.csv 当前已共享 motif 的位置（验证重叠假设）
  fig_motif_positions.png      各队列位置密度图 + 公共窗口标注

用法：python 00e_motif_position_check.py
"""
from pathlib import Path
import itertools
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS    = Path("/mnt/hpc/home/liyafei/06_Sena/dealmortifs/results")
MATRIX_DIR = RESULTS / "pathB_matrix"
STATS_DIR  = RESULTS / "pathB_stats"
BLAST_RAW  = MATRIX_DIR / "_annot_work" / "all_motifs_blast.csv"
QUERY_FASTA = MATRIX_DIR / "_annot_work" / "all_motifs.fasta"   # v2：BLAST 编号的唯一可信来源
OUT        = RESULTS / "pathB_position"
OUT.mkdir(parents=True, exist_ok=True)

COHORTS = ["data2", "data3", "data4", "data5"]
ECOLI_LEN = 1542          # 大肠杆菌 16S 长度，用作归一化标尺
PCT_LO, PCT_HI = 5, 95    # 用 5–95 分位定义每队列的"主要覆盖范围"

# 高变区在大肠杆菌坐标上的大致位置（仅用于作图标注与区域推断）
VREGIONS = {
    "V1": (69, 99), "V2": (137, 242), "V3": (433, 497), "V4": (576, 682),
    "V5": (822, 879), "V6": (986, 1043), "V7": (1117, 1173),
    "V8": (1243, 1294), "V9": (1435, 1465),
}

OUTFMT_COLS = ["qseqid", "sseqid", "pident", "length", "mismatch", "gapopen", "qstart", "qend",
               "sstart", "send", "evalue", "bitscore", "qlen", "slen", "qcovs", "sacc",
               "staxids", "sscinames", "sskingdoms", "stitle", "qseq", "sseq"]


def _rd(path, **kw):
    p = Path(str(path))
    if not p.exists():
        alt = p.with_suffix(".tsv" if p.suffix == ".csv" else ".csv")
        if alt.exists():
            p = alt
    with open(p) as f:
        head = f.readline()
    return pd.read_csv(p, sep=("\t" if "\t" in head else ","), **kw)


def cohort_motifs():
    """各队列的 motif 集合；同时复现 00_annotate_motifs.py 的 m{i} → 序列映射。"""
    per = {}
    allm = set()
    for c in COHORTS:
        fp = MATRIX_DIR / f"X_{c}.csv"
        if not fp.exists():
            print(f"   [WARN] 缺 {fp}"); continue
        cols = set(_rd(fp, index_col=0, nrows=0).columns)
        per[c] = cols
        allm |= cols
    # v2：编号必须取自 BLAST 实际使用的查询文件，而不是按当前 motif 重新排序
    id2seq, cur = {}, None
    with open(QUERY_FASTA) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                cur = line[1:].split()[0]; id2seq[cur] = ""
            elif cur:
                id2seq[cur] += line
    covered = allm & set(id2seq.values())
    print(f"   当前四库去重 motif: {len(allm)}；BLAST 查询文件 {QUERY_FASTA.name}: {len(id2seq)} 条；"
          f"当前 motif 被覆盖 {len(covered)}/{len(allm)}")
    for c in COHORTS:
        if c in per:
            print(f"     {c}: {len(per[c])} motif")
    return per, id2seq


def top_hits(id2seq):
    """从 BLAST 原始输出取每个 motif 的最佳命中，换算到归一化 16S 坐标。"""
    if not BLAST_RAW.exists():
        sys.exit(f"[ERROR] 找不到 {BLAST_RAW}\n"
                 f"        该文件由 00_annotate_motifs.py 生成。若已删除，需重跑 00（仅 BLAST，不需 GPU）。")
    use = ["qseqid", "sstart", "send", "slen", "bitscore", "pident", "qcovs", "qseq"]
    chunks = []
    for ch in pd.read_csv(BLAST_RAW, sep="\t", names=OUTFMT_COLS, usecols=use,
                          dtype={"qseqid": str}, chunksize=500_000):
        for col in ["sstart", "send", "slen", "bitscore", "pident", "qcovs"]:
            ch[col] = pd.to_numeric(ch[col], errors="coerce")
        ch = ch.dropna(subset=["sstart", "slen", "bitscore"])
        ch = ch.sort_values("bitscore", ascending=False).drop_duplicates("qseqid", keep="first")
        chunks.append(ch)
    df = (pd.concat(chunks, ignore_index=True)
            .sort_values("bitscore", ascending=False)
            .drop_duplicates("qseqid", keep="first"))

    # 负链命中时 sstart > send，取中点并统一方向
    lo = df[["sstart", "send"]].min(axis=1)
    hi = df[["sstart", "send"]].max(axis=1)
    mid = (lo + hi) / 2.0
    # 参考序列长度不一（约 1400–1600 bp），按长度归一化到大肠杆菌标尺
    df["pos"] = (mid / df["slen"] * ECOLI_LEN).round(1)
    df = df[(df["slen"] > 1000) & (df["slen"] < 2000)]          # 剔除异常短/长的参考序列
    df["motif_seq"] = df["qseqid"].map(id2seq)
    df = df.dropna(subset=["motif_seq"])
    ok = [str(q).replace("-", "").upper() in m for q, m in zip(df["qseq"], df["motif_seq"])]
    rate = 100 * float(np.mean(ok)) if len(ok) else 0.0
    print(f"   有位置信息的 motif: {len(df)}；qseq 子串核对通过率 = {rate:.1f}%")
    if rate < 99:
        sys.exit("[ERROR] 编号与序列不对应，停止（请检查 all_motifs.fasta 是否与 BLAST 结果同批生成）")
    df["strand"] = np.where(df["send"] >= df["sstart"], "+", "-")
    return df.set_index("motif_seq")[["pos", "strand"]]


def region_of(p):
    for name, (a, b) in VREGIONS.items():
        if a <= p <= b:
            return name
    return "conserved"


def main():
    print("================ 0. 读取数据 ================")
    per, id2seq = cohort_motifs()
    hits = top_hits(id2seq)
    pos = hits["pos"]

    rows = []
    for c in COHORTS:
        for m in per.get(c, []):
            if m in pos.index:
                rows.append(dict(cohort=c, motif_seq=m, pos=float(pos[m])))
    A = pd.DataFrame(rows)
    A["vregion"] = A["pos"].apply(region_of)
    A.to_csv(OUT / "A_motif_positions.csv", index=False)

    # ---------- B. 每队列位置分布 ----------
    print("\n================ B. 各队列 motif 的 16S 位置分布 ================")
    print("   （位置按大肠杆菌 16S 坐标归一化；V3≈433–497, V4≈576–682, V5≈822–879）")
    brows = []
    for c in COHORTS:
        p = A.loc[A.cohort == c, "pos"].values
        if len(p) == 0:
            continue
        lo, hi = np.percentile(p, [PCT_LO, PCT_HI])
        brows.append(dict(cohort=c, n_motif_with_pos=len(p),
                          p05=round(lo, 1), median=round(float(np.median(p)), 1), p95=round(hi, 1),
                          main_vregions=", ".join(
                              A.loc[A.cohort == c, "vregion"].value_counts().head(3).index)))
    B = pd.DataFrame(brows)
    B.to_csv(OUT / "B_cohort_position_summary.csv", index=False)
    print(B.to_string(index=False))

    # ---------- C. 公共窗口 ----------
    win_lo = float(B["p05"].max())      # 所有队列都覆盖的区间
    win_hi = float(B["p95"].min())
    print("\n================ C. 公共窗口估计 ================")
    if win_hi - win_lo < 60:
        print(f"   ⚠ 公共窗口过窄（{win_lo:.0f}–{win_hi:.0f}，宽 {win_hi-win_lo:.0f} bp），"
              f"不足以容纳 30-mer，统一截取方案不可行。")
    else:
        print(f"   公共窗口 ≈ {win_lo:.0f}–{win_hi:.0f}（宽 {win_hi-win_lo:.0f} bp），"
              f"覆盖区域: {region_of((win_lo+win_hi)/2)}")
    crows = []
    for c in COHORTS:
        p = A.loc[A.cohort == c, "pos"].values
        if len(p) == 0:
            continue
        inwin = int(((p >= win_lo) & (p <= win_hi)).sum())
        crows.append(dict(cohort=c, n_total=len(p), n_in_window=inwin,
                          pct_in_window=round(100 * inwin / len(p), 1)))
    C = pd.DataFrame(crows)
    C.to_csv(OUT / "C_common_window.csv", index=False)
    print("\n   各队列落在公共窗口内的 motif：")
    print(C.to_string(index=False))
    print("\n   解读：窗口内比例高 → 截取后保留的信息多，重跑收益大；")
    print("         比例低（如 <20%）→ 截取会丢弃大部分 motif，需重新权衡。")

    # ---------- D. 已共享 motif 的位置（验证假设） ----------
    print("\n================ D. 当前已共享 motif 的位置（验证重叠假设）================")
    drows = []
    for a, b in itertools.combinations(COHORTS, 2):
        sh = per.get(a, set()) & per.get(b, set())
        shp = [float(pos[m]) for m in sh if m in pos.index]
        drows.append(dict(cohort_a=a, cohort_b=b, n_shared=len(sh), n_with_pos=len(shp),
                          median_pos=round(float(np.median(shp)), 1) if shp else np.nan,
                          p05=round(float(np.percentile(shp, 5)), 1) if len(shp) >= 5 else np.nan,
                          p95=round(float(np.percentile(shp, 95)), 1) if len(shp) >= 5 else np.nan))
    D = pd.DataFrame(drows)
    D.to_csv(OUT / "D_shared_motif_positions.csv", index=False)
    print(D.to_string(index=False))
    print("\n   解读：若共享 motif 集中在上面估计的公共窗口内，说明'区域差异导致不共享'的判断成立。")

    # ---------- E. 链方向构成（v2 新增） ----------
    print("\n================ E. 各队列 motif 的链方向 ================")
    erows = []
    for c in COHORTS:
        st = hits.loc[hits.index.intersection(list(per.get(c, []))), "strand"]
        n = len(st)
        if n:
            erows.append(dict(cohort=c, n_with_hit=n, n_minus=int((st == "-").sum()),
                              pct_minus=round(100 * float((st == "-").mean()), 1)))
    E = pd.DataFrame(erows)
    E.to_csv(OUT / "E_strand_composition.csv", index=False)
    print(E.to_string(index=False))
    print("   预期：data5 只有正链（pct_minus≈0）；data2/3/4 含 R2，pct_minus 显著 > 0")

    # ---------- F. 公共窗口内 + 反向互补归一后的重叠（v2 新增） ----------
    print("\n================ F. 公共窗口内、canonical 口径的两两 Jaccard ================")
    _rc = str.maketrans("ACGTN", "TGCAN")
    canon = lambda m: min(m, m.translate(_rc)[::-1])
    frows = []
    if win_hi > win_lo:
        inwin = {c: {canon(m) for m in per.get(c, []) if m in pos.index and win_lo <= pos[m] <= win_hi}
                 for c in COHORTS}
        allc = {c: {canon(m) for m in per.get(c, [])} for c in COHORTS}
        for a, b in itertools.combinations(COHORTS, 2):
            ja = len(allc[a] & allc[b]) / max(len(allc[a] | allc[b]), 1)
            jw = len(inwin[a] & inwin[b]) / max(len(inwin[a] | inwin[b]), 1)
            frows.append(dict(cohort_a=a, cohort_b=b, jaccard_all_canon=round(ja, 5),
                              n_a_inwin=len(inwin[a]), n_b_inwin=len(inwin[b]),
                              jaccard_window_canon=round(jw, 5)))
    F = pd.DataFrame(frows)
    F.to_csv(OUT / "F_window_overlap.csv", index=False)
    if len(F):
        print(F.to_string(index=False))
        print("   解读：窗口内 Jaccard 明显高于全体 → 扩增区段差异是不共享的重要来源；")
        print("         两者接近 → 即使限定同一区段，序列仍几乎不重叠（支持'序列本身异质'）。")

    # ---------- 图 ----------
    fig, ax = plt.subplots(figsize=(10, 4.6))
    colors = {"data2": "#4C72B0", "data3": "#DD8452", "data4": "#55A868", "data5": "#C44E52"}
    bins = np.linspace(0, ECOLI_LEN, 120)
    for c in COHORTS:
        p = A.loc[A.cohort == c, "pos"].values
        if len(p):
            ax.hist(p, bins=bins, density=True, histtype="step", lw=1.8,
                    color=colors[c], label=f"{c} (n={len(p)})")
    for name, (a, b) in VREGIONS.items():
        ax.axvspan(a, b, color="#000000", alpha=0.055, zorder=0)
        ax.text((a + b) / 2, ax.get_ylim()[1] * 0.96, name, ha="center", va="top",
                fontsize=7, color="#555")
    if win_hi > win_lo:
        ax.axvspan(win_lo, win_hi, color="#FFD54F", alpha=0.28, zorder=1,
                   label=f"common window {win_lo:.0f}–{win_hi:.0f}")
    ax.set_xlabel("position on 16S rRNA gene (E. coli coordinates)")
    ax.set_ylabel("motif density")
    ax.set_title("Where each cohort's 30-mer motifs map on the 16S gene", fontsize=11)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_motif_positions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n[DONE] 输出目录: {OUT}")
    print("       关键文件: B_cohort_position_summary.csv / C_common_window.csv / fig_motif_positions.png")


if __name__ == "__main__":
    main()
