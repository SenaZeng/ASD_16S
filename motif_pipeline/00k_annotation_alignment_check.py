#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
00k_annotation_alignment_check.py  —  BLAST 注释的 m{i} 编号是否与当前 motif 对齐
================================================================
怀疑来源（2026-10-13）：
  00_annotate_motifs.py 每次运行都按【当前】X_<cohort>.csv 的去重 motif 重新排序编号
  (m0, m1, …)，但若 _annot_work/all_motifs_blast.csv 已存在，会【直接复用】旧 BLAST 结果：
      if raw.exists() and raw.stat().st_size > 0:  # 复用已存在的 BLAST 结果
  Data4 改为基线后，去重 motif 由 20,969 变为 12,527。如果 BLAST 原始结果是在修正前
  生成、修正后被复用，则 m{i} → 序列 的对应关系整体错位：
  每个 motif 拿到的是另一个 motif 的属注释，00e 拿到的也是另一个 motif 的 16S 位置。

  旁证：00e 报告四个队列的位置分布"几乎完全重合"、公共窗口 384–853。
  但 data4/data5 只测了 V4（E. coli ≈ 534–786），data2 是 V3–V4，在物理上不可能如此；
  而注释错位恰好会让每个队列都得到"全局位置分布的随机样本"，即四条曲线重合。

检验方法（确定性，不依赖任何假设）：
  BLAST 输出中的 qseq 是 query 实际参与比对的序列。对于正确对齐的编号，
  去掉 gap 后的 qseq 必然是 id2seq[qseqid] 的子串；若编号错位，几乎不可能是子串。

输入：
  pathB_matrix/X_<cohort>.csv
  pathB_matrix/_annot_work/all_motifs.fasta        00 最近一次写出的查询序列
  pathB_matrix/_annot_work/all_motifs_blast.csv    BLAST 原始输出（无表头 TSV）
  pathB_matrix/motif_annotation_all.csv            00 输出的全局注释字典
输出：results/pathB_annotcheck/annot_alignment_check.log

用法：python 00k_annotation_alignment_check.py      （纯 CPU，1–2 分钟）
"""
from pathlib import Path
import datetime as dt
import sys

import pandas as pd

RESULTS    = Path("/mnt/hpc/home/liyafei/06_Sena/dealmortifs/results")
MATRIX_DIR = RESULTS / "pathB_matrix"
WORK       = MATRIX_DIR / "_annot_work"
FASTA      = WORK / "all_motifs.fasta"
BLAST_RAW  = WORK / "all_motifs_blast.csv"
ANNOT      = MATRIX_DIR / "motif_annotation_all.csv"
OUT        = RESULTS / "pathB_annotcheck"
OUT.mkdir(parents=True, exist_ok=True)

COHORTS = ["data2", "data3", "data4", "data5"]
OUTFMT_COLS = ["qseqid", "sseqid", "pident", "length", "mismatch", "gapopen", "qstart", "qend",
               "sstart", "send", "evalue", "bitscore", "qlen", "slen", "qcovs", "sacc",
               "staxids", "sscinames", "sskingdoms", "stitle", "qseq", "sseq"]

_LOG = open(OUT / "annot_alignment_check.log", "w")
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); _LOG.write(s + "\n"); _LOG.flush()

def mtime(p):
    return dt.datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M") if p.exists() else "缺失"

def header_cols(p):
    with open(p) as f:
        head = f.readline()
    return pd.read_csv(p, sep=("\t" if "\t" in head else ","), index_col=0, nrows=0).columns.tolist()

def read_fasta(p):
    d, cur = {}, None
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                cur = line[1:].split()[0]; d[cur] = ""
            elif cur:
                d[cur] += line
    return d

def substring_rate(raw_first, id2seq, label):
    ok = tot = missing = 0
    for q, s in zip(raw_first["qseqid"], raw_first["qseq"]):
        ref = id2seq.get(q)
        if ref is None:
            missing += 1; continue
        tot += 1
        ok += str(s).replace("-", "").upper() in ref
    rate = 100 * ok / tot if tot else float("nan")
    log(f"   [{label}] 可核对 {tot} 个 qseqid，qseq 是对应序列子串的比例 = {rate:.1f}%"
        f"（编号超出该映射范围: {missing}）")
    return rate


def main():
    log("================ 0. 文件时间 ================")
    for p in [FASTA, BLAST_RAW, ANNOT] + [MATRIX_DIR / f"X_{c}.csv" for c in COHORTS]:
        log(f"   {mtime(p)}  {p.name}")

    log("\n================ 1. 当前 motif 集合（00 的编号规则：sorted 四库去重）================")
    allm = set()
    for c in COHORTS:
        allm |= {m for m in header_cols(MATRIX_DIR / f"X_{c}.csv") if isinstance(m, str)}
    id2seq_now = {f"m{i}": m for i, m in enumerate(sorted(allm))}
    log(f"   当前去重 motif: {len(allm)}")

    id2seq_fa = read_fasta(FASTA) if FASTA.exists() else {}
    if id2seq_fa:
        same = sum(id2seq_fa.get(k) == v for k, v in id2seq_now.items())
        log(f"   all_motifs.fasta: {len(id2seq_fa)} 条；与当前编号逐条一致: {same}/{len(id2seq_now)}")

    log("\n================ 2. BLAST 原始结果 ================")
    if not BLAST_RAW.exists():
        sys.exit("   找不到 BLAST 原始结果，无法核对")
    first = []
    nq, maxidx = set(), -1
    for ch in pd.read_csv(BLAST_RAW, sep="\t", names=OUTFMT_COLS, usecols=["qseqid", "qseq", "bitscore"],
                          dtype=str, chunksize=500_000):
        nq |= set(ch["qseqid"])
        first.append(ch.drop_duplicates("qseqid", keep="first"))
    raw_first = pd.concat(first).drop_duplicates("qseqid", keep="first")
    idx = pd.to_numeric(raw_first["qseqid"].str.lstrip("m"), errors="coerce")
    maxidx = int(idx.max()) if idx.notna().any() else -1
    log(f"   BLAST 中不同 qseqid: {len(nq)}；最大编号 m{maxidx}")
    if maxidx >= len(allm):
        log(f"   ⚠ 最大编号 m{maxidx} ≥ 当前 motif 数 {len(allm)} → BLAST 是用【更大的旧 motif 集】跑的")

    log("\n================ 3. 核心检验：qseq 是否为对应序列的子串 ================")
    r_now = substring_rate(raw_first, id2seq_now, "当前编号")
    if id2seq_fa:
        substring_rate(raw_first, id2seq_fa, "all_motifs.fasta 编号")

    log("\n================ 4. 注释字典覆盖 ================")
    if ANNOT.exists():
        ann = pd.read_csv(ANNOT)
        col = "motif_seq" if "motif_seq" in ann.columns else ann.columns[0]
        s = set(ann[col].astype(str))
        log(f"   motif_annotation_all: {len(ann)} 行；覆盖当前 motif {len(allm & s)}/{len(allm)}；"
            f"含当前不存在的 motif {len(s - allm)}")

    log("\n================ 判读 ================")
    if r_now >= 95:
        log(">>> 编号对齐（≥95%）。注释与 00e 位置可信；00e 的位置结论需另找原因。")
    elif r_now >= 50:
        log(">>> 部分对齐。可能多次复用叠加，须删除 BLAST 原始结果后重跑 00。")
    else:
        log(">>> 编号错位。当前所有属级注释与 00e 位置均不可用：")
        log("    删除 _annot_work/all_motifs_blast.csv → 重跑 00 → 02 → 02b → 05 → 00e/00g/00h，")
        log("    并复核 S4_manuscript_number_changes.csv 中所有属级数字。")
    log(f"\n[DONE] {OUT / 'annot_alignment_check.log'}")


if __name__ == "__main__":
    main()
