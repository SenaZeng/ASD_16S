#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
00j_strand_check.py  —  motif 链方向（strand）混杂检验
================================================================
背景（2026-10-13 阶段 3.0 盘点发现）：
  - data2/3/4 每个样本的 FASTA 同时含 R1 与 R2（5′ 端同时出现正向、反向引物）。
    R2 是反向互补链，从 R2 提取的 motif 与基因组正链序列互为反向互补。
  - data5 在 SRA 中为已拼接的单端读段，全部是正链（以 515F 之后的 TACGGAGG… 开头）。
  - 00g / 00i 的跨队列比较是【字符串精确比较】，没有做反向互补归一。
    ⇒ 若 data2/3/4 有相当比例 motif 来自 R2，它们与 data5 永远不可能"共享"，
      队列之间也会因各自正/反链比例不同而被低估重叠。
  - 同一队列内，同一段序列的正、反链 motif 会被当成两个独立特征（01/02 受影响）。

本脚本回答三个问题：
  Q1 每个队列的 motif 中，反向链占多少？（用 00 的 BLAST 坐标 sstart>send 判定）
  Q2 把 motif 归一为"正链/反向互补中字典序较小者"(canonical) 后，
     00g 的四类构成（精确 / 仅偏移 / 仅错配 / 无对应）变化多少？
  Q3 归一后两两 Jaccard 变化多少？队列内有多少 motif 的反向互补也在本队列中？

判读：
  无对应比例下降 < 5 个百分点      → 链方向不是主要混杂，00g/00i 结论不变，备注即可
  下降 5–15 个百分点              → 须在 00g/00i 中改用 canonical 重报数字，结论方向大概率不变
  下降 > 15 个百分点              → 主线须重审：先用 canonical motif 重跑 01→05 与 00g/00i，再做 3b

输入：
  pathB_matrix/X_<cohort>.csv                      各队列 motif 清单（只读表头）
  pathB_matrix/_annot_work/all_motifs_blast.csv    00 的 BLAST 原始输出（可选，用于 Q1）
  pathB_matrix/_annot_work/*.fa / *.fasta          00 写出的查询 FASTA（m{i} → 序列，可选）
输出（results/pathB_strand/）：
  A_strand_composition.csv    每队列：motif 数、BLAST 正/反链计数与比例、队列内互为反向互补的对数
  B_pairwise_raw_vs_canon.csv 每有序队列对：raw 与 canonical 两种口径下的四类百分比及差值
  C_jaccard_raw_vs_canon.csv  每无序队列对：raw / canonical Jaccard
  strand_check.log

用法：python 00j_strand_check.py        （纯 CPU，几分钟）
"""
from pathlib import Path
import itertools
import sys
from collections import defaultdict

import pandas as pd

RESULTS    = Path("/mnt/hpc/home/liyafei/06_Sena/dealmortifs/results")
MATRIX_DIR = RESULTS / "pathB_matrix"
ANNOT_WORK = MATRIX_DIR / "_annot_work"
BLAST_RAW  = ANNOT_WORK / "all_motifs_blast.csv"
OUT        = RESULTS / "pathB_strand"
OUT.mkdir(parents=True, exist_ok=True)

COHORTS    = ["data2", "data3", "data4", "data5"]
SEED_SHIFT = 25      # 与 00g 一致
BLOCK      = 10
MAX_MM     = 2

_LOG = open(OUT / "strand_check.log", "w")
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); _LOG.write(s + "\n"); _LOG.flush()

_RC = str.maketrans("ACGTN", "TGCAN")
def rc(s):    return s.translate(_RC)[::-1]
def canon(s): r = rc(s); return s if s <= r else r


# ---------------------------------------------------------------- 读取
def _rd_cols(path):
    with open(path) as f:
        head = f.readline()
    sep = "\t" if "\t" in head else ","
    return pd.read_csv(path, sep=sep, index_col=0, nrows=0).columns.tolist()

def load_motifs():
    per = {}
    for c in COHORTS:
        fp = MATRIX_DIR / f"X_{c}.csv"
        if not fp.exists():
            log(f"   [WARN] 缺 {fp}"); continue
        per[c] = {m for m in _rd_cols(fp) if isinstance(m, str) and set(m) <= set("ACGTN")}
        log(f"   {c}: {len(per[c])} motif")
    return per


def load_blast_strand():
    """返回 {motif_seq: '+'/'-'}；读不到时返回空 dict（Q1 跳过，Q2/Q3 照常）。"""
    if not BLAST_RAW.exists():
        log(f"   [Q1 跳过] 找不到 {BLAST_RAW}"); return {}
    with open(BLAST_RAW) as f:
        head = f.readline()
    df = pd.read_csv(BLAST_RAW, sep=("\t" if "\t" in head else ","))
    need = {"qseqid", "sstart", "send"}
    if not need <= set(df.columns):
        log(f"   [Q1 跳过] BLAST 表缺列 {need - set(df.columns)}"); return {}

    # qseqid → 序列：优先 BLAST 表自带的序列列，否则读 _annot_work 下的查询 FASTA
    id2seq = {}
    for col in ("motif", "motif_seq", "query_seq"):
        if col in df.columns:
            id2seq = dict(zip(df["qseqid"], df[col])); break
    if not id2seq:
        for fa in sorted(list(ANNOT_WORK.glob("*.fa")) + list(ANNOT_WORK.glob("*.fasta"))):
            cur = None
            with open(fa) as f:
                for line in f:
                    line = line.strip()
                    if line.startswith(">"):
                        cur = line[1:].split()[0]
                    elif cur:
                        id2seq[cur] = id2seq.get(cur, "") + line
            if id2seq:
                log(f"   [Q1] qseqid→序列 取自 {fa.name}（{len(id2seq)} 条）"); break
    if not id2seq:
        log("   [Q1 跳过] 无法把 qseqid 映射回 motif 序列"); return {}

    # 每个 query 取 bitscore 最高的命中判方向
    if "bitscore" in df.columns:
        df = df.sort_values("bitscore", ascending=False)
    df = df.drop_duplicates("qseqid", keep="first")
    out = {}
    for q, s0, s1 in zip(df["qseqid"], df["sstart"], df["send"]):
        seq = id2seq.get(q)
        if seq:
            out[seq] = "+" if int(s1) >= int(s0) else "-"
    log(f"   [Q1] 有 BLAST 方向的 motif: {len(out)}")
    return out


# ---------------------------------------------------------------- 00g 同款分类
def build_index(motifs):
    shift_ix, block_ix = defaultdict(set), defaultdict(set)
    for m in motifs:
        for i in range(0, len(m) - SEED_SHIFT + 1):
            shift_ix[m[i:i + SEED_SHIFT]].add(m)
        for b in range(len(m) // BLOCK):
            block_ix[(b, m[b * BLOCK:(b + 1) * BLOCK])].add(m)
    return shift_ix, block_ix

def hamming(a, b):
    return sum(1 for x, y in zip(a, b) if x != y)

def has_offset(a, b):
    n = len(a)
    for off in range(1, n - SEED_SHIFT + 1):
        if a[off:] == b[:n - off] or b[off:] == a[:n - off]:
            return True
    return False

def classify(set_a, set_b, both_strands):
    """把 A 中每个 motif 相对 B 归入四类。both_strands=True 时 B 取正链 ∪ 反向互补。"""
    ref = set_b | {rc(m) for m in set_b} if both_strands else set_b
    shift_ix, block_ix = build_index(ref)
    n_ex = n_sh = n_mm = n_no = 0
    for m in set_a:
        if m in ref:
            n_ex += 1; continue
        cands = set()
        for b in range(len(m) // BLOCK):
            cands |= block_ix.get((b, m[b * BLOCK:(b + 1) * BLOCK]), set())
        hit_mm = any(len(c) == len(m) and hamming(m, c) <= MAX_MM for c in cands)
        scand = set()
        for i in range(0, len(m) - SEED_SHIFT + 1):
            scand |= shift_ix.get(m[i:i + SEED_SHIFT], set())
        hit_sh = any(has_offset(m, c) for c in scand)
        if hit_sh:   n_sh += 1
        elif hit_mm: n_mm += 1
        else:        n_no += 1
    n = len(set_a) or 1
    return dict(exact=100 * n_ex / n, shift=100 * n_sh / n,
                mismatch=100 * n_mm / n, unmatched=100 * n_no / n)

def jaccard(a, b):
    u = len(a | b)
    return len(a & b) / u if u else float("nan")


# ---------------------------------------------------------------- 主流程
def main():
    log("================ 0. 读取 ================")
    per = load_motifs()
    if len(per) < 2:
        sys.exit("队列不足 2 个，退出")
    strand = load_blast_strand()

    log("\n================ Q1 每队列链方向构成 ================")
    rows = []
    for c, ms in per.items():
        plus  = sum(1 for m in ms if strand.get(m) == "+")
        minus = sum(1 for m in ms if strand.get(m) == "-")
        rc_pairs = sum(1 for m in ms if m < rc(m) and rc(m) in ms)
        canon_n = len({canon(m) for m in ms})
        r = dict(cohort=c, n_motif=len(ms), blast_plus=plus, blast_minus=minus,
                 pct_minus_of_blasted=round(100 * minus / (plus + minus), 1) if plus + minus else None,
                 within_cohort_rc_pairs=rc_pairs, n_canonical=canon_n)
        rows.append(r)
        log(f"   {c}: n={len(ms)}  BLAST+={plus}  BLAST-={minus}  "
            f"反链占比={r['pct_minus_of_blasted']}%  队列内互为反向互补={rc_pairs} 对  canonical 后={canon_n}")
    pd.DataFrame(rows).to_csv(OUT / "A_strand_composition.csv", index=False)

    log("\n================ Q2 四类构成：raw vs canonical ================")
    rows = []
    for a, b in itertools.permutations(per, 2):
        raw = classify(per[a], per[b], both_strands=False)
        can = classify(per[a], per[b], both_strands=True)
        r = dict(ref_cohort=a, vs_cohort=b, n_motif=len(per[a]))
        for k in raw:
            r[f"raw_{k}"] = round(raw[k], 1)
            r[f"canon_{k}"] = round(can[k], 1)
            r[f"delta_{k}"] = round(can[k] - raw[k], 1)
        rows.append(r)
        log(f"   {a}→{b}: 无对应 {raw['unmatched']:.1f}% → {can['unmatched']:.1f}%   "
            f"精确 {raw['exact']:.1f}% → {can['exact']:.1f}%")
    B = pd.DataFrame(rows)
    B.to_csv(OUT / "B_pairwise_raw_vs_canon.csv", index=False)

    log("\n================ Q3 Jaccard：raw vs canonical ================")
    rows = []
    cper = {c: {canon(m) for m in ms} for c, ms in per.items()}
    for a, b in itertools.combinations(per, 2):
        jr, jc = jaccard(per[a], per[b]), jaccard(cper[a], cper[b])
        rows.append(dict(cohort_a=a, cohort_b=b, jaccard_raw=round(jr, 5), jaccard_canon=round(jc, 5),
                         fold=round(jc / jr, 2) if jr else None))
        log(f"   {a}–{b}: {jr:.5f} → {jc:.5f}" + (f"  (×{jc/jr:.2f})" if jr else ""))
    pd.DataFrame(rows).to_csv(OUT / "C_jaccard_raw_vs_canon.csv", index=False)

    log("\n================ 判读 ================")
    raw_u, can_u = B["raw_unmatched"].mean(), B["canon_unmatched"].mean()
    d = raw_u - can_u
    log(f"   平均无对应：raw {raw_u:.1f}%  →  canonical {can_u:.1f}%   (下降 {d:.1f} 个百分点)")
    d5 = B[(B.vs_cohort == "data5") | (B.ref_cohort == "data5")]
    if len(d5):
        d_5 = d5.raw_unmatched.mean() - d5.canon_unmatched.mean()
        log(f"   其中涉及 data5 的队列对：{d5.raw_unmatched.mean():.1f}% → {d5.canon_unmatched.mean():.1f}%"
            f"   (下降 {d_5:.1f} 个百分点)")
        d = max(d, d_5)          # 以影响更大的口径判读
    if d < 5:
        log(">>> 链方向不是主要混杂；00g/00i 结论不变，Methods 中注明即可。")
    elif d <= 15:
        log(">>> 链方向有中等影响；00g/00i 须改用 canonical 口径重报，结论方向大概率不变。")
    else:
        log(">>> 链方向是重大混杂；须先用 canonical motif 重跑 01→05 与 00g/00i，再进行 3b。")
    log(f"\n[DONE] 输出在 {OUT}")


if __name__ == "__main__":
    main()
