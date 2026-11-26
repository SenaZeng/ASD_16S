#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
00_annotate_motifs.py  —  给四库矩阵的全部 motif 补 BLAST 注释（属级）
================================================================
背景：旧注释只覆盖了 top-200 聚合表里 ~6% 的 motif；per-sample 矩阵有 ~2 万个 motif，
      属级分析需要全量注释。本脚本用【与 dealmortifs/12 cell9 完全相同的参数】重跑，
      保证与你原口径一致，属级结果能与既有图衔接。

参数（照搬 cell9）：
  blastn -task blastn-short -word_size 7 -dust no -soft_masking false
         -db blast_dbs/16S_ribosomal_RNA -evalue 1e-5 -max_hsps 1 -max_target_seqs 50
  共识：bitscore 加权属投票，genus_conf = best_w/total_w；≥0.70 输出属，<0.5 记 Ambiguous
  过滤：gut_genera.txt 白名单（32 属）

用法（在 dealmortifs/ 下运行）：
  cd /mnt/hpc/home/liyafei/06_Sena/dealmortifs
  python core/00_annotate_motifs.py
输出：
  ../pathB_matrix/motif_annotation_all.tsv   全局字典: motif_seq, genus, genus_conf, species, pident_top1, ...
  ../pathB_matrix/_annot_work/               中间文件(fasta / blast raw)
"""

from pathlib import Path
import subprocess, sys, shutil
import numpy as np
import pandas as pd

# ========================== 配置（绝对路径，cwd 无关）==========================
DEALMORTIFS = Path("/mnt/hpc/home/liyafei/06_Sena/dealmortifs")
ROOT       = DEALMORTIFS
RESULTS    = Path("/mnt/hpc/home/liyafei/06_Sena/dealmortifs/results")
MATRIX_DIR = RESULTS / "pathB_matrix"   # 中间数据（矩阵/注释字典）留子目录
BLAST_DB   = str(DEALMORTIFS / "blast_dbs/16S_ribosomal_RNA")     # 库前缀（绝对）
GUT_FILE   = DEALMORTIFS / "gut_genera.txt"
BLASTN     = shutil.which("blastn") or "blastn"
WORK       = MATRIX_DIR / "_annot_work"
OUT        = MATRIX_DIR / "motif_annotation_all.csv"

COHORTS = ["data2", "data3", "data4", "data5"]
GENUS_CONF_THRESH = 0.70
N_THREADS = 8

# BLAST 严阈值 / 放宽阈值（照搬 cell9）
STRICT = dict(min_qcovs=100.0, min_pident=99.0, max_evalue=1e-5)
RELAX  = dict(min_qcovs=95.0,  min_pident=98.5, max_evalue=1e-5)

OUTFMT_COLS = ["qseqid","sseqid","pident","length","mismatch","gapopen","qstart","qend",
               "sstart","send","evalue","bitscore","qlen","slen","qcovs","sacc",
               "staxids","sscinames","sskingdoms","stitle","qseq","sseq"]
# =================================================================================



def _rd(path, **kw):
    """按内容嗅探分隔符读表：优先按扩展名与首行判断 csv/tsv，兼容新旧格式。"""
    import pandas as _pd
    from pathlib import Path as _P
    p = _P(str(path))
    # 若给的路径不存在，尝试另一扩展名
    if not p.exists():
        alt = p.with_suffix(".tsv" if p.suffix == ".csv" else ".csv")
        if alt.exists():
            p = alt
    with open(p, "r") as _f:
        head = _f.readline()
    sep = "\t" if ("\t" in head) else ","
    return _pd.read_csv(p, sep=sep, **kw)

def collect_motifs():
    allm = set()
    for c in COHORTS:
        fp = MATRIX_DIR / f"X_{c}.csv"
        if fp.exists():
            allm |= set(_rd(fp, index_col=0, nrows=0).columns)
    return sorted(allm)


def write_fasta(motifs, fa):
    with open(fa, "w") as f:
        for i, m in enumerate(motifs):
            f.write(f">m{i}\n{m}\n")
    return {f"m{i}": m for i, m in enumerate(motifs)}


def run_blast(fa, out_tsv):
    cmd = [BLASTN, "-task", "blastn-short",
           "-word_size", "7", "-dust", "no", "-soft_masking", "false",
           "-query", str(fa), "-db", BLAST_DB,
           "-evalue", "1e-5", "-max_hsps", "1", "-max_target_seqs", "50",
           "-num_threads", str(N_THREADS),
           "-outfmt", "6 " + " ".join(OUTFMT_COLS),
           "-out", str(out_tsv)]
    print("[BLAST]", " ".join(cmd[:6]), "... -db", BLAST_DB)
    subprocess.run(cmd, check=True)


def genus_of_stitle(stitle, sscinames):
    """从 sscinames/stitle 取属名（第一个词）。"""
    for src in [sscinames, stitle]:
        if isinstance(src, str) and src.strip():
            w = src.strip().split()
            if w:
                g = w[0]
                if g and g[0].isupper() and g.isalpha():
                    return g
    return None


def species_of(sscinames):
    if isinstance(sscinames, str):
        w = sscinames.strip().split()
        if len(w) >= 2 and w[1].islower():
            return w[1]
    return ""


def consensus(sub):
    """bitscore 加权属投票 → genus, genus_conf, species（照搬 cell9 逻辑）。"""
    # 排序：bitscore → pident → length
    sub = sub.sort_values(["bitscore", "pident", "length"], ascending=False)
    top = sub.head(10).copy()
    # 只保留 qcovs=100 且 pident 距顶 ≤0.10
    if (top["qcovs"] >= 100).any():
        top = top[top["qcovs"] >= 100]
    top_pid = top["pident"].max()
    top = top[top["pident"] >= top_pid - 0.10]
    if top.empty:
        return {"genus": "Unassigned", "genus_conf": 0.0, "species": ""}
    # 属投票
    top = top.copy()
    top["genus"] = [genus_of_stitle(r.sscinames, r.stitle) for r in top.itertuples()]
    top = top.dropna(subset=["genus"])
    if top.empty:
        return {"genus": "Unassigned", "genus_conf": 0.0, "species": ""}
    w = top.groupby("genus")["bitscore"].sum()
    total = w.sum()
    best_genus = w.idxmax()
    genus_conf = float(w.max() / total) if total > 0 else 0.0
    if genus_conf < 0.5:
        return {"genus": "Ambiguous", "genus_conf": round(genus_conf, 3), "species": ""}
    species_out = ""
    if genus_conf >= GENUS_CONF_THRESH:
        sp_rows = top[top["genus"] == best_genus]
        if len(sp_rows):
            species_out = species_of(sp_rows.iloc[0]["sscinames"])
    return {"genus": best_genus, "genus_conf": round(genus_conf, 3), "species": species_out}


def parse_blast(raw_tsv, id2seq):
    df = pd.read_csv(raw_tsv, sep="\t", names=OUTFMT_COLS, dtype=str)
    for c in ["pident","length","bitscore","qlen","slen","qcovs","evalue"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    def _filter(d, min_qcovs, min_pident, max_evalue):
        return d[(d["qcovs"] >= min_qcovs) & (d["pident"] >= min_pident) & (d["evalue"] <= max_evalue)]

    recs = []
    for qid, g in df.groupby("qseqid"):
        sub = _filter(g, **STRICT)
        if sub.empty:
            sub = _filter(g, **RELAX)
        if sub.empty:
            recs.append(dict(motif_seq=id2seq.get(qid, qid), genus="Unassigned",
                             genus_conf=0.0, species="", pident_top1=np.nan, bitscore_top1=np.nan))
            continue
        cons = consensus(sub)
        top1 = sub.sort_values(["bitscore","pident","length"], ascending=False).iloc[0]
        recs.append(dict(motif_seq=id2seq.get(qid, qid), genus=cons["genus"],
                         genus_conf=cons["genus_conf"], species=cons["species"],
                         pident_top1=float(top1["pident"]), bitscore_top1=float(top1["bitscore"]),
                         sscinames_top1=top1.get("sscinames",""), stitle_top1=str(top1.get("stitle",""))[:120]))
    # 没有任何 hit 的 motif 也要记 Unassigned
    hit_ids = set(df["qseqid"])
    for qid, seq in id2seq.items():
        if qid not in hit_ids:
            recs.append(dict(motif_seq=seq, genus="Unassigned", genus_conf=0.0,
                             species="", pident_top1=np.nan, bitscore_top1=np.nan))
    return pd.DataFrame(recs)


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    motifs = collect_motifs()
    print(f"[1/4] 四库去重 motif: {len(motifs)}")
    if not motifs:
        sys.exit("没有 motif，检查 MATRIX_DIR")

    fa = WORK / "all_motifs.fasta"
    id2seq = write_fasta(motifs, fa)
    print(f"[2/4] 写 fasta: {fa}")

    raw = WORK / "all_motifs_blast.csv"
    if raw.exists() and raw.stat().st_size > 0:
        print(f"[3/4] 复用已存在的 BLAST 结果: {raw}（删掉可重跑）")
    else:
        run_blast(fa, raw)
        print(f"[3/4] BLAST 完成: {raw}")

    ann = parse_blast(raw, id2seq)

    # gut 白名单过滤（保留白名单属；非白名单 genus 记为 NonGut，不参与属级）
    gut = set(l.strip() for l in open(GUT_FILE) if l.strip())
    ann["in_gut"] = ann["genus"].isin(gut)
    ann.to_csv(OUT, index=False)

    # 汇总
    n_total = len(ann)
    n_assigned = int((ann["genus"].isin(gut)).sum())
    n_amb = int((ann["genus"] == "Ambiguous").sum())
    n_unassigned = int((ann["genus"] == "Unassigned").sum())
    print(f"[4/4] 写出全局字典: {OUT}")
    print(f"   总 motif: {n_total}")
    print(f"   gut 属 (可用于属级): {n_assigned} ({100*n_assigned/n_total:.1f}%)")
    print(f"   Ambiguous: {n_amb}, Unassigned: {n_unassigned}, 非gut属: {n_total-n_assigned-n_amb-n_unassigned}")
    print(f"   命中属数: {ann[ann['in_gut']]['genus'].nunique()}")
    print("\n   属分布 top15:")
    print(ann[ann["in_gut"]]["genus"].value_counts().head(15).to_string())


if __name__ == "__main__":
    main()
