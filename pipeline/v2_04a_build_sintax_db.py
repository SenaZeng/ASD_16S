#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v2_04a_build_sintax_db.py — 把 SILVA 138.1 SSURef NR99 转成 vsearch SINTAX 格式

背景
----
HPC 上的 dealmortifs/silva_16s 是 Kraken2 编译后的数据库（.k2d），vsearch 读不了。
但其 data/ 目录保留了两个源文件，足以自建 SINTAX 库，无需联网：
  SILVA_138.1_SSURef_NR99_tax_silva.fasta   序列 + 分类路径（RNA 字母表）
  tax_slv_ssu_138.1.txt                     分类路径 → 分级（domain/phylum/.../genus）

为什么需要转换
--------------
SILVA 头部的分类是一条**深度可变**的路径，不是固定七级；哪一段对应哪一级，
必须查 tax_slv 才知道。直接按分号切分再硬套七级会错位。本脚本按 tax_slv
逐级比对路径前缀，只取 d/p/c/o/f/g 六级写入 SINTAX 字符串。

另外两处必须处理：
  1. SILVA 用 RNA 字母表（U），须转成 DNA（T），否则比对会失配。
  2. 全 SSU 库含真核生物，须只保留 Bacteria 与 Archaea。

用法
----
  python3 v2_04a_build_sintax_db.py \
    --silva  /mnt/hpc/home/liyafei/06_Sena/dealmortifs/silva_16s/data/SILVA_138.1_SSURef_NR99_tax_silva.fasta \
    --taxmap /mnt/hpc/home/liyafei/06_Sena/dealmortifs/silva_16s/data/tax_slv_ssu_138.1.txt \
    --out    /mnt/hpc/home/liyafei/06_Sena/asd_verify/02_baseline/db/silva138.1_sintax.fa

输出：SINTAX 格式 FASTA，头部形如
  >AY846379.1.1791;tax=d:Bacteria,p:Firmicutes,c:Bacilli,o:Lactobacillales,f:Lactobacillaceae,g:Lactobacillus
"""
import argparse, gzip, io, sys, re
from collections import Counter

RANK_KEY = {"domain": "d", "phylum": "p", "class": "c",
            "order": "o", "family": "f", "genus": "g"}
WANT = ["d", "p", "c", "o", "f", "g"]


def opener(path):
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path, "r")


def load_rankmap(path):
    """tax_slv 每行： path<TAB>taxid<TAB>rank<TAB>...  path 以分号结尾"""
    m = {}
    with opener(path) as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) < 3:
                continue
            m[f[0].strip()] = f[2].strip()
    return m


def lineage_to_sintax(lineage, rankmap):
    """按 tax_slv 逐级比对路径前缀，取 d/p/c/o/f/g。返回 dict 或 None。"""
    parts = [p.strip() for p in lineage.split(";") if p.strip()]
    out = {}
    for i in range(1, len(parts) + 1):
        path = ";".join(parts[:i]) + ";"
        r = rankmap.get(path)
        if r in RANK_KEY:
            out[RANK_KEY[r]] = parts[i - 1]
    return out


def clean(name):
    """SINTAX 头部不能含逗号、分号、空格会被截断 —— 统一替换为下划线。"""
    name = re.sub(r"[,;=\s]+", "_", name.strip())
    return name.strip("_") or "unclassified"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--silva", required=True)
    ap.add_argument("--taxmap", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--domains", default="Bacteria,Archaea",
                    help="保留的域，逗号分隔（默认 Bacteria,Archaea）")
    ap.add_argument("--min-len", type=int, default=1200,
                    help="最短序列长度，默认 1200（去掉片段式条目）")
    ap.add_argument("--require-genus", action="store_true",
                    help="只保留能定到属的条目")
    args = ap.parse_args()

    keep_domains = set(d.strip() for d in args.domains.split(","))
    print(f"[1/3] 读取分级表 {args.taxmap}", flush=True)
    rankmap = load_rankmap(args.taxmap)
    print(f"      路径条目 {len(rankmap):,}", flush=True)

    print(f"[2/3] 转换 {args.silva}", flush=True)
    n_in = n_out = 0
    skipped = Counter()
    rank_present = Counter()

    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    with opener(args.silva) as fin, open(args.out, "w") as fout:
        acc = None
        lineage = None
        seq = []

        def flush():
            nonlocal n_out
            if acc is None:
                return
            s = "".join(seq).upper().replace("U", "T")
            if len(s) < args.min_len:
                skipped["太短"] += 1
                return
            tax = lineage_to_sintax(lineage, rankmap)
            if tax.get("d") not in keep_domains:
                skipped["非细菌/古菌"] += 1
                return
            if args.require_genus and "g" not in tax:
                skipped["无属级"] += 1
                return
            for k in tax:
                rank_present[k] += 1
            fields = ",".join(f"{k}:{clean(tax[k])}" for k in WANT if k in tax)
            fout.write(f">{acc};tax={fields}\n")
            for i in range(0, len(s), 80):
                fout.write(s[i:i + 80] + "\n")
            n_out += 1

        for line in fin:
            if line.startswith(">"):
                flush()
                n_in += 1
                if n_in % 100000 == 0:
                    print(f"      已读 {n_in:,} 条，写出 {n_out:,} 条", flush=True)
                head = line[1:].rstrip("\n")
                sp = head.split(None, 1)
                acc = sp[0]
                lineage = sp[1] if len(sp) > 1 else ""
                seq = []
            else:
                seq.append(line.strip())
        flush()

    print(f"[3/3] 完成", flush=True)
    print(f"      输入序列   {n_in:,}")
    print(f"      写出序列   {n_out:,}")
    print(f"      跳过明细   " + "  ".join(f"{k}={v:,}" for k, v in skipped.most_common()))
    print(f"      各级覆盖   " + "  ".join(f"{k}={rank_present[k]:,}" for k in WANT))
    print(f"      输出文件   {args.out}")
    if n_out == 0:
        print("      !! 没有写出任何序列，检查 --domains 与输入格式", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
