#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v2_04c_genus_table.py — V2.4b：把 ASV 表 + SINTAX 指派 汇总成属水平丰度表

为什么必须汇总到属
------------------
四个队列覆盖三个不同的 16S 可变区（V3–V4 / V4–V5 / V4 / V4），同一个菌在不同
队列产生的 ASV 序列与长度都不同，ASV 层面无法跨队列对齐。属名是四个队列共有的
最细粒度，因此跨队列比较只能在属（或更高）层面进行。这一限制须写入论文方法。

输出
----
  genus/<项目>_genus_count.tsv    属 × 样本，读段数
  genus/<项目>_genus_relab.tsv    属 × 样本，相对丰度（每样本列和为 1）
  genus/combined_genus_relab.tsv  四队列合并（属取并集，缺失补 0）
  genus/summary.tsv               每队列：样本数、ASV 数、属数、已定属读段占比
  genus/prevalence.tsv            每个属在各队列中的流行度与平均相对丰度

用法
----
  python3 v2_04c_genus_table.py
  python3 v2_04c_genus_table.py --min-prev 0.1   # 合并表只保留至少一个队列中流行度≥10%的属
"""
import argparse, os, sys
from collections import defaultdict

WORK = "/mnt/hpc/home/liyafei/06_Sena/asd_verify/02_baseline"
PROJECTS = ["PRJNA644763", "PRJNA687773", "PRJNA529598", "PRJNA453621"]


def parse_sintax(path):
    """返回 {asv_id: genus}；未定到属的记为 None。
    SINTAX 第 4 列是按截断值过滤后的结果，形如 d:Bacteria,p:...,g:Blautia"""
    tax = {}
    with open(path) as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) < 4:
                continue
            asv = f[0].split(";")[0]
            genus = None
            for item in f[3].split(","):
                if item.startswith("g:"):
                    genus = item[2:].strip()
                    break
            tax[asv] = genus if genus else None
    return tax


def read_asv_table(path):
    """vsearch --otutabout：首行 #OTU ID<TAB>样本...；返回 (样本列表, {asv: [counts]})"""
    with open(path) as fh:
        header = fh.readline().rstrip("\n").split("\t")
        samples = header[1:]
        tab = {}
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) != len(header):
                continue
            tab[f[0].split(";")[0]] = [int(float(x)) for x in f[1:]]
    return samples, tab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=WORK)
    ap.add_argument("--min-prev", type=float, default=0.0,
                    help="合并表保留的最低流行度（任一队列中达到即保留），默认 0 不过滤")
    args = ap.parse_args()

    out = os.path.join(args.work, "genus")
    os.makedirs(out, exist_ok=True)

    per_project = {}       # proj -> (samples, {genus: [counts]})
    summary_rows = []

    for p in PROJECTS:
        tpath = os.path.join(args.work, "asv", p, "asv_table.tsv")
        spath = os.path.join(args.work, "asv", p, "sintax.tsv")
        if not (os.path.exists(tpath) and os.path.exists(spath)):
            print(f"[跳过] {p}：缺 asv_table.tsv 或 sintax.tsv", file=sys.stderr)
            continue

        samples, tab = read_asv_table(tpath)
        tax = parse_sintax(spath)

        g_counts = defaultdict(lambda: [0] * len(samples))
        n_assigned_reads = 0
        n_total_reads = 0
        n_asv_nogenus = 0

        for asv, counts in tab.items():
            s = sum(counts)
            n_total_reads += s
            g = tax.get(asv)
            if g is None:
                n_asv_nogenus += 1
                g = "未定属"
            else:
                n_assigned_reads += s
            row = g_counts[g]
            for i, c in enumerate(counts):
                row[i] += c

        # 写计数表与相对丰度表
        genera = sorted(g_counts)
        with open(f"{out}/{p}_genus_count.tsv", "w") as fh:
            fh.write("genus\t" + "\t".join(samples) + "\n")
            for g in genera:
                fh.write(g + "\t" + "\t".join(map(str, g_counts[g])) + "\n")

        col_tot = [0] * len(samples)
        for g in genera:
            for i, c in enumerate(g_counts[g]):
                col_tot[i] += c
        with open(f"{out}/{p}_genus_relab.tsv", "w") as fh:
            fh.write("genus\t" + "\t".join(samples) + "\n")
            for g in genera:
                vals = [(g_counts[g][i] / col_tot[i]) if col_tot[i] else 0.0
                        for i in range(len(samples))]
                fh.write(g + "\t" + "\t".join(f"{v:.6g}" for v in vals) + "\n")

        per_project[p] = (samples, dict(g_counts))
        summary_rows.append((p, len(samples), len(tab), len(genera) - (1 if "未定属" in g_counts else 0),
                             n_asv_nogenus,
                             100.0 * n_assigned_reads / n_total_reads if n_total_reads else 0.0))
        n_named = len(genera) - (1 if "未定属" in g_counts else 0)
        print(f"{p}: 样本 {len(samples)}  ASV {len(tab)}  已定名属 {n_named}  "
              f"未定属ASV {n_asv_nogenus}  已定属读段 "
              f"{100.0*n_assigned_reads/n_total_reads if n_total_reads else 0:.1f}%")

    if not per_project:
        print("没有可处理的队列，退出", file=sys.stderr)
        sys.exit(1)

    # ---------------- 流行度 ----------------
    prev = defaultdict(dict)   # genus -> proj -> (流行度, 平均相对丰度)
    for p, (samples, gc) in per_project.items():
        col_tot = [0] * len(samples)
        for g, row in gc.items():
            for i, c in enumerate(row):
                col_tot[i] += c
        for g, row in gc.items():
            present = sum(1 for c in row if c > 0)
            rel = [(row[i] / col_tot[i]) if col_tot[i] else 0.0 for i in range(len(samples))]
            prev[g][p] = (present / len(samples), sum(rel) / len(rel))

    with open(f"{out}/prevalence.tsv", "w") as fh:
        fh.write("genus\t" + "\t".join(f"{p}_流行度\t{p}_平均相对丰度" for p in per_project) + "\n")
        for g in sorted(prev):
            cells = []
            for p in per_project:
                pv, ab = prev[g].get(p, (0.0, 0.0))
                cells.append(f"{pv:.3f}\t{ab:.6g}")
            fh.write(g + "\t" + "\t".join(cells) + "\n")

    # ---------------- 合并表 ----------------
    keep = [g for g in sorted(prev)
            if g != "未定属" and max(v[0] for v in prev[g].values()) >= args.min_prev]
    all_samples, origin = [], []
    for p, (samples, _) in per_project.items():
        all_samples += samples
        origin += [p] * len(samples)

    with open(f"{out}/combined_genus_relab.tsv", "w") as fh:
        fh.write("genus\t" + "\t".join(all_samples) + "\n")
        fh.write("#队列\t" + "\t".join(origin) + "\n")
        for g in keep:
            vals = []
            for p, (samples, gc) in per_project.items():
                col_tot = [0] * len(samples)
                for gg, row in gc.items():
                    for i, c in enumerate(row):
                        col_tot[i] += c
                row = gc.get(g, [0] * len(samples))
                vals += [(row[i] / col_tot[i]) if col_tot[i] else 0.0 for i in range(len(samples))]
            fh.write(g + "\t" + "\t".join(f"{v:.6g}" for v in vals) + "\n")

    with open(f"{out}/summary.tsv", "w") as fh:
        fh.write("项目\t样本数\tASV数\t属数\t未定属ASV数\t已定属读段占比\n")
        for r in summary_rows:
            fh.write(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]}\t{r[4]}\t{r[5]:.1f}\n")

    shared = [g for g in keep if all(prev[g].get(p, (0,))[0] > 0 for p in per_project)]
    print()
    print(f"合并表：{len(keep)} 个属 × {len(all_samples)} 个样本 → {out}/combined_genus_relab.tsv")
    print(f"全部 {len(per_project)} 个队列都检出的属：{len(shared)} 个")
    print(f"汇总：{out}/summary.tsv　流行度：{out}/prevalence.tsv")


if __name__ == "__main__":
    main()
