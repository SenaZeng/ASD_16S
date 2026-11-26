#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v2_05d_batch_check.py — 查 PRJNA453621 显著属过多的真实原因

已排除的两个解释
----------------
功效：降采样到 39/44 后，453621 仍得中位 22 个显著属，而 644763 为 1、687773 为 5。
成分性：CLR 变换后 453621 由 66 变为 66，完全未降。

本脚本检查的四项
----------------
1. 测序深度是否与分组相关 —— 深度差异会在检出限附近制造系统性的丰度差异。
2. 观测到的属丰富度、Shannon 多样性是否与分组相关 —— 整体多样性差异会同时带动大量属。
3. Run 编号与分组是否分离 —— SRA 的 run 编号通常按提交顺序排列，可作批次的代理变量。
   若病例与对照的编号区段几乎不重叠，提示两组在不同批次提交/测序。
4. 样本间是否存在异常高的相似度对 —— 若同一受试者的重复样本未被去除，
   把它们当作独立样本会虚增显著性（data5 原为 173+173，去重后 143+143）。

四个队列同时做，以 453621 与其余三个对照。

依赖：numpy、scipy（dnabert2_env）
用法：python3 v2_05d_batch_check.py
"""
import csv, os, re, sys
import numpy as np
from scipy import stats

print = __import__("functools").partial(print, flush=True)
WORK = "/mnt/hpc/home/liyafei/06_Sena/asd_verify/02_baseline"
PROJECTS = ["PRJNA644763", "PRJNA687773", "PRJNA529598", "PRJNA453621"]


def read_counts(p):
    with open(p) as fh:
        samples = fh.readline().rstrip("\n").split("\t")[1:]
        rows, names = [], []
        for line in fh:
            f = line.rstrip("\n").split("\t")
            names.append(f[0]); rows.append([float(x) for x in f[1:]])
    return samples, names, np.asarray(rows)      # 属 × 样本


def meta(p):
    m = {}
    with open(p) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            m[r["sample_id"]] = r["group"]
    return m


def mw(x, y):
    if len(x) < 3 or len(y) < 3:
        return float("nan"), float("nan")
    u = stats.mannwhitneyu(x, y, alternative="two-sided")
    d = 2 * u.statistic / (len(x) * len(y)) - 1
    return float(u.pvalue), float(d)


def shannon(v):
    p = v / v.sum() if v.sum() > 0 else v
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def main():
    md = meta(os.path.join(WORK, "genus", "metadata.tsv"))
    print(f"{'队列':<16}{'指标':<14}{'ASD 中位':>12}{'CTRL 中位':>12}{'delta':>9}{'p':>11}")
    print("-" * 76)
    flags = []
    for proj in PROJECTS:
        p = os.path.join(WORK, "genus", f"{proj}_genus_count.tsv")
        if not os.path.exists(p):
            continue
        samples, names, M = read_counts(p)
        grp = np.array([md.get(s, "") for s in samples])
        ia, ic = np.where(grp == "ASD")[0], np.where(grp == "CTRL")[0]

        depth = M.sum(axis=0)
        rich = (M > 0).sum(axis=0).astype(float)
        sh = np.array([shannon(M[:, j]) for j in range(M.shape[1])])
        runnum = np.array([float(re.sub(r"\D", "", s) or 0) for s in samples])

        for label, v in [("测序深度", depth), ("属丰富度", rich),
                         ("Shannon", sh), ("run 编号", runnum)]:
            pv, d = mw(v[ia], v[ic])
            star = "  ←" if (pv == pv and pv < 0.05) else ""
            print(f"{proj:<16}{label:<14}{np.median(v[ia]):>12.4g}"
                  f"{np.median(v[ic]):>12.4g}{d:>9.3f}{pv:>11.3g}{star}")
            if pv == pv and pv < 0.05:
                flags.append((proj, label, pv, d))

        # run 编号区段重叠度
        ra, rc = runnum[ia], runnum[ic]
        lo, hi = max(ra.min(), rc.min()), min(ra.max(), rc.max())
        span = max(runnum.max() - runnum.min(), 1)
        overlap = max(0.0, (hi - lo) / span)
        print(f"{'':<16}{'  run 区段重叠':<14}{overlap*100:>11.1f}%"
              f"{'（<50% 提示两组按批次分离）' if overlap < 0.5 else ''}")

        # 样本间最高相似度（查未去重的重复样本）
        R = M / np.maximum(M.sum(axis=0, keepdims=True), 1)
        C = np.corrcoef(R.T)
        np.fill_diagonal(C, 0)
        top = np.sort(C.ravel())[-10:]
        n_hi = int((C > 0.99).sum() // 2)
        print(f"{'':<16}{'  样本相关性':<14}最高 {top[-1]:.4f}　>0.99 的样本对 {n_hi} 组"
              f"{'  ← 疑似未去重的重复样本' if n_hi > 0 else ''}")
        print()

    print("=" * 76)
    if flags:
        print("与分组显著相关的技术指标：")
        for proj, lab, pv, d in flags:
            print(f"  {proj}  {lab}  delta={d:+.3f}  p={pv:.3g}")
        print()
        print("判读：")
        print("  · 测序深度或多样性与分组相关 → 整体性差异，会同时带动大量属，")
        print("    需在模型中校正深度，或改用稀释后的数据重做。")
        print("  · run 编号区段分离 → 两组很可能在不同批次测序，属批次混杂，")
        print("    该队列不能作为独立证据，只能作敏感性分析。")
        print("  · 存在 >0.99 的样本对 → 重复样本未去净，违反独立性假设，须先去重。")
    else:
        print("四项技术指标均与分组无显著关联。")
        print("若 453621 的显著属过多仍无法解释，则倾向于真实的生物学差异，")
        print("但须在讨论中说明该队列与其余三个的差异程度不同，并报告其对合并结果的影响。")


if __name__ == "__main__":
    main()
