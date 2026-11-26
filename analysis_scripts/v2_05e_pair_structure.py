#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v2_05e_pair_structure.py — 高相似样本对是组内还是跨组？

背景
----
v2_05d 查出 PRJNA453621 三项异常同时出现：
  · run 编号与分组【完全分离】（delta = 1.000，p = 2.11e-48，区段重叠 0.0%）
  · 相关性 >0.99 的样本对 144 组（其余队列 23 / 2 / 0）
  · 样本总数 286，分组恰为 143 / 143

这三项的组合有两种性质完全不同的解释，必须区分：

  解释一（组内配对）：同一受试者的重复样本未去净，或存在技术重复。
      后果是违反独立性假设，显著性虚增，但分组标签本身仍然有效。
      补救：按受试者去重后重做。

  解释二（跨组配对）：同一份生物样本在两个批次中各出现一次，而分组标签
      是按批次赋予的。后果是分组标签本身无效，该队列的全部病例对照结果作废。
      判别特征：高相似对几乎全部为「一个 ASD + 一个对照」，且两者 run 编号
      分属两个区段。

本脚本直接统计高相似对的组别构成与 run 编号跨度，给出判别。

用法：python3 v2_05e_pair_structure.py [--thresh 0.99]
"""
import argparse, csv, os, re
import numpy as np

print = __import__("functools").partial(print, flush=True)
WORK = "/mnt/hpc/home/liyafei/06_Sena/asd_verify/02_baseline"
PROJECTS = ["PRJNA644763", "PRJNA687773", "PRJNA529598", "PRJNA453621"]


def read_counts(p):
    with open(p) as fh:
        samples = fh.readline().rstrip("\n").split("\t")[1:]
        rows = [[float(x) for x in l.rstrip("\n").split("\t")[1:]] for l in fh]
    return samples, np.asarray(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thresh", type=float, default=0.99)
    a = ap.parse_args()

    md = {}
    with open(os.path.join(WORK, "genus", "metadata.tsv")) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            md[r["sample_id"]] = r["group"]

    for proj in PROJECTS:
        p = os.path.join(WORK, "genus", f"{proj}_genus_count.tsv")
        if not os.path.exists(p):
            continue
        samples, M = read_counts(p)
        grp = np.array([md.get(s, "?") for s in samples])
        runn = np.array([float(re.sub(r"\D", "", s) or 0) for s in samples])
        R = M / np.maximum(M.sum(axis=0, keepdims=True), 1)
        C = np.corrcoef(R.T)
        np.fill_diagonal(C, 0)
        iu = np.triu_indices(len(samples), 1)
        hi = np.where(C[iu] > a.thresh)[0]
        ii, jj = iu[0][hi], iu[1][hi]

        print(f"=== {proj}　样本 {len(samples)}　相关性 > {a.thresh} 的样本对 {len(hi)} 组 ===")
        if len(hi) == 0:
            print("    无高相似对\n"); continue

        gi, gj = grp[ii], grp[jj]
        same = int(np.sum(gi == gj))
        cross = int(np.sum(gi != gj))
        aa = int(np.sum((gi == "ASD") & (gj == "ASD")))
        cc = int(np.sum((gi == "CTRL") & (gj == "CTRL")))
        print(f"    组内对 {same}（ASD–ASD {aa}，CTRL–CTRL {cc}）　跨组对 {cross}")

        gap = np.abs(runn[ii] - runn[jj])
        print(f"    配对两端 run 编号差：中位 {np.median(gap):,.0f}　"
              f"最小 {gap.min():,.0f}　最大 {gap.max():,.0f}")

        # 每个样本参与了几组高相似对
        deg = np.zeros(len(samples), int)
        for x, y in zip(ii, jj):
            deg[x] += 1; deg[y] += 1
        n1 = int(np.sum(deg == 1))
        print(f"    参与高相似对的样本 {int(np.sum(deg>0))} 个，"
              f"其中恰好只配 1 次的 {n1} 个"
              f"{'　← 一一配对的结构' if n1 > 0.8*np.sum(deg>0) else ''}")

        print("    前 5 组示例：")
        order = np.argsort(-C[iu][hi])[:5]
        for k in order:
            x, y = ii[k], jj[k]
            print(f"      r={C[x,y]:.4f}　{samples[x]}({grp[x]})　—　{samples[y]}({grp[y]})")

        if cross > 0.8 * len(hi):
            print("    ⚠ 高相似对以【跨组】为主 → 符合解释二：分组标签可能按批次赋予，")
            print("      同一份样本在两组中各出现一次。该队列的病例对照结果须作废并回查来源。")
        elif same > 0.8 * len(hi):
            print("    → 高相似对以【组内】为主 → 符合解释一：重复样本未去净。")
            print("      分组标签有效，按受试者去重后重做即可。")
        else:
            print("    → 组内与跨组混杂，需人工核查样本来源。")
        print()


if __name__ == "__main__":
    main()
