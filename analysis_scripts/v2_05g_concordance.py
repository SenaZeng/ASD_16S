#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v2_05g_concordance.py — 队列间方向一致性：453621 的 68 个显著属是真信号还是批次噪声？

动机
----
v2_05f 的结果有一个结构性矛盾：
  组合 B（644763 + 687773 + 529598）= 组合 C（687773 + 529598）+ 644763
  C 有 2 个属通过，B 却是 0 个。加入一个队列反而让结果消失，
  说明 644763 与两个干净队列【方向不一致】（Eggerthella I² 从 0% 升到 67%）。

同时 453621 抽平后仍有 68 个属显著，远超其他队列（2 / 6 / 0）。

本脚本用一个判别性检验回答：
  如果 453621 的 68 个显著属是批次噪声，它们的效应方向与干净队列应当【无关】
  （一致率约 50%）；如果其中含真信号，一致率应显著高于 50%。
反向同样检验 687773 的显著属。

另外输出全队列两两方向一致性矩阵与 delta 的 Spearman 相关，
以及按 16S 可变区分层的标注，用于判断 644763 的不一致是否为可变区效应。

注意：本脚本不做自举（不需要 SE），因此比 v2_05f 快得多。
抽平使用与 v2_05f 相同的 seed 与分位数，delta 数值应完全一致。

用法：python3 v2_05g_concordance.py
"""
import argparse, csv, itertools, os
import numpy as np
from scipy import stats

print = __import__("functools").partial(print, flush=True)
WORK = "/mnt/hpc/home/liyafei/06_Sena/asd_verify/02_baseline"
ALL = ["PRJNA644763", "PRJNA687773", "PRJNA529598", "PRJNA453621"]
# 可变区：644763 读段中检出 341F/805R（V3-V4）；687773 检出 515F/926R（V4-V5）；
# 529598 与 453621 读段中无引物序列，按原文记录推定为 V4
REGION = {"PRJNA644763": "V3-V4", "PRJNA687773": "V4-V5",
          "PRJNA529598": "V4(推定)", "PRJNA453621": "V4(推定)"}
CLEAN = ["PRJNA687773", "PRJNA529598"]


def read_counts(p):
    with open(p) as fh:
        s = fh.readline().rstrip("\n").split("\t")[1:]
        names, rows = [], []
        for l in fh:
            f = l.rstrip("\n").split("\t")
            names.append(f[0]); rows.append([float(x) for x in f[1:]])
    return s, names, np.asarray(rows)


def rarefy(M, depth, rng):
    out = np.zeros_like(M); tot = M.sum(axis=0)
    for j in range(M.shape[1]):
        if tot[j] < depth:
            out[:, j] = np.nan; continue
        c = M[:, j].astype(int)
        idx = np.repeat(np.arange(len(c)), c)
        pick = rng.choice(idx, size=int(depth), replace=False)
        out[:, j] = np.bincount(pick, minlength=len(c))
    return out


def delta_rank(x, y):
    n1, n2 = len(x), len(y)
    r = stats.rankdata(np.concatenate([x, y]))
    return 2.0 * (r[:n1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n2) - 1.0


def bh(p):
    p = np.asarray(p, float); n = len(p)
    o = np.argsort(p); v = np.minimum.accumulate((p[o] * n / (np.arange(n) + 1))[::-1])[::-1]
    q = np.empty(n); q[o] = np.minimum(v, 1.0); return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=WORK)
    ap.add_argument("--prev", type=float, default=0.10)
    ap.add_argument("--rarefy-q", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=20261126)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    md = {}
    with open(os.path.join(a.work, "genus", "metadata.tsv")) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            md[r["sample_id"]] = r["group"]

    per = {}
    for proj in ALL:
        p = os.path.join(a.work, "genus", f"{proj}_genus_count.tsv")
        if not os.path.exists(p): continue
        samples, names, M = read_counts(p)
        depth = int(np.quantile(M.sum(axis=0), a.rarefy_q))
        Mr = rarefy(M, depth, rng)
        keep = ~np.isnan(Mr[0, :]); Mr = Mr[:, keep]
        ss = [s for s, k in zip(samples, keep) if k]
        grp = np.array([md.get(s, "") for s in ss])
        ia, ic = np.where(grp == "ASD")[0], np.where(grp == "CTRL")[0]
        R = Mr / Mr.sum(axis=0, keepdims=True)
        d, pv, nm = {}, {}, []
        for i, g in enumerate(names):
            if g == "未定属": continue
            v = R[i, :]
            if float(np.mean(v > 0)) < a.prev or np.all(v == v[0]): continue
            d[g] = delta_rank(v[ia], v[ic])
            pv[g] = float(stats.mannwhitneyu(v[ia], v[ic], alternative="two-sided").pvalue)
            nm.append(g)
        q = dict(zip(nm, bh([pv[g] for g in nm])))
        per[proj] = {"delta": d, "q": q, "n": len(ss)}
        print(f"  {proj} ({REGION[proj]}): 样本 {len(ss)}　受检属 {len(d)}　"
              f"FDR<0.05 {sum(1 for g in q if q[g] < 0.05)}")
    print()

    print("=" * 78)
    print("一　两两方向一致性（全部共有属）")
    print("=" * 78)
    print(f"  {'队列对':<34}{'共有属':>7}{'同向':>7}{'一致率':>8}{'二项p':>10}{'Spearman':>10}")
    for p1, p2 in itertools.combinations([p for p in ALL if p in per], 2):
        sh = sorted(set(per[p1]["delta"]) & set(per[p2]["delta"]))
        if len(sh) < 10: continue
        x = np.array([per[p1]["delta"][g] for g in sh])
        y = np.array([per[p2]["delta"][g] for g in sh])
        agree = int(np.sum(np.sign(x) == np.sign(y)))
        bp = float(stats.binomtest(agree, len(sh), 0.5).pvalue)
        rho = float(stats.spearmanr(x, y).statistic)
        tag = f"{p1[-6:]}~{p2[-6:]} ({REGION[p1]}/{REGION[p2]})"
        print(f"  {tag:<34}{len(sh):>7}{agree:>7}{agree/len(sh)*100:>7.1f}%{bp:>10.3g}{rho:>10.3f}")
    print()

    print("=" * 78)
    print("二　判别性检验：某队列的显著属，在干净队列中方向是否仍一致？")
    print("=" * 78)
    print("  若为批次噪声，一致率应约 50%；若含真信号，应显著高于 50%。")
    print()
    for src in [p for p in ALL if p in per]:
        sig = [g for g in per[src]["q"] if per[src]["q"][g] < 0.05]
        if not sig:
            print(f"  {src} ({REGION[src]})：无 FDR<0.05 显著属，跳过")
            continue
        print(f"  {src} ({REGION[src]})　显著属 {len(sig)} 个")
        for ref in [p for p in ALL if p in per and p != src]:
            sh = [g for g in sig if g in per[ref]["delta"]]
            if len(sh) < 5:
                print(f"      vs {ref[-6:]} ({REGION[ref]}): 可比属仅 {len(sh)} 个，不检验")
                continue
            ag = sum(1 for g in sh
                     if np.sign(per[src]["delta"][g]) == np.sign(per[ref]["delta"][g]))
            bp = float(stats.binomtest(ag, len(sh), 0.5).pvalue)
            mark = "高于偶然" if (bp < 0.05 and ag / len(sh) > 0.5) else \
                   ("低于偶然" if (bp < 0.05 and ag / len(sh) < 0.5) else "与偶然无异")
            print(f"      vs {ref[-6:]} ({REGION[ref]}): 可比 {len(sh):>3} 同向 {ag:>3} "
                  f"({ag/len(sh)*100:>5.1f}%)  二项p={bp:<9.3g} {mark}")
        # 合并两个干净队列：要求在两者中都同向
        shc = [g for g in sig if all(g in per[c]["delta"] for c in CLEAN if c in per)]
        if len(shc) >= 5 and src not in CLEAN:
            both = sum(1 for g in shc
                       if all(np.sign(per[src]["delta"][g]) == np.sign(per[c]["delta"][g])
                              for c in CLEAN if c in per))
            bp = float(stats.binomtest(both, len(shc), 0.25).pvalue)
            print(f"      vs 两个干净队列【均】同向: 可比 {len(shc)} 其中 {both} "
                  f"({both/len(shc)*100:.1f}%)  偶然期望 25%  二项p={bp:.3g}")
        print()

    print("=" * 78)
    print("三　644763 是否系统性地与其他队列反向？")
    print("=" * 78)
    if "PRJNA644763" in per:
        for ref in ["PRJNA687773", "PRJNA529598", "PRJNA453621"]:
            if ref not in per: continue
            sh = sorted(set(per["PRJNA644763"]["delta"]) & set(per[ref]["delta"]))
            # 只看效应较大的属，方向判断才有意义
            big = [g for g in sh if abs(per["PRJNA644763"]["delta"][g]) > 0.2
                   and abs(per[ref]["delta"][g]) > 0.2]
            if len(big) < 5:
                print(f"  vs {ref[-6:]}: |delta|>0.2 的共有属仅 {len(big)} 个，不检验"); continue
            ag = sum(1 for g in big
                     if np.sign(per["PRJNA644763"]["delta"][g]) == np.sign(per[ref]["delta"][g]))
            bp = float(stats.binomtest(ag, len(big), 0.5).pvalue)
            print(f"  vs {ref[-6:]} ({REGION[ref]}): |delta|>0.2 共有 {len(big):>3} "
                  f"同向 {ag:>3} ({ag/len(big)*100:>5.1f}%)  二项p={bp:.3g}")
    print()
    print("判读：第二节若 453621 的显著属在干净队列中一致率≈50%，则 68 个显著属")
    print("      主要是批次混杂产物，不可作为候选来源；若显著高于 50%，则其中有真信号，")
    print("      可作为候选池（但仍需在干净队列中独立验证，不能直接报告）。")


if __name__ == "__main__":
    main()
