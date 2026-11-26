#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v2_05p_seed_stability.py — 合并分析的结果对抽平随机种子是否稳定

为什么做
--------
同一套数据、同一套方法，两次运行给出了不同的"通过合并检验的属"：
    v2_05f：全部四队列 4 个（Parabacteroides、Lacticaseibacillus、CAG-352、Fenollaria），去掉 453621 为 0 个
    v2_05o：全部四队列 5 个（Parabacteroides、CAG-352、Eggerthella、UCG-009、GCA-900066575），去掉 453621 为 1 个
两次只有抽平与自举的随机数不同。两次都通过的只有 Parabacteroides 与 CAG-352。
阈值附近的属会随随机种子进出，稿件不能报告单次运行的清单。

做法
----
用不同种子把"抽平 → 队列内检验 → 自举 SE → DL 合并 → BH"整套重复 N 次，
对每个属报告：通过的次数比例、合并 delta 的中位数、FDR 的中位数与范围。
稿件中只报告在绝大多数重复中都通过的属，并给出通过比例。

用法：python3 v2_05p_seed_stability.py [--reps 30] [--boot 300]
"""
import argparse, csv, hashlib, math, os
from collections import defaultdict
import numpy as np
from scipy import stats

print = __import__("functools").partial(print, flush=True)
WORK = "/mnt/hpc/home/liyafei/06_Sena/asd_verify/02_baseline"
ORDER = ["PRJNA644763", "PRJNA687773", "PRJNA529598", "PRJNA453621"]


def seed_for(name, base):
    h = hashlib.sha256(f"{base}:{name}".encode()).digest()
    return int.from_bytes(h[:8], "little") % (2**63)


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
        out[:, j] = np.bincount(rng.choice(idx, size=int(depth), replace=False),
                                minlength=len(c))
    return out


def boot_se(x, y, nb, rng):
    n1, n2 = len(x), len(y)
    xb = x[rng.integers(0, n1, (nb, n1))]; yb = y[rng.integers(0, n2, (nb, n2))]
    r = stats.rankdata(np.concatenate([xb, yb], axis=1), axis=1)
    d = 2.0 * (r[:, :n1].sum(axis=1) - n1 * (n1 + 1) / 2.0) / (n1 * n2) - 1.0
    s = float(np.std(d, ddof=1))
    return s if s > 1e-9 else float("nan")


def bh(p):
    p = np.asarray(p, float); n = len(p)
    o = np.argsort(p); v = np.minimum.accumulate((p[o] * n / (np.arange(n) + 1))[::-1])[::-1]
    q = np.empty(n); q[o] = np.minimum(v, 1.0); return q


def dl(e, s):
    e = np.asarray(e, float); s = np.asarray(s, float)
    ok = np.isfinite(e) & np.isfinite(s) & (s > 0)
    e, s = e[ok], s[ok]; k = len(e)
    if k == 0: return float("nan"), float("nan")
    if k == 1: return e[0], float(2 * stats.norm.sf(abs(e[0] / s[0])))
    w = 1 / s**2; fx = np.sum(w * e) / np.sum(w)
    Q = float(np.sum(w * (e - fx)**2)); c = np.sum(w) - np.sum(w**2) / np.sum(w)
    t2 = max(0.0, (Q - (k - 1)) / c) if c > 0 else 0.0
    wr = 1 / (s**2 + t2); pooled = float(np.sum(wr * e) / np.sum(wr))
    return pooled, float(2 * stats.norm.sf(abs(pooled / math.sqrt(1 / np.sum(wr)))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=WORK)
    ap.add_argument("--prev", type=float, default=0.10)
    ap.add_argument("--rarefy-q", type=float, default=0.10)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261126)
    a = ap.parse_args()

    md = {}
    with open(os.path.join(a.work, "genus", "metadata.tsv")) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            md[r["sample_id"]] = r["group"]
    D = {}
    for proj in ORDER:
        p = os.path.join(a.work, "genus", f"{proj}_genus_count.tsv")
        if os.path.exists(p):
            s, n, M = read_counts(p)
            D[proj] = (s, n, M, int(np.quantile(M.sum(axis=0), a.rarefy_q)))
    SETS = [("全部四队列", list(D), 3), ("去掉 453621", [p for p in D if p != "PRJNA453621"], 2)]
    passed = {sl: defaultdict(int) for sl, _, _ in SETS}
    pooled_d = {sl: defaultdict(list) for sl, _, _ in SETS}
    pooled_q = {sl: defaultdict(list) for sl, _, _ in SETS}
    nsig = defaultdict(list); npass = {sl: [] for sl, _, _ in SETS}

    for rep in range(a.reps):
        per = {}
        for proj, (samples, names, M, depth) in D.items():
            rng = np.random.default_rng(seed_for(f"{proj}/rep{rep}", a.seed))
            Mr = rarefy(M, depth, rng)
            keep = ~np.isnan(Mr[0, :]); Mr = Mr[:, keep]
            grp = np.array([md.get(s, "") for s, k in zip(samples, keep) if k])
            ia, ic = np.where(grp == "ASD")[0], np.where(grp == "CTRL")[0]
            R = Mr / Mr.sum(axis=0, keepdims=True)
            res, ps = {}, []
            for i, g in enumerate(names):
                if g == "未定属": continue
                v = R[i, :]
                if float(np.mean(v > 0)) < a.prev or np.all(v == v[0]): continue
                x, y = v[ia], v[ic]
                r = stats.rankdata(np.concatenate([x, y]))
                d = 2.0 * (r[:len(x)].sum() - len(x) * (len(x) + 1) / 2.0) / (len(x) * len(y)) - 1.0
                res[g] = (d, boot_se(x, y, a.boot, rng))
                ps.append(float(stats.mannwhitneyu(x, y, alternative="two-sided").pvalue))
            nsig[proj].append(int(np.sum(bh(ps) < 0.05)))
            per[proj] = res
        for sl, projs, need in SETS:
            gs = sorted({g for p in projs for g in per[p]})
            pm, info = [], []
            for g in gs:
                e = [per[p][g][0] for p in projs if g in per[p]]
                s = [per[p][g][1] for p in projs if g in per[p]]
                pooled, pv = dl(e, s)
                sg = [1 if x > 0 else -1 for x in e]
                info.append((g, pooled, max(sg.count(1), sg.count(-1))))
                pm.append(pv if np.isfinite(pv) else 1.0)
            q = bh(pm); k = 0
            for (g, pooled, same), qq in zip(info, q):
                pooled_d[sl][g].append(pooled); pooled_q[sl][g].append(qq)
                if qq < 0.05 and same >= need:
                    passed[sl][g] += 1; k += 1
            npass[sl].append(k)
        print(f"  重复 {rep+1}/{a.reps} 完成　全部四队列通过 {npass['全部四队列'][-1]} 个，"
              f"去掉 453621 通过 {npass['去掉 453621'][-1]} 个")
    print()
    print("=" * 78)
    print(f"一　各队列 FDR<0.05 属数在 {a.reps} 次重复中的分布")
    print("=" * 78)
    for proj in D:
        v = nsig[proj]
        print(f"  {proj}: 中位 {int(np.median(v))}　范围 {min(v)}–{max(v)}")
    print()
    for sl, _, need in SETS:
        print("=" * 78)
        print(f"二　合并分析：{sl}　每次通过属数 中位 {int(np.median(npass[sl]))}　范围 {min(npass[sl])}–{max(npass[sl])}")
        print("=" * 78)
        if not passed[sl]:
            print("  没有任何属在任何一次重复中通过\n"); continue
        print(f"  {'属':<30}{'通过比例':>9}{'合并delta中位':>14}{'FDR中位':>10}{'FDR范围':>22}")
        for g, k in sorted(passed[sl].items(), key=lambda t: (-t[1], t[0])):
            qq = pooled_q[sl][g]
            print(f"  {g:<30}{k/a.reps*100:>8.0f}%{np.median(pooled_d[sl][g]):>+14.3f}"
                  f"{np.median(qq):>10.3g}{f'{min(qq):.2g}–{max(qq):.2g}':>22}")
        print()
    print("判读：通过比例接近 100% 的属才可在稿件中报告，并注明比例；")
    print("      通过比例居中的属是阈值附近的结果，随抽平随机性进出，不作为发现。")


if __name__ == "__main__":
    main()
