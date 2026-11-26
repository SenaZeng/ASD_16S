#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v2_05m_age_adjust.py — 年龄校正的敏感性分析（PRJNA644763 与 PRJNA687773）

为什么做
--------
Morton 2023（Nat Neurosci 26:1208）把年龄性别匹配作为核心设计，且我们的四个队列
都在它的数据集里。审稿人最可能的第一个质疑是：你们的逐属差异没有控制年龄。
四个队列中只有这两个有逐样本年龄：
    PRJNA644763  列 'AGE'      （ASD 中位 3.80 vs 对照 4.20，p=0.034）
    PRJNA687773  列 'Host_age' （本脚本首次检验）

做法
----
1. 年龄 vs 分组（Mann-Whitney）。
2. 对每个受检属：把相对丰度转成秩，对年龄（一次项 + 二次项）做线性回归取残差，
   再对残差做 Mann-Whitney，得到年龄校正后的 delta / p / FDR。
   用秩是为了与主分析（Cliff's delta）同一尺度；二次项容许非线性的年龄效应。
3. 比较校正前后：delta 的 Spearman 相关、方向一致率、显著属的变化，
   并追踪各队列的阳性对照锚点与 Parabacteroides。

抽平与主分析一致（队列内第 10 百分位深度；种子按队列名派生，同 v2_05i）。

用法：python3 v2_05m_age_adjust.py
"""
import argparse, csv, hashlib, os, re
import numpy as np
from scipy import stats

print = __import__("functools").partial(print, flush=True)
ROOT = "/mnt/hpc/home/liyafei/06_Sena"
WORK = ROOT + "/asd_verify/02_baseline"
AGE_SRC = {
    "PRJNA644763": (ROOT + "/ASD/DATA2_PRJNA644763/SraRunTable.csv", "AGE"),
    "PRJNA687773": (WORK + "/PRJNA687773_SraRunTable.csv", "Host_age"),
}
TRACK = {
    "PRJNA644763": ["Bacteroides", "Blautia", "Parabacteroides"],
    "PRJNA687773": ["Escherichia-Shigella", "Phyllobacterium", "Parabacteroides", "Eggerthella"],
}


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


def delta_p(x, y):
    n1, n2 = len(x), len(y)
    r = stats.rankdata(np.concatenate([x, y]))
    d = 2.0 * (r[:n1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n2) - 1.0
    return d, float(stats.mannwhitneyu(x, y, alternative="two-sided").pvalue)


def bh(p):
    p = np.asarray(p, float); n = len(p)
    o = np.argsort(p); v = np.minimum.accumulate((p[o] * n / (np.arange(n) + 1))[::-1])[::-1]
    q = np.empty(n); q[o] = np.minimum(v, 1.0); return q


def load_age(path, col):
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            m = re.search(r"[\d.]+", (r.get(col) or ""))
            if m:
                try: out[r["Run"].strip()] = float(m.group())
                except ValueError: pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=WORK)
    ap.add_argument("--prev", type=float, default=0.10)
    ap.add_argument("--rarefy-q", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=20261126)
    a = ap.parse_args()

    md = {}
    with open(os.path.join(a.work, "genus", "metadata.tsv")) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            md[r["sample_id"]] = r["group"]

    for proj, (apath, acol) in AGE_SRC.items():
        print("=" * 78)
        print(proj)
        print("=" * 78)
        if not os.path.exists(apath):
            print(f"  找不到年龄表：{apath}\n"); continue
        age_of = load_age(apath, acol)
        rng = np.random.default_rng(seed_for(proj, a.seed))
        samples, names, M = read_counts(os.path.join(a.work, "genus", f"{proj}_genus_count.tsv"))
        depth = int(np.quantile(M.sum(axis=0), a.rarefy_q))
        Mr = rarefy(M, depth, rng)
        keep = ~np.isnan(Mr[0, :])
        ss = [s for s, k in zip(samples, keep) if k]
        Mr = Mr[:, keep]
        has = np.array([s in age_of for s in ss])
        print(f"  抽平后 {len(ss)} 例，其中有年龄 {int(has.sum())} 例（列 '{acol}'）")
        ss = [s for s, h in zip(ss, has) if h]; Mr = Mr[:, has]
        grp = np.array([md.get(s, "") for s in ss])
        age = np.array([age_of[s] for s in ss])
        ia, ic = np.where(grp == "ASD")[0], np.where(grp == "CTRL")[0]

        print("  一　年龄 vs 分组")
        pa = float(stats.mannwhitneyu(age[ia], age[ic], alternative="two-sided").pvalue)
        print(f"      ASD  n={len(ia)}　中位 {np.median(age[ia]):.2f}　范围 [{age[ia].min():.2f}, {age[ia].max():.2f}]")
        print(f"      CTRL n={len(ic)}　中位 {np.median(age[ic]):.2f}　范围 [{age[ic].min():.2f}, {age[ic].max():.2f}]")
        print(f"      Mann-Whitney p={pa:.4g}　{'⚠ 与分组相关' if pa < 0.05 else '无关'}")

        R = Mr / Mr.sum(axis=0, keepdims=True)
        X = np.column_stack([np.ones(len(age)), age, age ** 2])
        H = X @ np.linalg.pinv(X)
        g, d0, p0, d1, p1, rage = [], [], [], [], [], []
        for i, nm in enumerate(names):
            if nm == "未定属": continue
            v = R[i, :]
            if float(np.mean(v > 0)) < a.prev or np.all(v == v[0]): continue
            rk = stats.rankdata(v)
            res = rk - H @ rk
            a0, b0 = delta_p(v[ia], v[ic]); a1, b1 = delta_p(res[ia], res[ic])
            g.append(nm); d0.append(a0); p0.append(b0); d1.append(a1); p1.append(b1)
            rage.append(float(stats.spearmanr(v, age).statistic))
        d0, d1 = np.array(d0), np.array(d1)
        q0, q1 = bh(p0), bh(p1)
        rho = float(stats.spearmanr(d0, d1).statistic)
        agree = float(np.mean(np.sign(d0) == np.sign(d1)))
        s0 = {g[k] for k in range(len(g)) if q0[k] < 0.05}
        s1 = {g[k] for k in range(len(g)) if q1[k] < 0.05}
        nage = int(np.sum(bh([stats.spearmanr(R[names.index(x), :], age).pvalue for x in g]) < 0.05))

        print("  二　校正前后对比")
        print(f"      受检属 {len(g)}　其中与年龄相关（Spearman，FDR<0.05）{nage} 个")
        print(f"      delta 校正前后 Spearman ρ={rho:.3f}　方向一致 {agree*100:.1f}%"
              f"　|Δdelta| 中位 {np.median(np.abs(d1-d0)):.3f}　最大 {np.max(np.abs(d1-d0)):.3f}")
        print(f"      FDR<0.05：校正前 {len(s0)} 个，校正后 {len(s1)} 个，两者共有 {len(s0 & s1)} 个")
        if s0 - s1: print(f"      校正后失去显著：{sorted(s0 - s1)}")
        if s1 - s0: print(f"      校正后新增显著：{sorted(s1 - s0)}")
        print("  三　追踪")
        print(f"      {'属':<24}{'delta前':>9}{'FDR前':>10}{'delta后':>9}{'FDR后':>10}{'与年龄ρ':>9}")
        for nm in TRACK[proj] + sorted((s0 | s1) - set(TRACK[proj])):
            if nm in g:
                k = g.index(nm)
                print(f"      {nm:<24}{d0[k]:>+9.3f}{q0[k]:>10.3g}{d1[k]:>+9.3f}{q1[k]:>10.3g}{rage[k]:>+9.3f}")
            else:
                print(f"      {nm:<24}未进入检验集")
        print()

    print("判读：校正前后 delta 的 ρ 接近 1、显著属基本不变 → 年龄不是这些队列结果的主要来源；")
    print("      若显著属明显变化 → 主分析须改为年龄校正版，并在正文中说明。")
    print("      注意：这是协变量校正，不等同于 Morton 2023 的逐对年龄性别匹配设计。")


if __name__ == "__main__":
    main()
