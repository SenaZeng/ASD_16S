#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v2_05f_clean_meta.py — 校正深度混杂后，分「干净队列」重做合并分析

为什么重做
----------
v2_05d 查出两项技术混杂，性质不同：

  PRJNA453621：run 编号与分组【完全分离】（delta=1.000，区段重叠 0.0%，p=2e-48）。
      分组与提交批次在统计上不可区分，**无法校正**，只能排除或降为敏感性分析。
  PRJNA644763：测序深度（p=0.0007）、属丰富度（p=0.006）、run 编号（p=0.014）
      均与分组相关，但 run 区段重叠 55%，未完全分离。深度可通过抽平校正。

  PRJNA687773：四项全清，区段重叠 58.5%。
  PRJNA529598：批次指标全清（重叠 96.8%）；Shannon 差异（p=0.032）方向与
      Kang 2017 原文一致（ASD 多样性较低），视为生物学信号而非技术混杂。

（v2_05e 已排除「重复样本未去净」：高相似对的比率在各队列相当——0.35%/0.31%/0.28%/0%，
  且为成簇而非一一配对结构，属 Pearson 相关用于未变换相对丰度的固有现象。）

本脚本做三件事
--------------
1. 抽平到队列内共同深度，消除测序深度与分组的关联，再做差异分析；
2. 全程使用同一套 DL 随机效应合并（修正 v2_05c 中 CLR 版误用 Stouffer 的不一致）；
3. 分三套队列组合输出，看结论对排除混杂队列是否稳健：
      A 全部四个队列
      B 排除 453621（批次完全混杂）
      C 仅 687773 + 529598（两个无混杂队列）

用法：python3 v2_05f_clean_meta.py [--boot 1000] [--rarefy-q 0.1]
"""
import argparse, csv, math, os, sys
import numpy as np
from scipy import stats

print = __import__("functools").partial(print, flush=True)
WORK = "/mnt/hpc/home/liyafei/06_Sena/asd_verify/02_baseline"
ALL = ["PRJNA644763", "PRJNA687773", "PRJNA529598", "PRJNA453621"]
SETS = [("A　全部四队列", ALL),
        ("B　排除 453621（批次完全混杂）", ["PRJNA644763", "PRJNA687773", "PRJNA529598"]),
        ("C　仅无混杂队列 687773 + 529598", ["PRJNA687773", "PRJNA529598"])]


def read_counts(p):
    with open(p) as fh:
        s = fh.readline().rstrip("\n").split("\t")[1:]
        names, rows = [], []
        for l in fh:
            f = l.rstrip("\n").split("\t")
            names.append(f[0]); rows.append([float(x) for x in f[1:]])
    return s, names, np.asarray(rows)


def rarefy(M, depth, rng):
    """把每个样本抽平到 depth 条读段（无放回）。列和不足者置 nan 列后剔除。"""
    out = np.zeros_like(M)
    tot = M.sum(axis=0)
    for j in range(M.shape[1]):
        if tot[j] < depth:
            out[:, j] = np.nan; continue
        counts = M[:, j].astype(int)
        idx = np.repeat(np.arange(len(counts)), counts)
        pick = rng.choice(idx, size=int(depth), replace=False)
        out[:, j] = np.bincount(pick, minlength=len(counts))
    return out


def delta_rank(x, y):
    n1, n2 = len(x), len(y)
    r = stats.rankdata(np.concatenate([x, y]))
    return 2.0 * (r[:n1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n2) - 1.0


def boot_se(x, y, nb, rng):
    n1, n2 = len(x), len(y)
    if n1 < 3 or n2 < 3:
        return float("nan")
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
    if k == 0: return (float("nan"),) * 4 + (0,)
    if k == 1: return e[0], s[0], float(2*stats.norm.sf(abs(e[0]/s[0]))), 0.0, 1
    w = 1/s**2; fx = np.sum(w*e)/np.sum(w)
    Q = float(np.sum(w*(e-fx)**2)); c = np.sum(w) - np.sum(w**2)/np.sum(w)
    t2 = max(0.0, (Q-(k-1))/c) if c > 0 else 0.0
    I2 = max(0.0, 100*(Q-(k-1))/Q) if Q > 0 else 0.0
    wr = 1/(s**2+t2); pooled = float(np.sum(wr*e)/np.sum(wr))
    se = float(math.sqrt(1/np.sum(wr)))
    return pooled, se, float(2*stats.norm.sf(abs(pooled/se))), I2, k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=WORK)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--prev", type=float, default=0.10)
    ap.add_argument("--rarefy-q", type=float, default=0.10,
                    help="抽平深度取各样本总读段的该分位数，默认 0.10")
    ap.add_argument("--seed", type=int, default=20261126)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    md = {}
    with open(os.path.join(a.work, "genus", "metadata.tsv")) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            md[r["sample_id"]] = r["group"]

    per = {}
    print("抽平与队列内检验")
    print("-" * 78)
    for proj in ALL:
        p = os.path.join(a.work, "genus", f"{proj}_genus_count.tsv")
        if not os.path.exists(p): continue
        samples, names, M = read_counts(p)
        tot = M.sum(axis=0)
        depth = int(np.quantile(tot, a.rarefy_q))
        Mr = rarefy(M, depth, rng)
        keepcol = ~np.isnan(Mr[0, :])
        Mr = Mr[:, keepcol]
        ss = [s for s, k in zip(samples, keepcol) if k]
        grp = np.array([md.get(s, "") for s in ss])
        ia, ic = np.where(grp == "ASD")[0], np.where(grp == "CTRL")[0]

        # 抽平后再检查深度是否还与分组相关
        pv_depth = stats.mannwhitneyu(tot[keepcol][ia], tot[keepcol][ic]).pvalue
        R = Mr / Mr.sum(axis=0, keepdims=True)
        res, nm, ps = {}, [], []
        for i, g in enumerate(names):
            if g == "未定属": continue
            v = R[i, :]
            if float(np.mean(v > 0)) < a.prev: continue
            if np.all(v == v[0]): continue
            pval = float(stats.mannwhitneyu(v[ia], v[ic], alternative="two-sided").pvalue)
            d = delta_rank(v[ia], v[ic]); se = boot_se(v[ia], v[ic], a.boot, rng)
            res[g] = [d, se, pval, None]; nm.append(g); ps.append(pval)
        q = bh(ps)
        for g, qq in zip(nm, q): res[g][3] = float(qq)
        per[proj] = res
        print(f"  {proj}: 抽平至 {depth:,} 条，保留样本 {len(ss)}/{len(samples)}"
              f"（ASD {len(ia)}/CTRL {len(ic)}）　受检属 {len(res)}　"
              f"FDR<0.05 显著 {sum(1 for g in res if res[g][3] < 0.05)}　"
              f"抽平后深度 vs 分组 p={pv_depth:.3g}")
    print()

    for label, projs in SETS:
        use = {p: per[p] for p in projs if p in per}
        if not use: continue
        allg = sorted({g for r in use.values() for g in r})
        rows, pm = [], []
        for g in allg:
            e = [use[p][g][0] for p in use if g in use[p]]
            s = [use[p][g][1] for p in use if g in use[p]]
            pooled, se, pv, I2, k = dl(e, s)
            sg = [1 if x > 0 else -1 for x in e if np.isfinite(x)]
            same = max(sg.count(1), sg.count(-1)) if sg else 0
            rows.append([g, pooled, pv, I2, k, same]); pm.append(pv if np.isfinite(pv) else 1.0)
        qm = bh(pm)
        need = 3 if len(use) >= 4 else (2 if len(use) == 3 else 2)
        sig = sorted([(rows[i], qm[i]) for i in range(len(rows))
                      if qm[i] < 0.05 and rows[i][5] >= need], key=lambda t: t[1])
        print("=" * 78)
        print(f"{label}　（{len(use)} 个队列，要求 ≥{need} 个方向一致）")
        print("=" * 78)
        print(f"  通过：{len(sig)} 个属")
        if sig:
            print(f"  {'属':<30}{'合并delta':>10}{'FDR':>11}{'I²':>7}{'队列':>6}{'同向':>6}")
            for r, qq in sig[:20]:
                print(f"  {r[0]:<30}{r[1]:>10.3f}{qq:>11.3g}{r[3]:>6.0f}%{r[4]:>6}{r[5]:>6}")
        for key in ("Eggerthella", "Parabacteroides", "GCA-900066575"):
            hit = [(r, qm[i]) for i, r in enumerate(rows) if r[0] == key]
            if hit:
                r, qq = hit[0]
                mark = "通过" if (qq < 0.05 and r[5] >= need) else "未通过"
                print(f"    〔追踪〕{key:<22} delta={r[1]:+.3f} FDR={qq:.3g} "
                      f"I²={r[3]:.0f}% 队列={r[4]} 同向={r[5]}  {mark}")
            else:
                print(f"    〔追踪〕{key:<22} 未进入检验集")
        print()

    print("判读：若 Eggerthella、Parabacteroides 在组合 C（仅无混杂队列）中仍通过，")
    print("      结论不依赖有技术混杂的队列；若不通过，须降级为『部分队列中观察到』。")


if __name__ == "__main__":
    main()
