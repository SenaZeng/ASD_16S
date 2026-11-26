#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v2_05c_sensitivity.py — V2.5c：两项敏感性分析

为什么做
--------
V2.5 中 PRJNA453621 检验 184 个属、66 个显著（35.9%），远高于其余队列（0–2.7%）。
效应量阶梯（最小可检出 |delta|：n=83 → 0.421，n=123 → 0.197，n=286 → 0.104）显示
主因是样本量，但三分之一的属都有差异在生物学上仍偏高，需排除另外两种可能：

  检验一　降采样：把大队列随机降到小队列的样本量，看显著数是否回落到同一水平。
          若回落 → 纯粹是功效差异，原结果可用。
          若不回落 → 存在功效之外的因素。

  检验二　CLR：相对丰度之和恒为 1，优势菌一变其余被动跟随，会产生大量相关的
          假显著，且方向天然平衡（实测 40 升 / 26 降，正合此特征）。
          中心对数比变换是菌群数据消除该约束的标准做法。
          比较 CLR 前后的显著数与通过合并的属，判断结论是否稳健。

依赖：numpy、scipy（dnabert2_env）
用法：python3 v2_05c_sensitivity.py                 # 两项都做
      python3 v2_05c_sensitivity.py --only downsample
      python3 v2_05c_sensitivity.py --only clr
"""
import argparse, csv, math, os, sys

try:
    import numpy as np
    from scipy import stats
except ImportError:
    sys.exit("需要 numpy 与 scipy：conda activate dnabert2_env")

print = __import__("functools").partial(print, flush=True)

WORK = "/mnt/hpc/home/liyafei/06_Sena/asd_verify/02_baseline"
PROJECTS = ["PRJNA644763", "PRJNA687773", "PRJNA529598", "PRJNA453621"]


def read_table(path):
    with open(path) as fh:
        samples = fh.readline().rstrip("\n").split("\t")[1:]
        d = {}
        for line in fh:
            f = line.rstrip("\n").split("\t")
            d[f[0]] = np.array([float(x) for x in f[1:]])
    return samples, d


def read_meta(path):
    m = {}
    with open(path) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            m[r["sample_id"]] = r["group"]
    return m


def delta_from_ranks(x, y):
    n1, n2 = len(x), len(y)
    r = stats.rankdata(np.concatenate([x, y]))
    u = r[:n1].sum() - n1 * (n1 + 1) / 2.0
    return 2.0 * u / (n1 * n2) - 1.0


def bh(p):
    p = np.asarray(p, float); n = len(p)
    o = np.argsort(p)
    v = np.minimum.accumulate((p[o] * n / (np.arange(n) + 1))[::-1])[::-1]
    q = np.empty(n); q[o] = np.minimum(v, 1.0)
    return q


def test_all(tab, ia, ic, prev):
    """对一组样本索引做全部属的 Wilcoxon + FDR，返回 (显著数, {属: (delta,p,q)})"""
    names, ps, ds = [], [], []
    for g, v in tab.items():
        if g == "未定属":
            continue
        sub = np.concatenate([v[ia], v[ic]])
        if float(np.mean(sub > 0)) < prev:
            continue
        if np.all(sub == sub[0]):
            continue
        x, y = v[ia], v[ic]
        ps.append(float(stats.mannwhitneyu(x, y, alternative="two-sided").pvalue))
        ds.append(delta_from_ranks(x, y))
        names.append(g)
    if not names:
        return 0, {}
    q = bh(ps)
    return int(np.sum(q < 0.05)), {g: (d, p, qq) for g, d, p, qq in zip(names, ds, ps, q)}


# ------------------------------------------------------------------ 检验一
def downsample(work, prev, n_rep, seed):
    print("=" * 78)
    print("检验一　降采样：把每个队列降到 39 ASD / 44 CTRL（= PRJNA687773 的规模）")
    print("=" * 78)
    rng = np.random.default_rng(seed)
    meta = read_meta(os.path.join(work, "genus", "metadata.tsv"))
    TA, TC = 39, 44
    print(f"{'队列':<16}{'原样本':>10}{'原显著':>8}{'降采样后显著（%d 次重复）' % n_rep:>28}")
    print("-" * 78)
    for proj in PROJECTS:
        p = os.path.join(work, "genus", f"{proj}_genus_relab.tsv")
        if not os.path.exists(p):
            continue
        samples, tab = read_table(p)
        grp = np.array([meta.get(s, "") for s in samples])
        ia, ic = np.where(grp == "ASD")[0], np.where(grp == "CTRL")[0]
        n_orig, _ = test_all(tab, ia, ic, prev)
        if len(ia) < TA or len(ic) < TC:
            print(f"{proj:<16}{len(ia)}/{len(ic):<7}{n_orig:>8}{'样本不足，不降采样':>26}")
            continue
        counts = []
        for _ in range(n_rep):
            sa = rng.choice(ia, TA, replace=False)
            sc = rng.choice(ic, TC, replace=False)
            counts.append(test_all(tab, sa, sc, prev)[0])
        c = np.array(counts)
        print(f"{proj:<16}{len(ia)}/{len(ic):<7}{n_orig:>8}"
              f"{'   中位 %d　均值 %.1f　范围 %d–%d' % (int(np.median(c)), c.mean(), c.min(), c.max()):>28}")
    print()
    print("判读：若 PRJNA453621 降采样后回落到个位数，即与其余队列同一水平，")
    print("      说明 66 个显著属主要由样本量带来，原结果可用；")
    print("      若仍显著偏高，则存在功效之外的因素，须以 CLR 结果为准。")


# ------------------------------------------------------------------ 检验二
def clr_analysis(work, prev, pseudo):
    print()
    print("=" * 78)
    print(f"检验二　CLR 变换后重做差异分析（伪计数 {pseudo}）")
    print("=" * 78)
    meta = read_meta(os.path.join(work, "genus", "metadata.tsv"))
    per = {}
    print(f"{'队列':<16}{'受检属':>8}{'相对丰度显著':>14}{'CLR 后显著':>12}")
    print("-" * 78)
    for proj in PROJECTS:
        pc = os.path.join(work, "genus", f"{proj}_genus_count.tsv")
        pr = os.path.join(work, "genus", f"{proj}_genus_relab.tsv")
        if not (os.path.exists(pc) and os.path.exists(pr)):
            continue
        samples, cnt = read_table(pc)
        _, rel = read_table(pr)
        grp = np.array([meta.get(s, "") for s in samples])
        ia, ic = np.where(grp == "ASD")[0], np.where(grp == "CTRL")[0]

        genera = [g for g in cnt if g != "未定属"]
        M = np.vstack([cnt[g] for g in genera]) + pseudo      # 属 × 样本
        L = np.log(M)
        clr = L - L.mean(axis=0, keepdims=True)               # 每样本减该样本的对数均值
        clr_tab = {g: clr[i] for i, g in enumerate(genera)}
        # 流行度仍按原始计数判定，保持与相对丰度分析同一纳入集
        keep = {g: clr_tab[g] for g in genera if float(np.mean(cnt[g] > 0)) >= prev}

        n_rel, _ = test_all(rel, ia, ic, prev)
        n_clr, res = test_all(keep, ia, ic, -1.0)             # 纳入集已定，不再按 CLR 值过滤
        per[proj] = res
        print(f"{proj:<16}{len(keep):>8}{n_rel:>14}{n_clr:>12}")

        with open(os.path.join(work, "genus", f"{proj}_diff_clr.tsv"), "w") as fh:
            fh.write("genus\tcliffs_delta\tp\tFDR\n")
            for g in sorted(res, key=lambda k: res[k][1]):
                d, p, q = res[g]
                fh.write(f"{g}\t{d:.4f}\t{p:.3g}\t{q:.3g}\n")

    # 跨队列：沿用 V2.5 的判定（FDR<0.05 且 ≥3 队列同向），此处用 Stouffer 合并 p
    allg = sorted({g for r in per.values() for g in r})
    rows = []
    for g in allg:
        zs, ds, w = [], [], []
        for proj, r in per.items():
            if g not in r:
                continue
            d, p, q = r[g]
            z = stats.norm.isf(max(p, 1e-300) / 2) * (1 if d > 0 else -1)
            zs.append(z); ds.append(d); w.append(1.0)
        if not zs:
            continue
        Z = float(np.sum(np.array(zs) * np.array(w)) / math.sqrt(np.sum(np.array(w) ** 2)))
        pz = float(2 * stats.norm.sf(abs(Z)))
        same = max(sum(1 for d in ds if d > 0), sum(1 for d in ds if d < 0))
        rows.append([g, float(np.mean(ds)), pz, len(ds), same])
    qs = bh([r[2] for r in rows])
    sig = [(rows[i], qs[i]) for i in range(len(rows)) if qs[i] < 0.05 and rows[i][4] >= 3]
    sig.sort(key=lambda t: t[1])

    out = os.path.join(work, "genus", "meta_diff_clr.tsv")
    with open(out, "w") as fh:
        fh.write("genus\tmean_delta\tp_stouffer\tFDR\tk_cohorts\tsame_direction\n")
        for i in np.argsort([r[2] for r in rows]):
            r = rows[i]
            fh.write(f"{r[0]}\t{r[1]:.4f}\t{r[2]:.3g}\t{qs[i]:.3g}\t{r[3]}\t{r[4]}\n")

    print()
    print(f"CLR 跨队列：满足「FDR<0.05 且 ≥3 队列同向」{len(sig)} 个")
    if sig:
        print(f"{'属':<34}{'平均delta':>10}{'FDR':>11}{'队列':>6}{'同向':>6}")
        print("-" * 70)
        for r, q in sig[:25]:
            print(f"{r[0]:<34}{r[1]:>10.3f}{q:>11.3g}{r[3]:>6}{r[4]:>6}")
    print(f"\n输出：genus/<项目>_diff_clr.tsv、{out}")
    print("判读：若相对丰度下通过的 3 个属在 CLR 下仍通过，结论稳健；")
    print("      若 CLR 后显著数大幅下降而这 3 个仍在，说明成分性确实虚高了队列内计数，")
    print("      但不影响跨队列一致的结论。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=WORK)
    ap.add_argument("--prev", type=float, default=0.10)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--pseudo", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=20261125)
    ap.add_argument("--only", choices=["downsample", "clr"], default=None)
    a = ap.parse_args()
    if a.only in (None, "downsample"):
        downsample(a.work, a.prev, a.reps, a.seed)
    if a.only in (None, "clr"):
        clr_analysis(a.work, a.prev, a.pseudo)


if __name__ == "__main__":
    main()
