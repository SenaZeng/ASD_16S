#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v2_05b_diff.py — V2.5b：标准流程基线的属水平差异分析（ASD vs CTRL）

这一步产出什么
--------------
这是**标准流程基线**的最终产物：按常规 16S 分析（ASV → 属 → 非参数检验 → 多重校正
→ 随机效应合并）得出的 ASD 相关属清单。它的用途是作为对照，回答「DNABERT 路线
找到的属，有多少是标准流程本来就能找到的，有多少是它独有的」。

判定标准（分析前写定，不得事后调整）
------------------------------------
  流行度过滤：某属在该队列中检出率 ≥ PREV（默认 0.10）才纳入检验
  队列内检验：Wilcoxon 秩和检验（Mann-Whitney U），双侧
  效应量    ：Cliff's delta，自举 1000 次给出标准误
  队列内校正：Benjamini-Hochberg FDR
  跨队列合并：DerSimonian-Laird 随机效应模型，报告 Q、I²、合并 delta 与 p
  显著判定  ：队列内 FDR < 0.05；合并层面 FDR < 0.05 且至少 3 个队列方向一致

为什么用随机效应而非固定效应
----------------------------
四个队列覆盖三个不同 16S 可变区（V3–V4 / V4–V5 / V4 ×2），属级分辨率亦不同
（87.3% / 79.5% / 77.3% / 76.4%），真实效应不可假定同质。I² 须如实报告。

依赖：numpy、scipy（在 dnabert2_env 中已装）
用法：python3 v2_05b_diff.py            # 默认参数
      python3 v2_05b_diff.py --prev 0.2 --boot 2000
"""
import argparse, csv, math, os, sys

print = __import__("functools").partial(print, flush=True)

try:
    import numpy as np
    from scipy import stats
except ImportError:
    sys.exit("需要 numpy 与 scipy。请在已安装它们的环境中运行：conda activate dnabert2_env")

WORK = "/mnt/hpc/home/liyafei/06_Sena/asd_verify/02_baseline"
PROJECTS = ["PRJNA644763", "PRJNA687773", "PRJNA529598", "PRJNA453621"]


def read_relab(path):
    with open(path) as fh:
        samples = fh.readline().rstrip("\n").split("\t")[1:]
        data = {}
        for line in fh:
            f = line.rstrip("\n").split("\t")
            data[f[0]] = np.array([float(x) for x in f[1:]])
    return samples, data


def read_meta(path):
    m = {}
    with open(path) as fh:
        rd = csv.DictReader(fh, delimiter="\t")
        for r in rd:
            m[r["sample_id"]] = (r["project"], r["group"])
    return m


def cliffs_delta(x, y):
    """delta = P(x>y) - P(x<y)，由 Mann-Whitney U 换算，与检验同源。"""
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return float("nan")
    u = stats.mannwhitneyu(x, y, alternative="two-sided").statistic
    return 2.0 * u / (n1 * n2) - 1.0


def boot_se(x, y, n_boot, rng):
    """自举标准误，全向量化。

    不在循环里调用 scipy 的检验函数 —— 那样 1000 次自举 × 数百个属 × 4 个队列
    会产生上百万次函数调用。改为一次性生成全部自举样本，用 rankdata 沿样本轴
    批量求秩，再由 U 统计量直接换算 delta。结果与逐次调用完全等价（秩和定义相同），
    速度相差两个数量级。
    """
    n1, n2 = len(x), len(y)
    if n1 < 2 or n2 < 2:
        return float("nan")
    xb = x[rng.integers(0, n1, (n_boot, n1))]
    yb = y[rng.integers(0, n2, (n_boot, n2))]
    comb = np.concatenate([xb, yb], axis=1)          # (n_boot, n1+n2)
    r = stats.rankdata(comb, axis=1)                 # 平均秩，正确处理并列（零值很多）
    R1 = r[:, :n1].sum(axis=1)
    u = R1 - n1 * (n1 + 1) / 2.0
    deltas = 2.0 * u / (n1 * n2) - 1.0
    s = float(np.std(deltas, ddof=1))
    return s if s > 1e-9 else float("nan")


def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(n)
    q[order] = np.minimum(ranked, 1.0)
    return q


def dl_meta(effects, ses):
    """DerSimonian-Laird 随机效应。返回 (合并效应, SE, p, Q, I², k)。"""
    e = np.asarray(effects, float)
    s = np.asarray(ses, float)
    ok = np.isfinite(e) & np.isfinite(s) & (s > 0)
    e, s = e[ok], s[ok]
    k = len(e)
    if k == 0:
        return (float("nan"),) * 5 + (0,)
    if k == 1:
        z = e[0] / s[0]
        return e[0], s[0], 2 * stats.norm.sf(abs(z)), 0.0, 0.0, 1
    w = 1.0 / s**2
    fixed = np.sum(w * e) / np.sum(w)
    Q = float(np.sum(w * (e - fixed) ** 2))
    c = np.sum(w) - np.sum(w**2) / np.sum(w)
    tau2 = max(0.0, (Q - (k - 1)) / c) if c > 0 else 0.0
    I2 = max(0.0, 100.0 * (Q - (k - 1)) / Q) if Q > 0 else 0.0
    wr = 1.0 / (s**2 + tau2)
    pooled = float(np.sum(wr * e) / np.sum(wr))
    se = float(math.sqrt(1.0 / np.sum(wr)))
    p = float(2 * stats.norm.sf(abs(pooled / se))) if se > 0 else float("nan")
    return pooled, se, p, Q, I2, k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=WORK)
    ap.add_argument("--prev", type=float, default=0.10, help="流行度阈值，默认 0.10")
    ap.add_argument("--boot", type=int, default=1000, help="自举次数，默认 1000")
    ap.add_argument("--seed", type=int, default=20261125)
    ap.add_argument("--fdr", type=float, default=0.05)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    gdir = os.path.join(args.work, "genus")
    meta = read_meta(os.path.join(gdir, "metadata.tsv"))

    print(f"判定标准：流行度≥{args.prev}  Wilcoxon 秩和  Cliff's delta（自举{args.boot}次）"
          f"  BH-FDR<{args.fdr}  DL 随机效应\n")

    per = {}      # proj -> {genus: (delta, se, p, n1, n2, prevalence)}
    for proj in PROJECTS:
        path = os.path.join(gdir, f"{proj}_genus_relab.tsv")
        if not os.path.exists(path):
            print(f"[跳过] {proj}")
            continue
        samples, tab = read_relab(path)
        grp = np.array([meta.get(s, (None, None))[1] for s in samples])
        ia = np.where(grp == "ASD")[0]
        ic = np.where(grp == "CTRL")[0]
        res, names, praw = {}, [], []
        for g, v in tab.items():
            if g == "未定属":
                continue
            prev = float(np.mean(v > 0))
            if prev < args.prev:
                continue
            x, y = v[ia], v[ic]
            if np.all(np.concatenate([x, y]) == 0):
                continue
            p = float(stats.mannwhitneyu(x, y, alternative="two-sided").pvalue)
            d = cliffs_delta(x, y)
            se = boot_se(x, y, args.boot, rng)
            res[g] = [d, se, p, len(ia), len(ic), prev, None]
            names.append(g); praw.append(p)
        q = bh_fdr(praw)
        for g, qq in zip(names, q):
            res[g][6] = float(qq)
        per[proj] = res
        nsig = sum(1 for g in res if res[g][6] < args.fdr)
        print(f"{proj}: 检验 {len(res)} 个属（ASD {len(ia)} / CTRL {len(ic)}），"
              f"FDR<{args.fdr} 显著 {nsig} 个")

        with open(os.path.join(gdir, f"{proj}_diff.tsv"), "w") as fh:
            fh.write("genus\tcliffs_delta\tse\tp\tFDR\tprevalence\tn_ASD\tn_CTRL\n")
            for g in sorted(res, key=lambda k: res[k][2]):
                d, se, p, n1, n2, pv, qq = res[g]
                fh.write(f"{g}\t{d:.4f}\t{se:.4f}\t{p:.3g}\t{qq:.3g}\t{pv:.3f}\t{n1}\t{n2}\n")

    # ---------------- 跨队列合并 ----------------
    all_g = sorted({g for r in per.values() for g in r})
    rows, pmeta = [], []
    for g in all_g:
        eff = [per[p][g][0] for p in per if g in per[p]]
        ses = [per[p][g][1] for p in per if g in per[p]]
        cohorts = [p for p in per if g in per[p]]
        pooled, se, p, Q, I2, k = dl_meta(eff, ses)
        signs = [1 if e > 0 else (-1 if e < 0 else 0) for e in eff if np.isfinite(e)]
        same = max(signs.count(1), signs.count(-1)) if signs else 0
        rows.append([g, pooled, se, p, Q, I2, k, same, len(cohorts)])
        pmeta.append(p if np.isfinite(p) else 1.0)
    qmeta = bh_fdr(pmeta)

    out = os.path.join(gdir, "meta_diff.tsv")
    with open(out, "w") as fh:
        fh.write("genus\tpooled_delta\tse\tp\tFDR\tQ\tI2\tk_cohorts\tsame_direction\n")
        idx = np.argsort(pmeta)
        for i in idx:
            r = rows[i]
            fh.write(f"{r[0]}\t{r[1]:.4f}\t{r[2]:.4f}\t{r[3]:.3g}\t{qmeta[i]:.3g}"
                     f"\t{r[4]:.2f}\t{r[5]:.1f}\t{r[6]}\t{r[7]}\n")

    sig = [(rows[i], qmeta[i]) for i in range(len(rows))
           if qmeta[i] < args.fdr and rows[i][7] >= 3]
    sig.sort(key=lambda t: t[1])

    print(f"\n跨队列合并：{len(all_g)} 个属")
    print(f"满足「FDR<{args.fdr} 且 ≥3 个队列方向一致」：{len(sig)} 个\n")
    if sig:
        print(f"{'属':<34}{'合并delta':>10}{'FDR':>11}{'I²':>7}{'队列数':>7}{'同向':>6}")
        print("-" * 76)
        for r, qq in sig[:30]:
            print(f"{r[0]:<34}{r[1]:>10.3f}{qq:>11.3g}{r[5]:>6.0f}%{r[6]:>7}{r[7]:>6}")
        if len(sig) > 30:
            print(f"… 另有 {len(sig)-30} 个，见 {out}")
    print(f"\n输出：{gdir}/<项目>_diff.tsv、{out}")
    print("delta > 0 表示 ASD 组更高；I² 越大表示队列间异质性越强（可变区差异是已知来源之一）")


if __name__ == "__main__":
    main()
