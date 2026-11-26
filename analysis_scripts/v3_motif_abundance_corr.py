#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v3_motif_abundance_corr.py — V3：motif 分数是否在测量其注释属的丰度？

要回答的问题
------------
旧流程把每个 30 nt motif 经 BLAST 注释到一个属，再用 motif 分数得出「某属在 ASD 中
更高/更低」。V2.6 的比对显示：旧流程判定稳健的 4 个属，在标准流程的读段相对丰度下
全部不复现（FDR 0.597–0.893）。两者测的究竟是不是同一件事，由本检验判定。

做法
----
对每一个「motif → 属」注释对，在样本间计算
    Spearman( 该 motif 的分数 , 该属的读段相对丰度 )
不复刻旧流程的聚合方式，直接检验注释关系本身是否成立。

零假设对照（本检验的关键）
--------------------------
把 motif 的属注释随机打乱后重算同样的相关。若真实注释的 ρ 分布与打乱后不可区分，
则注释不携带任何丰度信息 —— 这是最有说服力的证据形式，优于单看 ρ 的绝对值。

分层
----
按 motif 覆盖率分层报告。matrix_QC 显示中位 motif 仅出现在 0.45%–4.8% 的样本中，
极稀疏特征的相关系数不稳定，必须与覆盖率高的 motif 分开看。

依赖：numpy、scipy（dnabert2_env）
用法：python3 v3_motif_abundance_corr.py
      python3 v3_motif_abundance_corr.py --min-cov 0.2   # 只看覆盖率≥20%的 motif
"""
import argparse, csv, os, sys
from collections import defaultdict

try:
    import numpy as np
    from scipy import stats
except ImportError:
    sys.exit("需要 numpy 与 scipy：conda activate dnabert2_env")

print = __import__("functools").partial(print, flush=True)

DEAL = "/mnt/hpc/home/liyafei/06_Sena/dealmortifs/results/pathB_matrix_v25"
WORK = "/mnt/hpc/home/liyafei/06_Sena/asd_verify/02_baseline"
COHORT2PROJ = {"data2": "PRJNA644763", "data3": "PRJNA687773",
               "data4": "PRJNA529598", "data5": "PRJNA453621"}


def load_annotation(path, min_conf):
    m2g = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                if float(r.get("genus_conf", 0)) < min_conf:
                    continue
            except ValueError:
                continue
            g = (r.get("genus") or "").strip()
            s = (r.get("motif_seq") or "").strip()
            if g and s:
                m2g[s] = g
    return m2g


def load_X(path):
    """返回 (样本列表, motif 列表, 矩阵[样本×motif])"""
    with open(path, newline="") as fh:
        rd = csv.reader(fh)
        header = next(rd)
        motifs = header[1:]
        samples, rows = [], []
        for row in rd:
            samples.append(row[0])
            rows.append([float(x) if x else 0.0 for x in row[1:]])
    return samples, motifs, np.asarray(rows, dtype=float)


def load_relab(path):
    with open(path) as fh:
        samples = fh.readline().rstrip("\n").split("\t")[1:]
        d = {}
        for line in fh:
            f = line.rstrip("\n").split("\t")
            d[f[0]] = np.asarray([float(x) for x in f[1:]])
    return samples, d


def spearman_many(A, B):
    """A、B 形状相同 (n_pairs, n_samples)，逐行求 Spearman ρ。"""
    ra = stats.rankdata(A, axis=1)
    rb = stats.rankdata(B, axis=1)
    ra = ra - ra.mean(axis=1, keepdims=True)
    rb = rb - rb.mean(axis=1, keepdims=True)
    num = (ra * rb).sum(axis=1)
    den = np.sqrt((ra ** 2).sum(axis=1) * (rb ** 2).sum(axis=1))
    out = np.full(len(A), np.nan)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out


def describe(rho, label, indent="    "):
    r = rho[np.isfinite(rho)]
    if len(r) == 0:
        print(f"{indent}{label}: 无有效配对")
        return
    q = np.percentile(r, [25, 50, 75])
    print(f"{indent}{label}: n={len(r):<6} 中位 ρ={q[1]:+.3f}  "
          f"四分位 [{q[0]:+.3f}, {q[2]:+.3f}]  "
          f"ρ>0.3 占 {100*np.mean(r > 0.3):.1f}%  ρ>0.5 占 {100*np.mean(r > 0.5):.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deal", default=DEAL)
    ap.add_argument("--work", default=WORK)
    ap.add_argument("--min-conf", type=float, default=0.70)
    ap.add_argument("--min-cov", type=float, default=0.0,
                    help="只保留在该比例以上样本中检出的 motif")
    ap.add_argument("--seed", type=int, default=20261125)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    m2g = load_annotation(os.path.join(args.deal, "motif_annotation_genus_conf070.csv"),
                          args.min_conf)
    print(f"注释：{len(m2g)} 个 motif → {len(set(m2g.values()))} 个属"
          f"（genus_conf ≥ {args.min_conf}）\n")

    rows_out = []
    for cohort, proj in COHORT2PROJ.items():
        xp = os.path.join(args.deal, f"X_{cohort}.csv")
        rp = os.path.join(args.work, "genus", f"{proj}_genus_relab.tsv")
        if not (os.path.exists(xp) and os.path.exists(rp)):
            print(f"[跳过] {cohort}")
            continue

        xs, motifs, X = load_X(xp)
        rs, rel = load_relab(rp)
        common = [s for s in xs if s in set(rs)]
        if len(common) < 10:
            print(f"[跳过] {cohort}：共同样本仅 {len(common)} 个")
            continue
        xi = [xs.index(s) for s in common]
        ri = [rs.index(s) for s in common]
        X = X[xi, :]

        # 配对：motif 有注释，且该属在我们的表里
        pairs = [(j, m2g[m]) for j, m in enumerate(motifs)
                 if m in m2g and m2g[m] in rel]
        if args.min_cov > 0:
            cov = (X > 0).mean(axis=0)
            pairs = [(j, g) for j, g in pairs if cov[j] >= args.min_cov]
        if not pairs:
            print(f"[跳过] {cohort}：无可配对的 motif")
            continue

        A = np.vstack([X[:, j] for j, _ in pairs])
        B = np.vstack([rel[g][ri] for _, g in pairs])
        rho = spearman_many(A, B)

        # 零假设：把属注释在配对内随机打乱
        genera = [g for _, g in pairs]
        shuf = list(genera)
        rng.shuffle(shuf)
        Bn = np.vstack([rel[g][ri] for g in shuf])
        rho_null = spearman_many(A, Bn)

        cov = (X > 0).mean(axis=0)[[j for j, _ in pairs]]
        print(f"=== {cohort} / {proj}　共同样本 {len(common)}　"
              f"可配对 motif {len(pairs)}　涉及属 {len(set(genera))} ===")
        describe(rho, "真实注释")
        describe(rho_null, "随机打乱（零假设）")
        for lo, hi, name in [(0.0, 0.05, "覆盖率 <5%"), (0.05, 0.2, "覆盖率 5–20%"),
                             (0.2, 1.01, "覆盖率 ≥20%")]:
            sel = (cov >= lo) & (cov < hi)
            if sel.sum() >= 10:
                describe(rho[sel], f"  其中 {name}", indent="      ")

        r_ok = rho[np.isfinite(rho)]
        n_ok = rho_null[np.isfinite(rho_null)]
        if len(r_ok) > 10 and len(n_ok) > 10:
            u = stats.mannwhitneyu(r_ok, n_ok, alternative="greater")
            print(f"    真实 vs 零假设：中位差 {np.median(r_ok)-np.median(n_ok):+.3f}，"
                  f"单侧 Mann-Whitney p = {u.pvalue:.3g}")
        rows_out.append((cohort, proj, len(common), len(pairs),
                         float(np.nanmedian(rho)), float(np.nanmedian(rho_null))))
        print()

    out = os.path.join(args.work, "genus", "v3_motif_abundance_corr.tsv")
    with open(out, "w") as fh:
        fh.write("cohort\tproject\tn_samples\tn_pairs\tmedian_rho\tmedian_rho_null\n")
        for r in rows_out:
            fh.write("\t".join(str(x) for x in r) + "\n")

    print("=" * 76)
    print("判读")
    print("=" * 76)
    print("  · 真实注释的 ρ 分布若与随机打乱不可区分 → motif 分数不在测量其注释属的丰度，")
    print("    旧流程「某属在 ASD 中更高」的说法需重新定义含义。")
    print("  · 若真实明显高于零假设、且覆盖率≥20% 的一层 ρ 更高 → 注释确实携带丰度信息，")
    print("    新旧结果的差异应从统计处理而非测量对象去解释。")
    print("  · 覆盖率 <5% 的一层本身不可靠（matrix_QC 显示中位 motif 覆盖仅 0.45–4.8%），")
    print("    该层结果只作参考，结论以 ≥20% 一层为准。")
    print(f"\n输出：{out}")


if __name__ == "__main__":
    main()
