#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v3b_headtohead.py — V3b：严格纳入标准下，motif 路线与标准流程在同一批属上的正面对决

立论的变化
----------
V3 查明：覆盖率 ≥20% 的 motif 其分数确与注释属的读段相对丰度相关（四队列中位
ρ = 0.49–0.65），但这样的 motif 只覆盖 20 / 26 / 32 / 33 个属，而标准流程检验了
135 / 183 / 116 / 184 个属。**motif 路线覆盖的是标准流程的真子集，不是补集。**

因此「DNABERT 发现标准流程遗漏的菌」这一前提不成立。唯一还能成立的主张是
「对同样这些菌，motif 分数给出不同或更可靠的判断」。本脚本就检验这一点。

做法
----
1. 仅保留队列内覆盖率 ≥ MINCOV 的 motif；
2. 聚合到属：每样本对该属所有保留 motif 的分数求和，再除以该样本所有保留 motif
   的总分 —— 得到与相对丰度同量纲的「motif 导出丰度」，使两者可比；
3. 对该属做与 V2.5 完全相同的检验（Wilcoxon + Cliff's delta + BH-FDR + DL 随机效应）；
4. 与标准流程在**同一批属**上逐一对照：效应量相关、方向一致率、显著性一致率。

判读
----
· 效应量高度相关、方向一致 → 两者在测同一件事，motif 路线是更迂回的途径，
  其独立价值需另行论证。
· 效应量不相关 → 在已知 motif 分数确实跟踪丰度（V3）的前提下，差异只能来自
  聚合与统计处理，须逐项说明；不能再归因于「测到了别的东西」。

依赖：numpy、scipy（dnabert2_env）
用法：python3 v3b_headtohead.py
      python3 v3b_headtohead.py --min-cov 0.1    # 放宽门槛做敏感性分析
"""
import argparse, csv, math, os, sys
from collections import defaultdict

try:
    import numpy as np
    from scipy import stats
except ImportError:
    sys.exit("需要 numpy 与 scipy：conda activate dnabert2_env")

print = __import__("functools").partial(print, flush=True)

DEAL = "/mnt/hpc/home/liyafei/06_Sena/dealmortifs/results/pathB_matrix_v25"
WORK = "/mnt/hpc/home/liyafei/06_Sena/asd_verify/02_baseline"
C2P = {"data2": "PRJNA644763", "data3": "PRJNA687773",
       "data4": "PRJNA529598", "data5": "PRJNA453621"}


def load_ann(p, mc):
    d = {}
    with open(p, newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                if float(r.get("genus_conf", 0)) < mc:
                    continue
            except ValueError:
                continue
            g, s = (r.get("genus") or "").strip(), (r.get("motif_seq") or "").strip()
            if g and s:
                d[s] = g
    return d


def load_X(p):
    with open(p, newline="") as fh:
        rd = csv.reader(fh); h = next(rd)
        motifs = h[1:]; samples = []; rows = []
        for row in rd:
            samples.append(row[0]); rows.append([float(x) if x else 0.0 for x in row[1:]])
    return samples, motifs, np.asarray(rows, float)


def load_tsv(p):
    with open(p) as fh:
        s = fh.readline().rstrip("\n").split("\t")[1:]
        d = {}
        for line in fh:
            f = line.rstrip("\n").split("\t")
            d[f[0]] = np.asarray([float(x) for x in f[1:]])
    return s, d


def load_meta(p):
    m = {}
    with open(p) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            m[r["sample_id"]] = r["group"]
    return m


def delta(x, y):
    n1, n2 = len(x), len(y)
    r = stats.rankdata(np.concatenate([x, y]))
    return 2.0 * (r[:n1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n2) - 1.0


def bh(p):
    p = np.asarray(p, float); n = len(p)
    o = np.argsort(p)
    v = np.minimum.accumulate((p[o] * n / (np.arange(n) + 1))[::-1])[::-1]
    q = np.empty(n); q[o] = np.minimum(v, 1.0); return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deal", default=DEAL); ap.add_argument("--work", default=WORK)
    ap.add_argument("--min-cov", type=float, default=0.20)
    ap.add_argument("--min-conf", type=float, default=0.70)
    ap.add_argument("--fdr", type=float, default=0.05)
    a = ap.parse_args()

    m2g = load_ann(os.path.join(a.deal, "motif_annotation_genus_conf070.csv"), a.min_conf)
    meta = load_meta(os.path.join(a.work, "genus", "metadata.tsv"))
    print(f"纳入标准：motif 覆盖率 ≥ {a.min_cov:.0%}，genus_conf ≥ {a.min_conf}\n")

    motif_res, std_res = {}, {}
    for coh, proj in C2P.items():
        xp = os.path.join(a.deal, f"X_{coh}.csv")
        rp = os.path.join(a.work, "genus", f"{proj}_genus_relab.tsv")
        dp = os.path.join(a.work, "genus", f"{proj}_diff.tsv")
        if not all(os.path.exists(x) for x in (xp, rp, dp)):
            print(f"[跳过] {coh}"); continue

        xs, motifs, X = load_X(xp)
        rs, rel = load_tsv(rp)
        common = [s for s in xs if s in set(rs)]
        X = X[[xs.index(s) for s in common], :]
        grp = np.array([meta.get(s, "") for s in common])
        ia, ic = np.where(grp == "ASD")[0], np.where(grp == "CTRL")[0]

        cov = (X > 0).mean(axis=0)
        keep = [j for j, m in enumerate(motifs)
                if m in m2g and m2g[m] in rel and cov[j] >= a.min_cov]
        if not keep:
            print(f"[跳过] {coh}：无合格 motif"); continue

        # 聚合到属：属内 motif 分数求和 ÷ 该样本全部保留 motif 的总分
        bygen = defaultdict(list)
        for j in keep:
            bygen[m2g[motifs[j]]].append(j)
        tot = X[:, keep].sum(axis=1)
        tot[tot == 0] = np.nan

        names, ps, ds = [], [], []
        for g, idx in bygen.items():
            v = X[:, idx].sum(axis=1) / tot
            v = np.nan_to_num(v, nan=0.0)
            if np.all(v == v[0]):
                continue
            ps.append(float(stats.mannwhitneyu(v[ia], v[ic], alternative="two-sided").pvalue))
            ds.append(delta(v[ia], v[ic])); names.append(g)
        q = bh(ps)
        motif_res[coh] = {g: (d, p, qq) for g, d, p, qq in zip(names, ds, ps, q)}

        # 标准流程同队列结果
        sr = {}
        with open(dp) as fh:
            rd = csv.DictReader(fh, delimiter="\t")
            for r in rd:
                sr[r["genus"]] = (float(r["cliffs_delta"]), float(r["p"]), float(r["FDR"]))
        std_res[coh] = sr

        shared = [g for g in names if g in sr]
        print(f"=== {coh} / {proj}　样本 {len(common)}（ASD {len(ia)} / CTRL {len(ic)}）===")
        print(f"    合格 motif {len(keep)}　聚合得属 {len(names)}　标准流程检验属 {len(sr)}　"
              f"两者共有 {len(shared)}")
        if len(shared) >= 5:
            dm = np.array([motif_res[coh][g][0] for g in shared])
            dsd = np.array([sr[g][0] for g in shared])
            rho = stats.spearmanr(dm, dsd).statistic
            same = int(np.sum(np.sign(dm) == np.sign(dsd)))
            sm = sum(1 for g in shared if motif_res[coh][g][2] < a.fdr)
            ss = sum(1 for g in shared if sr[g][2] < a.fdr)
            both = sum(1 for g in shared if motif_res[coh][g][2] < a.fdr and sr[g][2] < a.fdr)
            print(f"    效应量 Spearman ρ = {rho:+.3f}　方向一致 {same}/{len(shared)}"
                  f"（{100*same/len(shared):.0f}%）")
            print(f"    FDR<{a.fdr} 显著：motif 路线 {sm}　标准流程 {ss}　两者皆显著 {both}")
        print()

    # 共有属的逐属对照表
    allshared = sorted({g for c in motif_res for g in motif_res[c] if g in std_res.get(c, {})})
    out = os.path.join(a.work, "genus", "v3b_headtohead.tsv")
    with open(out, "w") as fh:
        fh.write("cohort\tgenus\tmotif_delta\tmotif_FDR\tstd_delta\tstd_FDR\tsame_direction\n")
        for coh in motif_res:
            for g in sorted(motif_res[coh]):
                if g not in std_res.get(coh, {}):
                    continue
                md, _, mq = motif_res[coh][g]
                sd, _, sq = std_res[coh][g]
                fh.write(f"{coh}\t{g}\t{md:.4f}\t{mq:.3g}\t{sd:.4f}\t{sq:.3g}"
                         f"\t{'是' if np.sign(md)==np.sign(sd) else '否'}\n")
    print("=" * 76)
    print(f"逐属对照表：{out}")
    print("判读：效应量 ρ 高且方向一致率高 → 两者在测同一件事，motif 路线是更迂回的途径；")
    print("      ρ 低 → 在 V3 已证明 motif 跟踪丰度的前提下，差异只能归因于聚合与统计处理。")


if __name__ == "__main__":
    main()
