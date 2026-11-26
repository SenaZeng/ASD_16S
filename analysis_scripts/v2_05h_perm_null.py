#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v2_05h_perm_null.py — 给 v2_05g 的方向一致性加置换零分布

为什么需要
----------
v2_05g 用二项检验判断"同向率是否异于 50%"，这个检验【不成立】：
同一队列内各属的 delta 不独立 —— 相对丰度受和为 1 约束，一个属升高必然
压低其他属。因此 95 或 122 个属不是 95 或 122 个独立观测，二项 p 值偏小
（反保守）。

后果有方向性：
  · v2_05g 的【阴性】结论不受影响 —— 一个反保守的检验都查不出东西，
    阴性更站得住（453621 的 68 个显著属 ≈ 偶然；各队列两两同向率 ≈ 偶然）。
  · v2_05g 唯一的【阳性】结论正好落在这个缺陷上 ——
    644763~529598 同向率 34.7%（二项 p=0.0038）、大效应属 0/10（p=0.00195）。
    必须用置换零分布重判。

置换设计
--------
零假设：队列内 ASD/CTRL 标签可交换。在【抽平后】的矩阵上置换标签，
保留属间组成性耦合与测序深度结构，重算 delta，重算同向率。

关键加速：delta 是秩和的单调函数，而秩按属在全样本上计算，置换标签
不改变秩。故只需对每个队列算一次 rankdata(axis=1)，之后每次置换只是
取列子集求和：
    delta = 2*(R[:, I].sum(1) - n1(n1+1)/2)/(n1*n2) - 1

第三节的 453621 显著属对齐检验：只置换【参照队列】的标签，
保持 453621 的显著属集合固定，这样检验的是"参照队列的方向是否与
453621 对齐超过偶然"，而不受选择效应污染。

用法：python3 v2_05h_perm_null.py [--nperm 999]
"""
import argparse, csv, itertools, os
import numpy as np
from scipy import stats

print = __import__("functools").partial(print, flush=True)
WORK = "/mnt/hpc/home/liyafei/06_Sena/asd_verify/02_baseline"
ALL = ["PRJNA644763", "PRJNA687773", "PRJNA529598", "PRJNA453621"]
REGION = {"PRJNA644763": "V3-V4", "PRJNA687773": "V4-V5",
          "PRJNA529598": "V4?", "PRJNA453621": "V4?"}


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


def deltas_from_ranks(R, I, n1, n2):
    """R: (G, N) 已按属求秩；I: 长度 n1 的列索引"""
    R1 = R[:, I].sum(axis=1)
    return 2.0 * (R1 - n1 * (n1 + 1) / 2.0) / (n1 * n2) - 1.0


def bh(p):
    p = np.asarray(p, float); n = len(p)
    o = np.argsort(p); v = np.minimum.accumulate((p[o] * n / (np.arange(n) + 1))[::-1])[::-1]
    q = np.empty(n); q[o] = np.minimum(v, 1.0); return q


def emp_p(obs, null):
    """双侧经验 p：含观测自身，(1+更极端数)/(1+B)"""
    null = np.asarray(null, float)
    c = float(np.mean(null))
    more = int(np.sum(np.abs(null - c) >= abs(obs - c)))
    return (1.0 + more) / (1.0 + len(null))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=WORK)
    ap.add_argument("--prev", type=float, default=0.10)
    ap.add_argument("--rarefy-q", type=float, default=0.10)
    ap.add_argument("--nperm", type=int, default=999)
    ap.add_argument("--seed", type=int, default=20261126)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    B = a.nperm

    md = {}
    with open(os.path.join(a.work, "genus", "metadata.tsv")) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            md[r["sample_id"]] = r["group"]

    C = {}
    print(f"载入与抽平（置换次数 {B}）")
    for proj in ALL:
        p = os.path.join(a.work, "genus", f"{proj}_genus_count.tsv")
        if not os.path.exists(p): continue
        samples, names, M = read_counts(p)
        depth = int(np.quantile(M.sum(axis=0), a.rarefy_q))
        Mr = rarefy(M, depth, rng)
        keep = ~np.isnan(Mr[0, :]); Mr = Mr[:, keep]
        ss = [s for s, k in zip(samples, keep) if k]
        grp = np.array([md.get(s, "") for s in ss])
        ia = np.where(grp == "ASD")[0]; ic = np.where(grp == "CTRL")[0]
        R_all = Mr / Mr.sum(axis=0, keepdims=True)
        gi = [i for i, g in enumerate(names)
              if g != "未定属" and np.mean(R_all[i] > 0) >= a.prev
              and not np.all(R_all[i] == R_all[i][0])]
        gn = [names[i] for i in gi]
        V = R_all[gi, :]
        Rk = stats.rankdata(V, axis=1)
        n1, n2 = len(ia), len(ic)
        d_obs = deltas_from_ranks(Rk, ia, n1, n2)
        pv = np.array([stats.mannwhitneyu(V[k, ia], V[k, ic],
                                          alternative="two-sided").pvalue
                       for k in range(len(gn))])
        q = bh(pv)
        # 预生成置换 delta 矩阵 (B, G)
        idx_all = np.arange(n1 + n2)
        D = np.empty((B, len(gn)))
        for b in range(B):
            I = rng.permutation(idx_all)[:n1]
            D[b] = deltas_from_ranks(Rk, I, n1, n2)
        C[proj] = dict(gn=gn, d=d_obs, q=q, D=D, n=len(ss))
        print(f"  {proj} ({REGION[proj]}): 样本 {len(ss)}　属 {len(gn)}　"
              f"FDR<0.05 {int(np.sum(q < 0.05))}")
    print()

    print("=" * 78)
    print("一　两两同向率：观测 vs 置换零分布")
    print("=" * 78)
    print(f"  {'队列对':<26}{'共有':>6}{'观测':>8}{'零均值':>8}{'零95%区间':>17}{'置换p':>9}")
    for p1, p2 in itertools.combinations([p for p in ALL if p in C], 2):
        g1 = {g: i for i, g in enumerate(C[p1]["gn"])}
        g2 = {g: i for i, g in enumerate(C[p2]["gn"])}
        sh = sorted(set(g1) & set(g2))
        if len(sh) < 10: continue
        i1 = np.array([g1[g] for g in sh]); i2 = np.array([g2[g] for g in sh])
        obs = float(np.mean(np.sign(C[p1]["d"][i1]) == np.sign(C[p2]["d"][i2])))
        s1 = np.sign(C[p1]["D"][:, i1]); s2 = np.sign(C[p2]["D"][:, i2])
        null = np.mean(s1 == s2, axis=1)
        lo, hi = np.percentile(null, [2.5, 97.5])
        print(f"  {p1[-6:]}~{p2[-6:]} ({REGION[p1]}/{REGION[p2]})".ljust(28)
              + f"{len(sh):>4}{obs*100:>7.1f}%{np.mean(null)*100:>7.1f}%"
              + f"   [{lo*100:>5.1f}%,{hi*100:>6.1f}%]{emp_p(obs, null):>9.3g}")
    print()

    print("=" * 78)
    print("二　delta 的 Spearman 相关：观测 vs 置换零分布")
    print("=" * 78)
    print(f"  {'队列对':<26}{'观测ρ':>9}{'零均值':>8}{'零95%区间':>19}{'置换p':>9}")
    for p1, p2 in itertools.combinations([p for p in ALL if p in C], 2):
        g1 = {g: i for i, g in enumerate(C[p1]["gn"])}
        g2 = {g: i for i, g in enumerate(C[p2]["gn"])}
        sh = sorted(set(g1) & set(g2))
        if len(sh) < 10: continue
        i1 = np.array([g1[g] for g in sh]); i2 = np.array([g2[g] for g in sh])
        obs = float(stats.spearmanr(C[p1]["d"][i1], C[p2]["d"][i2]).statistic)
        null = np.array([stats.spearmanr(C[p1]["D"][b, i1],
                                         C[p2]["D"][b, i2]).statistic
                         for b in range(B)])
        lo, hi = np.percentile(null, [2.5, 97.5])
        print(f"  {p1[-6:]}~{p2[-6:]} ({REGION[p1]}/{REGION[p2]})".ljust(28)
              + f"{obs:>+8.3f}{np.mean(null):>+8.3f}"
              + f"   [{lo:>+6.3f},{hi:>+7.3f}]{emp_p(obs, null):>9.3g}")
    print()

    print("=" * 78)
    print("三　453621 的显著属：参照队列方向是否对齐（只置换参照队列）")
    print("=" * 78)
    src = "PRJNA453621"
    if src in C:
        sigset = [C[src]["gn"][i] for i in np.where(C[src]["q"] < 0.05)[0]]
        sd = {g: C[src]["d"][i] for i, g in enumerate(C[src]["gn"])}
        print(f"  453621 显著属 {len(sigset)} 个")
        for ref in [p for p in ALL if p in C and p != src]:
            gr = {g: i for i, g in enumerate(C[ref]["gn"])}
            sh = [g for g in sigset if g in gr]
            if len(sh) < 5:
                print(f"    vs {ref[-6:]}: 可比 {len(sh)}，不检验"); continue
            ii = np.array([gr[g] for g in sh])
            ssrc = np.sign(np.array([sd[g] for g in sh]))
            obs = float(np.mean(np.sign(C[ref]["d"][ii]) == ssrc))
            null = np.mean(np.sign(C[ref]["D"][:, ii]) == ssrc[None, :], axis=1)
            lo, hi = np.percentile(null, [2.5, 97.5])
            print(f"    vs {ref[-6:]} ({REGION[ref]}): 可比 {len(sh):>3}　"
                  f"观测 {obs*100:>5.1f}%　零 {np.mean(null)*100:>5.1f}% "
                  f"[{lo*100:.1f}%,{hi*100:.1f}%]　置换p={emp_p(obs, null):.3g}")
    print()

    print("=" * 78)
    print("四　644763~529598：大效应属（两侧 |delta|>0.2）同向率")
    print("=" * 78)
    p1, p2 = "PRJNA644763", "PRJNA529598"
    if p1 in C and p2 in C:
        g1 = {g: i for i, g in enumerate(C[p1]["gn"])}
        g2 = {g: i for i, g in enumerate(C[p2]["gn"])}
        sh = sorted(set(g1) & set(g2))
        i1 = np.array([g1[g] for g in sh]); i2 = np.array([g2[g] for g in sh])
        d1, d2 = C[p1]["d"][i1], C[p2]["d"][i2]
        m = (np.abs(d1) > 0.2) & (np.abs(d2) > 0.2)
        obs = float(np.mean(np.sign(d1[m]) == np.sign(d2[m]))) if m.sum() else float("nan")
        null, sizes = [], []
        for b in range(B):
            b1, b2 = C[p1]["D"][b, i1], C[p2]["D"][b, i2]
            mb = (np.abs(b1) > 0.2) & (np.abs(b2) > 0.2)
            if mb.sum() >= 3:
                null.append(float(np.mean(np.sign(b1[mb]) == np.sign(b2[mb]))))
                sizes.append(int(mb.sum()))
        null = np.array(null)
        lo, hi = np.percentile(null, [2.5, 97.5])
        print(f"  观测：{int(m.sum())} 个属，同向 {int(np.sum(np.sign(d1[m])==np.sign(d2[m])))} "
              f"（{obs*100:.1f}%）")
        print(f"  零分布：{len(null)}/{B} 次置换有≥3 个属（中位属数 {int(np.median(sizes))}）　"
              f"均值 {np.mean(null)*100:.1f}%　95% 区间 [{lo*100:.1f}%, {hi*100:.1f}%]")
        print(f"  置换 p = {emp_p(obs, null):.4g}")
    print()
    print("判读：置换 p 才是有效 p。二项 p 显著而置换 p 不显著者，为组成性耦合造成的假阳性。")


if __name__ == "__main__":
    main()
