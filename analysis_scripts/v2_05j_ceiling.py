#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v2_05j_ceiling.py — 可重复性上限：队列内折半 vs 队列间，同样本量下对比

为什么这是方案一的关键分析
--------------------------
本文的中心论点是"队列间方向一致性只处于偶然水平"（v2_05h：≤56.5%，置换 p>0.27）。
审稿人必然问：**有共享信号时一致性应该是多少？**

没有这个标尺，50% 有两种解释无法区分：
  解释一　队列之间真的不一致（我们的论点）
  解释二　在这个样本量和噪声水平下，任何一致性都测不出来（论点作废）

队列内折半给出答案：同一个队列、同一人群、同一批次，随机劈成两半各算 delta，
两半之间的一致率就是**在该样本量下可达到的上限**。
若队列内折半达到 70–80% 而队列间只有 52%，解释二排除，论点成立。

关键设计：同样本量对比
----------------------
队列内折半用的是 n/2，而 v2_05h 的队列间比较用的是全样本。直接比不公平。
因此本脚本的队列间比较也取各队列的随机一半，两者处于同一样本量区间：

  队列内：X 的半 A  vs  X 的半 B（互斥）
  队列间：X 的半 A  vs  Y 的半 A

两者的每组样本数同阶，噪声水平同阶，唯一差别是来自同一队列还是不同队列。

第三节：可检出效应量
--------------------
用置换零分布的 delta 标准差，直接给出各队列及"干净队列组合 C"能检出的
最小效应量。这把"组合 C 没查出东西"从"不存在"变成"低于检出限"。

用法：python3 v2_05j_ceiling.py [--nsplit 200]
"""
import argparse, csv, hashlib, itertools, os
import numpy as np
from scipy import stats

print = __import__("functools").partial(print, flush=True)
WORK = "/mnt/hpc/home/liyafei/06_Sena/asd_verify/02_baseline"
ORDER = ["PRJNA644763", "PRJNA687773", "PRJNA529598", "PRJNA453621"]
REGION = {"PRJNA644763": "V3-V4", "PRJNA687773": "V4-V5",
          "PRJNA529598": "V4?", "PRJNA453621": "V4?"}
MIN_PER_GROUP_HALF = 8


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


def deltas_subset(R, ia, ic, prev):
    """在给定样本子集上算每个属的 delta；返回 (mask_tested, deltas)"""
    cols = np.concatenate([ia, ic])
    V = R[:, cols]
    ok = (np.mean(V > 0, axis=1) >= prev) & (V.max(axis=1) > V.min(axis=1))
    n1, n2 = len(ia), len(ic)
    r = stats.rankdata(V[ok], axis=1)
    R1 = r[:, :n1].sum(axis=1)
    d = 2.0 * (R1 - n1 * (n1 + 1) / 2.0) / (n1 * n2) - 1.0
    return ok, d


def conc(ok1, d1, ok2, d2):
    """两组结果在共同受检属上的同向率与 Spearman"""
    both = ok1 & ok2
    if both.sum() < 10: return None
    x = d1[np.searchsorted(np.flatnonzero(ok1), np.flatnonzero(both))]
    y = d2[np.searchsorted(np.flatnonzero(ok2), np.flatnonzero(both))]
    agree = float(np.mean(np.sign(x) == np.sign(y)))
    rho = float(stats.spearmanr(x, y).statistic)
    return int(both.sum()), agree, rho


def halves(ia, ic, rng):
    a = rng.permutation(ia); c = rng.permutation(ic)
    ha, hc = len(a) // 2, len(c) // 2
    return (a[:ha], c[:hc]), (a[ha:2 * ha], c[hc:2 * hc])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=WORK)
    ap.add_argument("--prev", type=float, default=0.10)
    ap.add_argument("--rarefy-q", type=float, default=0.10)
    ap.add_argument("--nsplit", type=int, default=200)
    ap.add_argument("--nperm", type=int, default=499)
    ap.add_argument("--seed", type=int, default=20261126)
    a = ap.parse_args()
    S = a.nsplit

    md = {}
    with open(os.path.join(a.work, "genus", "metadata.tsv")) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            md[r["sample_id"]] = r["group"]

    C = {}
    for proj in ORDER:
        p = os.path.join(a.work, "genus", f"{proj}_genus_count.tsv")
        if not os.path.exists(p): continue
        rng = np.random.default_rng(seed_for(proj, a.seed))
        samples, names, M = read_counts(p)
        depth = int(np.quantile(M.sum(axis=0), a.rarefy_q))
        Mr = rarefy(M, depth, rng)
        keep = ~np.isnan(Mr[0, :]); Mr = Mr[:, keep]
        ss = [s for s, k in zip(samples, keep) if k]
        grp = np.array([md.get(s, "") for s in ss])
        gi = [i for i, g in enumerate(names) if g != "未定属"]
        R = (Mr / Mr.sum(axis=0, keepdims=True))[gi, :]
        C[proj] = dict(gn=[names[i] for i in gi], R=R,
                       ia=np.where(grp == "ASD")[0], ic=np.where(grp == "CTRL")[0],
                       rng=np.random.default_rng(seed_for(proj + "/split", a.seed)))
        print(f"  {proj} ({REGION[proj]}): 抽平 {depth:,}，"
              f"ASD {len(C[proj]['ia'])} / CTRL {len(C[proj]['ic'])}")
    print()

    print("=" * 78)
    print("一　队列内折半一致性（可达到的上限，样本量为 n/2）")
    print("=" * 78)
    print(f"  {'队列':<28}{'每半 A/C':>11}{'共有属':>7}{'同向率中位':>11}{'95%范围':>17}{'ρ中位':>8}")
    ceiling = {}
    for proj in [p for p in ORDER if p in C]:
        d = C[proj]
        if len(d["ia"]) // 2 < MIN_PER_GROUP_HALF or len(d["ic"]) // 2 < MIN_PER_GROUP_HALF:
            print(f"  {proj} ({REGION[proj]}): 每半不足 {MIN_PER_GROUP_HALF} 例/组，跳过"); continue
        ag, rh, ng = [], [], []
        for _ in range(S):
            (a1, c1), (a2, c2) = halves(d["ia"], d["ic"], d["rng"])
            o1, x1 = deltas_subset(d["R"], a1, c1, a.prev)
            o2, x2 = deltas_subset(d["R"], a2, c2, a.prev)
            r = conc(o1, x1, o2, x2)
            if r: ng.append(r[0]); ag.append(r[1]); rh.append(r[2])
        if not ag: continue
        ceiling[proj] = (float(np.median(ag)), float(np.median(rh)))
        lo, hi = np.percentile(ag, [2.5, 97.5])
        print(f"  {proj} ({REGION[proj]})".ljust(30)
              + f"{len(d['ia'])//2}/{len(d['ic'])//2}".rjust(9)
              + f"{int(np.median(ng)):>7}{np.median(ag)*100:>10.1f}%"
              + f"   [{lo*100:>5.1f}%,{hi*100:>6.1f}%]{np.median(rh):>+8.3f}")
    print()

    print("=" * 78)
    print("二　队列间一致性（各取随机一半，与第一节同样本量）")
    print("=" * 78)
    print(f"  {'队列对':<30}{'共有属':>7}{'同向率中位':>11}{'95%范围':>17}{'ρ中位':>8}")
    cross = {}
    for p1, p2 in itertools.combinations([p for p in ORDER if p in C], 2):
        d1, d2 = C[p1], C[p2]
        if min(len(d1["ia"]), len(d2["ia"])) // 2 < MIN_PER_GROUP_HALF: continue
        ag, rh, ng = [], [], []
        for _ in range(S):
            (a1, c1), _ = halves(d1["ia"], d1["ic"], d1["rng"])
            (a2, c2), _ = halves(d2["ia"], d2["ic"], d2["rng"])
            o1, x1 = deltas_subset(d1["R"], a1, c1, a.prev)
            o2, x2 = deltas_subset(d2["R"], a2, c2, a.prev)
            g1 = {g: k for k, g in enumerate(np.array(d1["gn"])[o1])}
            g2 = {g: k for k, g in enumerate(np.array(d2["gn"])[o2])}
            sh = sorted(set(g1) & set(g2))
            if len(sh) < 10: continue
            u = np.array([x1[g1[g]] for g in sh]); v = np.array([x2[g2[g]] for g in sh])
            ng.append(len(sh)); ag.append(float(np.mean(np.sign(u) == np.sign(v))))
            rh.append(float(stats.spearmanr(u, v).statistic))
        if not ag: continue
        cross[(p1, p2)] = float(np.median(ag))
        lo, hi = np.percentile(ag, [2.5, 97.5])
        same = "同区" if REGION[p1] == REGION[p2] else "异区"
        print(f"  {p1[-6:]}~{p2[-6:]} ({same})".ljust(32)
              + f"{int(np.median(ng)):>7}{np.median(ag)*100:>10.1f}%"
              + f"   [{lo*100:>5.1f}%,{hi*100:>6.1f}%]{np.median(rh):>+8.3f}")
    print()
    if ceiling and cross:
        cmed = float(np.median(list(cross.values())))
        hmed = float(np.median([v[0] for v in ceiling.values()]))
        print(f"  队列内折半同向率中位 {hmed*100:.1f}%　vs　队列间同向率中位 {cmed*100:.1f}%"
              f"　差 {(hmed-cmed)*100:+.1f} 个百分点")
        print()

    print("=" * 78)
    print("三　可检出的最小效应量（由置换零分布的 delta 标准差推出）")
    print("=" * 78)
    sds = {}
    for proj in [p for p in ORDER if p in C]:
        d = C[proj]
        rng = np.random.default_rng(seed_for(proj + "/perm", a.seed))
        ok, _ = deltas_subset(d["R"], d["ia"], d["ic"], a.prev)
        m = int(ok.sum())
        V = d["R"][ok][:, np.concatenate([d["ia"], d["ic"]])]
        Rk = stats.rankdata(V, axis=1)
        n1, n2 = len(d["ia"]), len(d["ic"])
        idx = np.arange(n1 + n2)
        D = np.empty((a.nperm, m))
        for b in range(a.nperm):
            I = rng.permutation(idx)[:n1]
            D[b] = 2.0 * (Rk[:, I].sum(axis=1) - n1 * (n1 + 1) / 2.0) / (n1 * n2) - 1.0
        sd = float(np.median(np.std(D, axis=0, ddof=1)))
        sds[proj] = (sd, m, n1, n2)
        z_nom, z_bon = 1.96, float(stats.norm.isf(0.05 / (2 * m)))
        print(f"  {proj} ({REGION[proj]})　n={n1}/{n2}　受检属 {m}　delta 零分布 SD={sd:.3f}")
        print(f"      单次检验 α=0.05 可检出 |delta| ≥ {z_nom*sd:.3f}；"
              f"Bonferroni α=0.05/{m} 需 |delta| ≥ {z_bon*sd:.3f}")
    clean = [p for p in ["PRJNA687773", "PRJNA529598"] if p in sds]
    if len(clean) == 2:
        se = 1.0 / np.sqrt(sum(1.0 / sds[p][0] ** 2 for p in clean))
        m = max(sds[p][1] for p in clean)
        z_bon = float(stats.norm.isf(0.05 / (2 * m)))
        print()
        print(f"  组合 C（{'+'.join(p[-6:] for p in clean)}，固定效应近似）合并 SE={se:.3f}")
        print(f"      α=0.05 可检出合并 |delta| ≥ {1.96*se:.3f}；"
              f"Bonferroni α=0.05/{m} 需 ≥ {z_bon*se:.3f}")
        print(f"      参照：Dan 2020 在 453621 中重复出的效应量为 |delta| 0.23–0.43")
    print()
    print("判读：")
    print("  若第一节（队列内）明显高于第二节（队列间）→ 方法在该样本量下能测出一致性，")
    print("     队列间测不出是因为队列之间真的不一致。中心论点成立。")
    print("  若两节都接近 50% → 该样本量下任何一致性都测不出，中心论点不能成立，")
    print("     必须先扩充样本量（转方案二）。")
    print("  第三节给出组合 C 的检出限，用于把『未发现』写成『低于检出限』。")


if __name__ == "__main__":
    main()
