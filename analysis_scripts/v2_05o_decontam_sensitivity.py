#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v2_05o_decontam_sensitivity.py — 剔除试剂背景属后，主结果是否改变

背景
----
PRJNA687773 中痕量的环境／试剂来源属与分组强相关（Alcaligenes：对照 40/44，
ASD 5/39），提示两组样本处理不同。本脚本检验：把这类属从分析中剔除后，
折半一致率、跨队列一致性、合并分析这三项主结果是否改变。

剔除清单（先定清单，再看结果）
------------------------------
清单 A　Salter 等 2014（BMC Biol 12:87）表 1 的全部 92 个属名，原样使用。
        该表是阴性对照中检出的属，其中含 Escherichia、Enterobacter、
        Streptococcus 等在粪便中本来就高丰度的属。
清单 B　清单 A 中，在四个队列里平均相对丰度【都】低于 0.1% 的属。
        该筛选只看丰度、不看分组标签。理由：粪便是高生物量样本，
        高丰度的肠道常驻属不可能来自试剂污染。**B 为主要的敏感性分析。**
清单 C　清单 B 加上 Alcaligenes。Alcaligenes 不在 Salter 表 1 中，是看过本数据
        后才加入的，属事后选择，单独报告，不作为预先指定的分析。

属名匹配：SILVA 属名按 '-' 与 '_' 拆分后任一段与清单属名相同即算命中
（如 Escherichia-Shigella、Methylobacterium-Methylorubrum、
Burkholderia-Caballeronia-Paraburkholderia）。另加一个同义名：
Cutibacterium（由 Propionibacterium 的皮肤种重新分类而来）。

"剔除"的含义：这些属不进入检验集；其余属的相对丰度不重新归一化。

与此前脚本的关系
----------------
折半与抽平的随机数流与 v2_05j 不同，"不剔除"一行的数字会与 V2.8 有小幅出入。
本脚本内各行使用同一批折半，行与行之间可直接比较。

用法：python3 v2_05o_decontam_sensitivity.py [--nsplit 200] [--boot 1000]
"""
import argparse, csv, hashlib, itertools, math, os, re
import numpy as np
from scipy import stats

print = __import__("functools").partial(print, flush=True)
WORK = "/mnt/hpc/home/liyafei/06_Sena/asd_verify/02_baseline"
ORDER = ["PRJNA644763", "PRJNA687773", "PRJNA529598", "PRJNA453621"]

SALTER = """Afipia Aquabacterium Asticcacaulis Aurantimonas Beijerinckia Bosea Bradyrhizobium
Brevundimonas Caulobacter Craurococcus Devosia Hoeflea Mesorhizobium Methylobacterium
Novosphingobium Ochrobactrum Paracoccus Pedomicrobium Phyllobacterium Rhizobium Roseomonas
Sphingobium Sphingomonas Sphingopyxis
Acidovorax Azoarcus Azospira Burkholderia Comamonas Cupriavidus Curvibacter Delftia Duganella
Herbaspirillum Janthinobacterium Kingella Leptothrix Limnobacter Massilia Methylophilus
Methyloversatilis Oxalobacter Pelomonas Polaromonas Ralstonia Schlegelella Sulfuritalea
Undibacterium Variovorax
Acinetobacter Enhydrobacter Enterobacter Escherichia Nevskia Pseudomonas Pseudoxanthomonas
Psychrobacter Stenotrophomonas Xanthomonas
Aeromicrobium Arthrobacter Beutenbergia Brevibacterium Corynebacterium Curtobacterium Dietzia
Geodermatophilus Janibacter Kocuria Microbacterium Micrococcus Microlunatus Patulibacter
Propionibacterium Rhodococcus Tsukamurella
Abiotrophia Bacillus Brevibacillus Brochothrix Facklamia Paenibacillus Streptococcus
Chryseobacterium Dyadobacter Flavobacterium Hydrotalea Niastella Olivibacter Pedobacter
Wautersiella
Deinococcus""".split()
SYNONYM = {"Cutibacterium"}
LOWAB = 0.001


def in_salter(name):
    toks = set(re.split(r"[-_]", name))
    return bool(toks & set(SALTER)) or bool(toks & SYNONYM)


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


def deltas_on(R, ia, ic, prev):
    """返回长度为属数的 delta 向量，未达流行度或恒定者为 nan"""
    V = R[:, np.concatenate([ia, ic])]
    ok = (np.mean(V > 0, axis=1) >= prev) & (V.max(axis=1) > V.min(axis=1))
    n1, n2 = len(ia), len(ic)
    d = np.full(R.shape[0], np.nan)
    if ok.any():
        r = stats.rankdata(V[ok], axis=1)
        d[ok] = 2.0 * (r[:, :n1].sum(axis=1) - n1 * (n1 + 1) / 2.0) / (n1 * n2) - 1.0
    return d


def boot_se(x, y, nb, rng):
    n1, n2 = len(x), len(y)
    xb = x[rng.integers(0, n1, (nb, n1))]; yb = y[rng.integers(0, n2, (nb, n2))]
    r = stats.rankdata(np.concatenate([xb, yb], axis=1), axis=1)
    d = 2.0 * (r[:, :n1].sum(axis=1) - n1 * (n1 + 1) / 2.0) / (n1 * n2) - 1.0
    s = float(np.std(d, ddof=1))
    return s if s > 1e-9 else float("nan")


def bh(p):
    p = np.asarray(p, float); n = len(p)
    if n == 0: return p
    o = np.argsort(p); v = np.minimum.accumulate((p[o] * n / (np.arange(n) + 1))[::-1])[::-1]
    q = np.empty(n); q[o] = np.minimum(v, 1.0); return q


def dl(e, s):
    e = np.asarray(e, float); s = np.asarray(s, float)
    ok = np.isfinite(e) & np.isfinite(s) & (s > 0)
    e, s = e[ok], s[ok]; k = len(e)
    if k == 0: return float("nan"), float("nan"), 0.0, 0
    if k == 1: return e[0], float(2 * stats.norm.sf(abs(e[0] / s[0]))), 0.0, 1
    w = 1 / s**2; fx = np.sum(w * e) / np.sum(w)
    Q = float(np.sum(w * (e - fx)**2)); c = np.sum(w) - np.sum(w**2) / np.sum(w)
    t2 = max(0.0, (Q - (k - 1)) / c) if c > 0 else 0.0
    I2 = max(0.0, 100 * (Q - (k - 1)) / Q) if Q > 0 else 0.0
    wr = 1 / (s**2 + t2); pooled = float(np.sum(wr * e) / np.sum(wr))
    se = float(math.sqrt(1 / np.sum(wr)))
    return pooled, float(2 * stats.norm.sf(abs(pooled / se))), I2, k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=WORK)
    ap.add_argument("--prev", type=float, default=0.10)
    ap.add_argument("--rarefy-q", type=float, default=0.10)
    ap.add_argument("--nsplit", type=int, default=200)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261126)
    a = ap.parse_args()
    S = a.nsplit

    md = {}
    with open(os.path.join(a.work, "genus", "metadata.tsv")) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            md[r["sample_id"]] = r["group"]

    C, meanab = {}, {}
    for proj in ORDER:
        p = os.path.join(a.work, "genus", f"{proj}_genus_count.tsv")
        if not os.path.exists(p): continue
        rng = np.random.default_rng(seed_for(proj, a.seed))
        samples, names, M = read_counts(p)
        Rraw = M / M.sum(axis=0, keepdims=True)
        for i, n in enumerate(names):
            meanab.setdefault(n, {})[proj] = float(Rraw[i].mean())
        depth = int(np.quantile(M.sum(axis=0), a.rarefy_q))
        Mr = rarefy(M, depth, rng)
        keep = ~np.isnan(Mr[0, :]); Mr = Mr[:, keep]
        ss = [s for s, k in zip(samples, keep) if k]
        grp = np.array([md.get(s, "") for s in ss])
        ia, ic = np.where(grp == "ASD")[0], np.where(grp == "CTRL")[0]
        R = Mr / Mr.sum(axis=0, keepdims=True)
        und = np.array([n == "未定属" for n in names])
        d = deltas_on(R, ia, ic, a.prev); d[und] = np.nan
        pv = np.full(len(names), np.nan); se = np.full(len(names), np.nan)
        rb = np.random.default_rng(seed_for(proj + "/boot", a.seed))
        for i in np.flatnonzero(np.isfinite(d)):
            pv[i] = stats.mannwhitneyu(R[i, ia], R[i, ic], alternative="two-sided").pvalue
            se[i] = boot_se(R[i, ia], R[i, ic], a.boot, rb)
        rs = np.random.default_rng(seed_for(proj + "/split", a.seed))
        H1 = np.full((S, len(names)), np.nan); H2 = np.full((S, len(names)), np.nan)
        ha, hc = len(ia) // 2, len(ic) // 2
        for s in range(S):
            pa, pc = rs.permutation(ia), rs.permutation(ic)
            H1[s] = deltas_on(R, pa[:ha], pc[:hc], a.prev)
            H2[s] = deltas_on(R, pa[ha:2*ha], pc[hc:2*hc], a.prev)
        H1[:, und] = np.nan; H2[:, und] = np.nan
        C[proj] = dict(names=names, d=d, p=pv, se=se, H1=H1, H2=H2, n=(len(ia), len(ic)))
        print(f"  {proj}: ASD {len(ia)} / CTRL {len(ic)}　受检属 {int(np.isfinite(d).sum())}")
    print()

    allg = sorted({n for c in C.values() for n in c["names"]})
    A = {n for n in allg if in_salter(n)}
    B = {n for n in A if all(v < LOWAB for v in meanab.get(n, {}).values())}
    Cset = B | {n for n in allg if n == "Alcaligenes"}
    LISTS = [("不剔除", set()), ("清单A Salter全表", A), ("清单B 低丰度Salter", B),
             ("清单C  B+Alcaligenes(事后)", Cset)]

    print("=" * 78)
    print("一　清单命中情况")
    print("=" * 78)
    print(f"  数据中共 {len(allg)} 个属名；清单 A 命中 {len(A)}，清单 B {len(B)}，清单 C {len(Cset)}")
    hi = sorted(A - B, key=lambda n: -max(meanab[n].values()))
    print(f"  在清单 A 但因丰度 ≥0.1% 未进清单 B 的属（{len(hi)} 个）：")
    for n in hi:
        print(f"      {n:<40} 各队列平均丰度最大值 {max(meanab[n].values())*100:.2f}%")
    for proj in C:
        t = [n for n, x in zip(C[proj]["names"], C[proj]["d"]) if np.isfinite(x)]
        print(f"  {proj} 受检属中：清单 A {sum(n in A for n in t)}　清单 B {sum(n in B for n in t)}"
              f"　清单 C {sum(n in Cset for n in t)}")
    print()

    def keepmask(proj, excl):
        return np.array([n not in excl for n in C[proj]["names"]])

    print("=" * 78)
    print("二　各队列 FDR<0.05 属数与折半同向率（中位）")
    print("=" * 78)
    hdr = f"  {'清单':<28}" + "".join(f"{p[-6:]:>16}" for p in C)
    print(hdr); print("  " + " " * 28 + "".join(f"{'显著/受检  折半':>16}" for _ in C))
    for lab, excl in LISTS:
        row = f"  {lab:<28}"
        for proj in C:
            c = C[proj]; m = keepmask(proj, excl) & np.isfinite(c["d"])
            q = bh(c["p"][m])
            ag = []
            km = keepmask(proj, excl)
            for s in range(S):
                b = km & np.isfinite(c["H1"][s]) & np.isfinite(c["H2"][s])
                if b.sum() >= 10:
                    ag.append(np.mean(np.sign(c["H1"][s][b]) == np.sign(c["H2"][s][b])))
            row += f"{int(np.sum(q < 0.05)):>5}/{int(m.sum()):<4}{np.median(ag)*100:>6.1f}%"
        print(row)
    print()

    print("=" * 78)
    print("三　队列间同向率（各取一半样本；中位）")
    print("=" * 78)
    pairs = list(itertools.combinations(list(C), 2))
    print(f"  {'清单':<28}" + "".join(f"{p1[-6:]+'~'+p2[-6:]:>15}" for p1, p2 in pairs))
    for lab, excl in LISTS:
        row = f"  {lab:<28}"
        for p1, p2 in pairs:
            i1 = {n: k for k, n in enumerate(C[p1]["names"])}
            i2 = {n: k for k, n in enumerate(C[p2]["names"])}
            sh = [n for n in i1 if n in i2 and n not in excl]
            a1 = np.array([i1[n] for n in sh]); a2 = np.array([i2[n] for n in sh])
            ag = []
            for s in range(S):
                x, y = C[p1]["H1"][s][a1], C[p2]["H1"][s][a2]
                b = np.isfinite(x) & np.isfinite(y)
                if b.sum() >= 10: ag.append(np.mean(np.sign(x[b]) == np.sign(y[b])))
            row += f"{np.median(ag)*100:>14.1f}%"
        print(row)
    print()

    print("=" * 78)
    print("四　合并分析（DL 随机效应）")
    print("=" * 78)
    SETS = [("全部四队列", list(C), 3), ("去掉 453621", [p for p in C if p != "PRJNA453621"], 2)]
    for lab, excl in LISTS:
        print(f"  {lab}")
        for sl, projs, need in SETS:
            gs = sorted({n for p in projs for n, x in zip(C[p]["names"], C[p]["d"])
                         if np.isfinite(x) and n not in excl})
            res, pm = [], []
            for n in gs:
                e, s = [], []
                for p in projs:
                    if n in C[p]["names"]:
                        k = C[p]["names"].index(n)
                        if np.isfinite(C[p]["d"][k]): e.append(C[p]["d"][k]); s.append(C[p]["se"][k])
                pooled, pv, I2, k = dl(e, s)
                sg = [1 if x > 0 else -1 for x in e]
                res.append((n, pooled, I2, k, max(sg.count(1), sg.count(-1))))
                pm.append(pv if np.isfinite(pv) else 1.0)
            q = bh(pm)
            hit = sorted([(q[i], res[i]) for i in range(len(res)) if q[i] < 0.05 and res[i][4] >= need])
            names_hit = "、".join(f"{r[0]}({r[1]:+.2f})" for _, r in hit[:8]) or "无"
            line = f"      {sl:<12}通过 {len(hit)} 个：{names_hit}"
            pb = [(q[i], res[i]) for i in range(len(res)) if res[i][0] == "Parabacteroides"]
            if pb:
                line += f"　｜Parabacteroides delta={pb[0][1][1]:+.3f} FDR={pb[0][0]:.3g} 同向 {pb[0][1][4]}/{pb[0][1][3]}"
            print(line)
    print()
    print("判读：以清单 B 为主。若折半同向率、队列间同向率、合并分析结果与『不剔除』相近，")
    print("      主结果不依赖试剂背景属。清单 A 会连带剔除 Escherichia-Shigella 等高丰度肠道属，")
    print("      其结果只作参考；清单 C 含事后加入的 Alcaligenes，须单独说明。")


if __name__ == "__main__":
    main()
