#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v2_05n_age_stratified.py — 年龄分层的 Wilcoxon 检验（van Elteren），取代 v2_05m

为什么取代 v2_05m
-----------------
v2_05m 把丰度的秩对年龄回归后取残差再检验。这对【零值很多的属】有缺陷：
所有零值样本原本并列同一个秩，减去随年龄变化的拟合值后，并列被打破，
零值样本之间的次序完全由年龄决定。只要年龄与分组相关（两个队列 p≈0.03），
稀疏属就会凭空出现组间差异。v2_05m 在 687773 中"校正后新增"的 6 个属
（Scardovia、Ligilactobacillus、Harryflintia 等）即属此类，不可采信。

本脚本的做法
------------
按年龄把样本分成若干层（默认按合并样本的四分位数分 4 层），在每层内部做
Wilcoxon 秩和检验，再按 van Elteren 权重 1/(n_s+1) 合并。层内比较保留并列，
不引入上述假象。分层 delta 为各层 delta 按 n1·n2 加权的平均。

用法：python3 v2_05n_age_stratified.py [--strata 4]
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
    "PRJNA644763": ["Bacteroides", "Blautia", "Parabacteroides", "CAG-352", "UCG-009"],
    "PRJNA687773": ["Escherichia-Shigella", "Phyllobacterium", "Parabacteroides", "Eggerthella",
                    "Alcaligenes", "Blautia", "Enterobacter", "Gordonibacter", "Harryflintia",
                    "Lactobacillus", "Ligilactobacillus", "Ralstonia", "Scardovia"],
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


def bh(p):
    p = np.asarray(p, float); n = len(p)
    o = np.argsort(p); v = np.minimum.accumulate((p[o] * n / (np.arange(n) + 1))[::-1])[::-1]
    q = np.empty(n); q[o] = np.minimum(v, 1.0); return q


def plain(v, is_asd):
    x, y = v[is_asd], v[~is_asd]
    n1, n2 = len(x), len(y)
    r = stats.rankdata(np.concatenate([x, y]))
    d = 2.0 * (r[:n1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n2) - 1.0
    return d, float(stats.mannwhitneyu(x, y, alternative="two-sided").pvalue)


def van_elteren(v, is_asd, stratum):
    """分层 Wilcoxon：返回 (分层 delta, 双侧 p)。并列按平均秩，方差含并列校正。"""
    num = den = 0.0; dn = dd = 0.0
    for s in np.unique(stratum):
        m = stratum == s
        x, y = v[m & is_asd], v[m & ~is_asd]
        n1, n2 = len(x), len(y)
        if n1 < 1 or n2 < 1: continue
        N = n1 + n2
        r = stats.rankdata(np.concatenate([x, y]))
        W = r[:n1].sum()
        EW = n1 * (N + 1) / 2.0
        _, cnt = np.unique(np.concatenate([x, y]), return_counts=True)
        tie = float(np.sum(cnt ** 3 - cnt))
        VW = n1 * n2 / 12.0 * ((N + 1) - tie / (N * (N - 1))) if N > 1 else 0.0
        w = 1.0 / (N + 1)
        num += w * (W - EW); den += w * w * VW
        ds = 2.0 * (W - n1 * (n1 + 1) / 2.0) / (n1 * n2) - 1.0
        dn += n1 * n2 * ds; dd += n1 * n2
    if den <= 0 or dd <= 0: return float("nan"), float("nan")
    z = num / np.sqrt(den)
    return dn / dd, float(2 * stats.norm.sf(abs(z)))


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
    ap.add_argument("--strata", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261126)
    a = ap.parse_args()

    md = {}
    with open(os.path.join(a.work, "genus", "metadata.tsv")) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            md[r["sample_id"]] = r["group"]

    for proj, (apath, acol) in AGE_SRC.items():
        print("=" * 78); print(proj); print("=" * 78)
        age_of = load_age(apath, acol)
        rng = np.random.default_rng(seed_for(proj, a.seed))
        samples, names, M = read_counts(os.path.join(a.work, "genus", f"{proj}_genus_count.tsv"))
        depth = int(np.quantile(M.sum(axis=0), a.rarefy_q))
        Mr = rarefy(M, depth, rng)
        keep = ~np.isnan(Mr[0, :]) & np.array([s in age_of for s in samples])
        ss = [s for s, k in zip(samples, keep) if k]; Mr = Mr[:, keep]
        is_asd = np.array([md.get(s, "") == "ASD" for s in ss])
        age = np.array([age_of[s] for s in ss])
        cuts = np.quantile(age, np.linspace(0, 1, a.strata + 1)[1:-1])
        stratum = np.searchsorted(cuts, age, side="right")
        print(f"  样本 {len(ss)}（ASD {int(is_asd.sum())} / CTRL {int((~is_asd).sum())}）　年龄分 {a.strata} 层：")
        for s in np.unique(stratum):
            m = stratum == s
            print(f"      层 {s+1}: 年龄 {age[m].min():.2f}–{age[m].max():.2f}　"
                  f"ASD {int((m & is_asd).sum())} / CTRL {int((m & ~is_asd).sum())}")
        R = Mr / Mr.sum(axis=0, keepdims=True)
        g, d0, p0, d1, p1, pv = [], [], [], [], [], []
        for i, nm in enumerate(names):
            if nm == "未定属": continue
            v = R[i, :]
            prev = float(np.mean(v > 0))
            if prev < a.prev or np.all(v == v[0]): continue
            a0, b0 = plain(v, is_asd); a1, b1 = van_elteren(v, is_asd, stratum)
            g.append(nm); d0.append(a0); p0.append(b0); d1.append(a1); p1.append(b1); pv.append(prev)
        d0, d1 = np.array(d0), np.array(d1)
        q0, q1 = bh(p0), bh(p1)
        s0 = {g[k] for k in range(len(g)) if q0[k] < 0.05}
        s1 = {g[k] for k in range(len(g)) if q1[k] < 0.05}
        print(f"  受检属 {len(g)}　delta 分层前后 Spearman ρ={stats.spearmanr(d0, d1).statistic:.3f}"
              f"　方向一致 {np.mean(np.sign(d0)==np.sign(d1))*100:.1f}%"
              f"　|Δdelta| 中位 {np.median(np.abs(d1-d0)):.3f}　最大 {np.max(np.abs(d1-d0)):.3f}")
        print(f"  FDR<0.05：不分层 {len(s0)} 个，年龄分层 {len(s1)} 个，共有 {len(s0 & s1)} 个")
        if s0 - s1: print(f"      分层后失去显著：{sorted(s0 - s1)}")
        if s1 - s0: print(f"      分层后新增显著：{sorted(s1 - s0)}")
        print(f"  {'属':<24}{'流行度':>7}{'delta':>9}{'FDR':>10}{'分层delta':>10}{'分层FDR':>10}")
        for nm in TRACK[proj] + sorted((s0 | s1) - set(TRACK[proj])):
            if nm in g:
                k = g.index(nm)
                print(f"  {nm:<24}{pv[k]*100:>6.0f}%{d0[k]:>+9.3f}{q0[k]:>10.3g}{d1[k]:>+10.3f}{q1[k]:>10.3g}")
            else:
                print(f"  {nm:<24}未进入检验集")
        print()


if __name__ == "__main__":
    main()
