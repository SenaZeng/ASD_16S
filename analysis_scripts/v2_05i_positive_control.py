#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v2_05i_positive_control.py — 阳性对照：每个队列能否重复它自己那篇原文？

为什么这是现在最该做的
----------------------
v2_05g/h 得到的结论是：四个队列在属水平上互不一致（同向率 ≤56.5%，
Spearman ρ≈0，6 对中 5 对置换 p>0.15）。这有两种完全不同的解释：

  解释一　我们的流程坏了 / 标签错了 —— 那么队列内部也应当重复不出原文结果。
  解释二　队列之间真的不一致 —— 那么每个队列【内部】应当各自重复出它自己那篇原文。

两者只能靠阳性对照区分，而这个对照至今只用 motif 方法做过（00q），
从未用标准流程做过。00q 自己写着"真正可比的是 DADA2 → 属级相对丰度"。

同时这也是【标签极性对照】：若某队列的 ASD/CTRL 标签反了，它必然
重复不出自己原文的方向。这能直接检验 644763~529598 反向
（置换 p=0.03，ρ=−0.357，p=0.017）是否源于标签错误。

另一处顺带修正
--------------
v2_05g 与 v2_05h 的显著属数略有差异（453621：68 vs 67；687773：179 vs 176），
原因是抽平用的 RNG 流在两个脚本中前进步数不同。本脚本改为【每队列独立
按名称派生种子】，抽平结果与脚本顺序无关，可重复。

锚点来源：claude/四个队列来源核查.md（已按原文 PDF 核对）
用法：python3 v2_05i_positive_control.py
"""
import argparse, csv, hashlib, os
import numpy as np
from scipy import stats

print = __import__("functools").partial(print, flush=True)
WORK = "/mnt/hpc/home/liyafei/06_Sena/asd_verify/02_baseline"

# dir: +1 = 原文报告 ASD 升高；-1 = 原文报告 ASD 降低
# alt: SILVA 138.1 与新分类系统下的同义名，任一命中即可
ANCHORS = {
    "PRJNA644763": dict(paper="Chen Y, mSphere 2020;5(6):e01044-20",
        alpha=[("观测属数", +1, "原文：ASD 物种丰富度升高")],
        genera=[("Bacteroides", -1, ["Phocaeicola"], "CAG16 含 Bacteroides ASV，降低"),
                ("Blautia", None, [], "Lachnospiraceae，原文为 CAG 层面"),
                ("Lachnospira", None, [], "Lachnospiraceae，原文为 CAG 层面")]),
    "PRJNA687773": dict(paper="Huang M, Front Psychiatry 2021;12:682454",
        alpha=[],
        genera=[("Escherichia-Shigella", +1, ["Escherichia", "Shigella"], "原文明确报告升高"),
                ("Phyllobacterium", +1, [], "原文报告升高"),
                ("Klebsiella", None, [], "Enterobacteriaceae 成员，原文为科层面"),
                ("Akkermansia", None, [], "原文仅与母亲组比较，不可直接比")]),
    "PRJNA529598": dict(paper="Kang D-W, Microbiome 2017;5:10",
        alpha=[("Shannon", -1, "原文：Faith PD 降低（多样性指标不同，仅看方向）"),
               ("观测属数", -1, "同上")],
        genera=[("Bifidobacterium", -1, [], "原文基线报告降低（单尾检验）"),
                ("Prevotella", None, ["Prevotella_9", "Segatella"], "原文报告无差异")]),
    "PRJNA453621": dict(paper="Dan Z, Gut Microbes 2020;11(5):1246-1267",
        alpha=[],
        genera=[("Bifidobacterium", +1, [], "全队列 BH 校正后升高"),
                ("Escherichia-Shigella", +1, ["Escherichia", "Shigella"], "升高"),
                ("Dialister", +1, [], "升高"),
                ("Parasutterella", +1, [], "LEfSe 列出，升高"),
                ("Prevotella_9", -1, ["Prevotella", "Segatella"], "降低"),
                ("Megamonas", -1, [], "降低"),
                ("Ruminococcus_2", -1, ["Ruminococcus", "Mediterraneibacter"], "降低（命名对应不确定）")]),
}
ORDER = ["PRJNA644763", "PRJNA687773", "PRJNA529598", "PRJNA453621"]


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


def delta_rank(x, y):
    n1, n2 = len(x), len(y)
    r = stats.rankdata(np.concatenate([x, y]))
    return 2.0 * (r[:n1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n2) - 1.0


def bh(p):
    p = np.asarray(p, float); n = len(p)
    o = np.argsort(p); v = np.minimum.accumulate((p[o] * n / (np.arange(n) + 1))[::-1])[::-1]
    q = np.empty(n); q[o] = np.minimum(v, 1.0); return q


def shannon(col):
    p = col[col > 0]; p = p / p.sum()
    return float(-np.sum(p * np.log(p)))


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

    tally = {"重复": 0, "同向不显著": 0, "反向": 0, "未检出": 0, "仅参考": 0}
    for proj in ORDER:
        p = os.path.join(a.work, "genus", f"{proj}_genus_count.tsv")
        if not os.path.exists(p): continue
        A = ANCHORS[proj]
        rng = np.random.default_rng(seed_for(proj, a.seed))
        samples, names, M = read_counts(p)
        depth = int(np.quantile(M.sum(axis=0), a.rarefy_q))
        Mr = rarefy(M, depth, rng)
        keep = ~np.isnan(Mr[0, :]); Mr = Mr[:, keep]
        ss = [s for s, k in zip(samples, keep) if k]
        grp = np.array([md.get(s, "") for s in ss])
        ia = np.where(grp == "ASD")[0]; ic = np.where(grp == "CTRL")[0]
        R = Mr / Mr.sum(axis=0, keepdims=True)

        print("=" * 78)
        print(f"{proj}　{A['paper']}")
        print(f"抽平至 {depth:,} 条，样本 {len(ss)}（ASD {len(ia)} / CTRL {len(ic)}）")
        print("=" * 78)

        # alpha 多样性（抽平后，才可比）
        for metric, want, note in A["alpha"]:
            v = (np.array([float(np.sum(Mr[:, j] > 0)) for j in range(Mr.shape[1])])
                 if metric == "观测属数"
                 else np.array([shannon(Mr[:, j]) for j in range(Mr.shape[1])]))
            d = delta_rank(v[ia], v[ic])
            pv = float(stats.mannwhitneyu(v[ia], v[ic], alternative="two-sided").pvalue)
            ok = (np.sign(d) == want)
            verdict = ("✓ 重复" if (ok and pv < 0.05) else
                       ("～ 同向不显著" if ok else "✗ 反向"))
            tally["重复" if (ok and pv < 0.05) else ("同向不显著" if ok else "反向")] += 1
            print(f"  [多样性] {metric:<8} ASD中位 {np.median(v[ia]):>7.2f} "
                  f"CTRL {np.median(v[ic]):>7.2f}  delta={d:+.3f} p={pv:.3g}   {verdict}")
            print(f"            {note}")

        # 属水平：先对全部受检属算 FDR，锚点再从中取值
        idx = {g: i for i, g in enumerate(names)}
        tested, dd, pp = [], [], []
        for i, g in enumerate(names):
            if g == "未定属": continue
            v = R[i, :]
            if float(np.mean(v > 0)) < a.prev or np.all(v == v[0]): continue
            tested.append(g); dd.append(delta_rank(v[ia], v[ic]))
            pp.append(float(stats.mannwhitneyu(v[ia], v[ic], alternative="two-sided").pvalue))
        qq = bh(pp)
        T = {g: (dd[k], pp[k], qq[k]) for k, g in enumerate(tested)}

        for gname, want, alts, note in A["genera"]:
            hit = None
            for cand in [gname] + alts:
                if cand in T: hit = cand; break
            if hit is None:
                present = [c for c in [gname] + alts if c in idx]
                why = (f"存在但未过 {a.prev:.0%} 流行度阈值（{present[0]}）"
                       if present else "表中无此属")
                tally["未检出"] += 1
                print(f"  {gname:<22} 未检出 —— {why}")
                print(f"            {note}")
                continue
            d, pv, q = T[hit]
            shown = hit if hit == gname else f"{hit}（{gname} 的同义名）"
            if want is None:
                tally["仅参考"] += 1
                verdict = "— 仅参考（原文非属水平或不可直接比）"
            else:
                ok = (np.sign(d) == want)
                verdict = ("✓ 重复" if (ok and q < 0.05) else
                           ("～ 同向不显著" if ok else "✗ 反向"))
                tally["重复" if (ok and q < 0.05) else ("同向不显著" if ok else "反向")] += 1
            arrow = "ASD↑" if d > 0 else "ASD↓"
            exp = {1: "原文ASD↑", -1: "原文ASD↓", None: "原文未定向"}[want]
            print(f"  {shown:<22} delta={d:+.3f}({arrow}) p={pv:.3g} FDR={q:.3g}  "
                  f"{exp}　{verdict}")
            print(f"            {note}")
        print(f"  （该队列受检属 {len(tested)}，FDR<0.05 共 {int(np.sum(qq<0.05))} 个）")
        print()

    print("=" * 78)
    print("合计")
    print("=" * 78)
    for k in ["重复", "同向不显著", "反向", "未检出", "仅参考"]:
        print(f"  {k:<10}{tally[k]:>4}")
    print()
    print("判读：")
    print("  若各队列大体重复出自己那篇原文 → 流程与标签无误，")
    print("     则跨队列不一致是【队列之间真的不一致】，不是我们的技术问题。")
    print("     这与原文之间本身矛盾相符（Bifidobacterium：Kang 降低 / Dan 升高）。")
    print("  若某队列【系统性反向】→ 该队列标签极性可疑，须回查 v2_05a 的标签装配。")
    print("  若普遍重复不出 → 流程有问题，前面所有结论都要推翻重做。")


if __name__ == "__main__":
    main()
