#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
00g_motif_similarity_check.py  —  跨队列 motif "近似匹配"检验
================================================================
背景：00e 已证明四个队列的 motif 位置分布几乎完全重合（公共窗口 384–853，各队列
      86–90% 的 motif 落在窗内）。因此"扩增区域不同导致不共享"的解释【不成立】。
      既然位置相同却几乎不共享序列，必须查明真正原因。

本脚本检验三种可能，直接决定"统一窗口重跑"是否值得投入 GPU：

  (i)  偏移不同：同一段序列，但窗口起点差几个 bp → 30-mer 字符串不同。
       证据 = 两队列的 motif 共享 ≥SEED_SHIFT nt 的重叠，但不完全相同。
       → 技术性问题，统一截取可解决，重跑有价值。

  (ii) 测序错误：同一位置同一序列，但有 1–2 个碱基差异。
       证据 = 同偏移下汉明距离 ≤2。
       → 技术性问题，但需去噪而非截取；统一截取【不能】解决。

  (iii) 序列本身不同：不同人群携带不同的菌株/变体。
       证据 = 大量 motif 在其他队列中找不到任何近似对应。
       → 真实生物学差异，任何预处理都不能也不应消除。

方法（均为精确算法，无需比对工具）：
  - 偏移检测：索引每个 motif 的全部 25-mer 子串；跨队列共享 25-mer ⇒ 重叠 ≥25 nt。
  - 错配检测：把 30-mer 切成 3 个定长 10-mer 块；由鸽笼原理，汉明距离 ≤2 的两条序列
    至少有一个同位置块完全相同。索引 (块号, 块序列) 即可精确召回全部候选。

输入：pathB_matrix/X_<cohort>.csv（只读表头，取 motif 清单）
输出（results/pathB_similarity/）：
  A_pairwise_similarity.csv   每队列对：精确共享 / 仅偏移 / 仅错配 / 无对应 的计数
  B_shift_offsets.csv         偏移量分布（判断是 token 边界问题还是窗口选择问题）
  C_unmatched_examples.csv    无任何对应的 motif 抽样（供人工查看）
  fig_similarity.png          各队列对的四类构成堆叠图

用法：python 00g_motif_similarity_check.py
"""
from pathlib import Path
import itertools
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS    = Path("/mnt/hpc/home/liyafei/06_Sena/dealmortifs/results")
MATRIX_DIR = RESULTS / "pathB_matrix"
OUT        = RESULTS / "pathB_similarity"
OUT.mkdir(parents=True, exist_ok=True)

COHORTS = ["data2", "data3", "data4", "data5"]
SEED_SHIFT = 25      # 共享该长度子串 ⇒ 判定为"同序列、不同偏移"
BLOCK = 10           # 30 = 3 × 10，鸽笼原理支持精确召回汉明距离 ≤2
MAX_MM = 2           # 错配上限
N_EXAMPLES = 40      # C 表抽样条数


def _rd_cols(path):
    with open(path) as f:
        head = f.readline()
    sep = "\t" if "\t" in head else ","
    return pd.read_csv(path, sep=sep, index_col=0, nrows=0).columns.tolist()


def load_motifs():
    per = {}
    for c in COHORTS:
        fp = MATRIX_DIR / f"X_{c}.csv"
        if not fp.exists():
            print(f"   [WARN] 缺 {fp}"); continue
        ms = [m for m in _rd_cols(fp) if isinstance(m, str) and set(m) <= set("ACGTN")]
        per[c] = set(ms)
        print(f"   {c}: {len(per[c])} motif")
    L = {len(m) for s in per.values() for m in list(s)[:200]}
    print(f"   motif 长度: {sorted(L)}")
    return per


def build_index(motifs):
    """返回 (25-mer → motifs) 与 ((块号,块序列) → motifs) 两个索引。"""
    shift_ix = defaultdict(set)
    block_ix = defaultdict(set)
    for m in motifs:
        n = len(m)
        for i in range(0, n - SEED_SHIFT + 1):
            shift_ix[m[i:i + SEED_SHIFT]].add(m)
        for b in range(n // BLOCK):
            block_ix[(b, m[b * BLOCK:(b + 1) * BLOCK])].add(m)
    return shift_ix, block_ix


def hamming(a, b):
    return sum(1 for x, y in zip(a, b) if x != y)


def offset_of(a, b):
    """a 相对 b 的偏移：若 a[i:] == b[:len-i] 则偏移 +i，反之为负。找不到返回 None。"""
    n = len(a)
    for off in range(1, n - SEED_SHIFT + 1):
        if a[off:] == b[:n - off]:
            return off
        if b[off:] == a[:n - off]:
            return -off
    return None


def classify(pair_a, pair_b):
    """把 A 中每个 motif 归为四类之一（相对 B）。"""
    shift_ix, block_ix = build_index(pair_b)
    exact, shift_only, mm_only, none = [], [], [], []
    offsets = []
    for m in pair_a:
        if m in pair_b:
            exact.append(m); continue
        # 同偏移、≤MAX_MM 错配
        cands = set()
        for b in range(len(m) // BLOCK):
            cands |= block_ix.get((b, m[b * BLOCK:(b + 1) * BLOCK]), set())
        hit_mm = any(hamming(m, c) <= MAX_MM for c in cands if len(c) == len(m))
        # 不同偏移、重叠 ≥SEED_SHIFT
        scand = set()
        for i in range(0, len(m) - SEED_SHIFT + 1):
            scand |= shift_ix.get(m[i:i + SEED_SHIFT], set())
        hit_shift = False
        for c in scand:
            o = offset_of(m, c)
            if o is not None:
                hit_shift = True; offsets.append(o); break
        if hit_shift:
            shift_only.append(m)
        elif hit_mm:
            mm_only.append(m)
        else:
            none.append(m)
    return exact, shift_only, mm_only, none, offsets


def main():
    print("================ 0. 读取 motif ================")
    per = load_motifs()

    rows, off_rows, ex_rows = [], [], []
    print("\n================ A. 队列对的四类构成 ================")
    for a, b in itertools.permutations(COHORTS, 2):
        if a not in per or b not in per:
            continue
        ex, sh, mm, no, offs = classify(per[a], per[b])
        n = len(per[a])
        rows.append(dict(ref_cohort=a, vs_cohort=b, n_motif=n,
                         exact=len(ex), shift_only=len(sh), mismatch_only=len(mm), unmatched=len(no),
                         pct_exact=round(100 * len(ex) / n, 1),
                         pct_shift=round(100 * len(sh) / n, 1),
                         pct_mismatch=round(100 * len(mm) / n, 1),
                         pct_unmatched=round(100 * len(no) / n, 1)))
        for o in offs:
            off_rows.append(dict(ref_cohort=a, vs_cohort=b, offset=o))
        for m in list(no)[:N_EXAMPLES // 2]:
            ex_rows.append(dict(ref_cohort=a, vs_cohort=b, motif_seq=m))

    A = pd.DataFrame(rows)
    A.to_csv(OUT / "A_pairwise_similarity.csv", index=False)
    print(A[["ref_cohort", "vs_cohort", "n_motif", "pct_exact", "pct_shift",
             "pct_mismatch", "pct_unmatched"]].to_string(index=False))

    B = pd.DataFrame(off_rows)
    if len(B):
        B.to_csv(OUT / "B_shift_offsets.csv", index=False)
        print("\n================ B. 偏移量分布 ================")
        ab = B["offset"].abs()
        print(f"   有偏移对应的 motif: {len(B)}")
        print(f"   |偏移| 中位数 = {int(ab.median())} nt；分布: "
              + "; ".join(f"{k}nt={v}" for k, v in ab.value_counts().sort_index().head(12).items()))
        print("   解读：|偏移| 集中在 1–5 nt → BPE token 边界差异所致，统一截取可对齐；")
        print("         偏移量分散或偏大 → 注意力选中的窗口本身不同，截取难以解决。")

    pd.DataFrame(ex_rows).to_csv(OUT / "C_unmatched_examples.csv", index=False)

    # ---------- 图 ----------
    if len(A):
        lab = A["ref_cohort"] + "→" + A["vs_cohort"]
        fig, ax = plt.subplots(figsize=(11, 4.4))
        bottom = np.zeros(len(A))
        for col, color, name in [("pct_exact", "#2E7D32", "exact match"),
                                 ("pct_shift", "#4C72B0", f"same seq, shifted (≥{SEED_SHIFT}nt overlap)"),
                                 ("pct_mismatch", "#DD8452", f"same offset, ≤{MAX_MM} mismatches"),
                                 ("pct_unmatched", "#BBBBBB", "no counterpart")]:
            ax.bar(lab, A[col], bottom=bottom, color=color, label=name)
            bottom += A[col].values
        ax.set_ylabel("% of reference cohort's motifs")
        ax.set_title("Do unshared motifs have near-identical counterparts in other cohorts?", fontsize=11)
        ax.legend(fontsize=8, frameon=False, ncol=2)
        ax.tick_params(axis="x", rotation=45, labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(OUT / "fig_similarity.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    print("\n================ 结论判读 ================")
    if len(A):
        print(f"   平均: 精确 {A.pct_exact.mean():.1f}% | 仅偏移 {A.pct_shift.mean():.1f}% | "
              f"仅错配 {A.pct_mismatch.mean():.1f}% | 无对应 {A.pct_unmatched.mean():.1f}%")
        print("\n   · 仅偏移占比高  → 技术性问题，统一截取/对齐可大幅提高共享度，重跑值得投入。")
        print("   · 仅错配占比高  → 需要去噪（DADA2 等），统一截取无效。")
        print("   · 无对应占比高  → 序列差异是真实的，任何预处理都无法消除；")
        print("                     则 motif 级跨队列比较在原理上不可行，应改走属级 + 可复现性审计路线。")
    print(f"\n[DONE] 输出目录: {OUT}")


if __name__ == "__main__":
    main()
