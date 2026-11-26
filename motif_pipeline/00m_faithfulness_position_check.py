#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
00m_faithfulness_position_check.py  —  忠实性结果是否被"窗口在读段中的位置"混杂
================================================================
背景（00l，2026-10-13）：注意力选出的 30-mer 强烈偏向读段 5′ 端
  （data2 90.8% / data3 80.2% / data5 71.5% 落在读段前 20%；约一半窗口起点 < 20 nt）。
06a 的忠实性对照是"最高注意力窗口 vs 同一读段上【任意位置】的随机窗口"。
若高窗大多在 5′ 端、随机窗大多在中部，而 CLS 表征本身就对 5′ 端扰动更敏感，
那么"高窗扰动后 CLS 偏移更大"可能只是位置效应，不能证明注意力忠实。

本脚本只读已有的 faithfulness_raw.csv（06a 已存 S_high / S_rand），无需 GPU：
  A  高窗、随机窗的起点分布
  B  随机窗按起点分层后的 CLS 偏移（1 − cos）——若 5′ 端随机窗的偏移接近高窗，即为位置效应
  C  位置匹配比较：只比较起点落在同一层的高窗与随机窗
  D  线性模型：偏移 ~ 是否高窗 + 起点层（+ 队列），看"是否高窗"的系数在控制位置后还剩多少

输入：results/pathB_stats/faithfulness_raw.csv
输出：results/pathB_faithpos/{A_start_distribution, B_shift_by_start_rand, C_position_matched,
                              D_linear_model}.csv 与 faithpos.log
用法：python 00m_faithfulness_position_check.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

RESULTS = Path("/mnt/hpc/home/liyafei/06_Sena/dealmortifs/results")
RAW     = RESULTS / "pathB_stats" / "faithfulness_raw.csv"
OUT     = RESULTS / "pathB_faithpos"
OUT.mkdir(parents=True, exist_ok=True)

BINS   = [0, 20, 60, 120, 10_000]
LABELS = ["0-19", "20-59", "60-119", ">=120"]
METRICS = {"occ": "occlusion", "shuf": "shuffle"}

_LOG = open(OUT / "faithpos.log", "w")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); _LOG.write(s + "\n"); _LOG.flush()

try:
    from scipy.stats import mannwhitneyu
except Exception:
    mannwhitneyu = None


def long_format(df):
    """每条 read 拆成 high / rand 两行：cohort, read_id, kind, start, start_bin, occ_shift, shuf_shift"""
    rows = []
    for kind, scol in [("high", "S_high"), ("rand", "S_rand")]:
        d = pd.DataFrame({"cohort": df["cohort"], "read_id": df["read_id"], "kind": kind,
                          "start": df[scol].astype(float), "read_len": df["read_len"].astype(float)})
        for k in METRICS:
            d[f"{k}_shift"] = 1 - df[f"{k}_{kind}_cls_cos"].astype(float)
        rows.append(d)
    out = pd.concat(rows, ignore_index=True)
    out["start_bin"] = pd.cut(out["start"], BINS, right=False, labels=LABELS)
    return out


def ols(y, X):
    """最小二乘 + 稳健(HC1)标准误；返回 coef, se。"""
    X = np.asarray(X, float); y = np.asarray(y, float)
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    X, y = X[ok], y[ok]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, p = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    meat = (X * resid[:, None] ** 2).T @ X
    cov = XtX_inv @ meat @ XtX_inv * n / max(n - p, 1)
    return beta, np.sqrt(np.diag(cov)), n


def main():
    df = pd.read_csv(RAW)
    log(f"读取 {RAW.name}: {len(df)} 条 read；队列 {df['cohort'].value_counts().to_dict()}")
    L = long_format(df)

    log("\n================ A. 窗口起点分布 ================")
    A = (L.groupby(["cohort", "kind"])
           .agg(n=("start", "size"), start_median=("start", "median"),
                pct_start_lt20=("start", lambda s: round(100 * float((s < 20).mean()), 1)),
                read_len_median=("read_len", "median"))
           .reset_index())
    A.to_csv(OUT / "A_start_distribution.csv", index=False)
    log(A.to_string(index=False))

    log("\n================ B. 随机窗按起点分层的 CLS 偏移（中位数） ================")
    B = (L[L.kind == "rand"].groupby(["cohort", "start_bin"], observed=True)
           .agg(n=("start", "size"), occ_shift=("occ_shift", "median"), shuf_shift=("shuf_shift", "median"))
           .reset_index())
    hi = (L[L.kind == "high"].groupby("cohort")
            .agg(high_occ=("occ_shift", "median"), high_shuf=("shuf_shift", "median")).reset_index())
    B = B.merge(hi, on="cohort", how="left")
    B.to_csv(OUT / "B_shift_by_start_rand.csv", index=False)
    log(B.round(3).to_string(index=False))
    log("   解读：若 0-19 层随机窗的偏移接近 high_*，而越往后越小 → CLS 对 5′ 端扰动天然更敏感。")

    log("\n================ C. 位置匹配比较（同一起点层内：高窗 vs 随机窗） ================")
    crows = []
    for (c, b), g in L.groupby(["cohort", "start_bin"], observed=True):
        h, r = g[g.kind == "high"], g[g.kind == "rand"]
        if len(h) < 10 or len(r) < 10:
            continue
        for k, name in METRICS.items():
            hv, rv = h[f"{k}_shift"].dropna(), r[f"{k}_shift"].dropna()
            p = mannwhitneyu(hv, rv).pvalue if mannwhitneyu and len(hv) and len(rv) else np.nan
            crows.append(dict(cohort=c, start_bin=b, intervention=name, n_high=len(hv), n_rand=len(rv),
                              high_median=round(hv.median(), 3), rand_median=round(rv.median(), 3),
                              diff=round(hv.median() - rv.median(), 3), p_mwu=p))
    C = pd.DataFrame(crows)
    C.to_csv(OUT / "C_position_matched.csv", index=False)
    log(C.to_string(index=False) if len(C) else "   各层样本不足 10，无法匹配")

    log("\n================ D. 线性模型：shift ~ is_high + 起点层 + 队列 ================")
    drows = []
    X0 = pd.get_dummies(L[["start_bin", "cohort"]].astype(str), drop_first=True).astype(float)
    for k, name in METRICS.items():
        y = L[f"{k}_shift"].values
        is_high = (L.kind == "high").astype(float).values[:, None]
        const = np.ones((len(L), 1))
        # 不控制位置
        b0, s0, n0 = ols(y, np.hstack([const, is_high, pd.get_dummies(L["cohort"], drop_first=True).astype(float).values]))
        # 控制位置
        b1, s1, n1 = ols(y, np.hstack([const, is_high, X0.values]))
        keep = 100 * b1[1] / b0[1] if b0[1] else np.nan
        drows.append(dict(intervention=name, n=n1,
                          beta_high_unadjusted=round(b0[1], 4), se_unadj=round(s0[1], 4),
                          beta_high_position_adjusted=round(b1[1], 4), se_adj=round(s1[1], 4),
                          pct_effect_remaining=round(keep, 1)))
        log(f"   {name}: is_high 系数 未控制位置 {b0[1]:+.3f} (SE {s0[1]:.3f}) → 控制位置后 {b1[1]:+.3f} "
            f"(SE {s1[1]:.3f})；保留 {keep:.0f}%")
    D = pd.DataFrame(drows); D.to_csv(OUT / "D_linear_model.csv", index=False)

    log("\n================ 判读 ================")
    # 可识别性：位置层中必须同时有高窗和随机窗，否则 is_high 与位置共线，系数无意义
    ct = pd.crosstab(L["start_bin"], L["kind"])
    shared = [b for b in ct.index if ct.loc[b].get("high", 0) >= 10 and ct.loc[b].get("rand", 0) >= 10]
    if not shared:
        log("   ⚠ 高窗与随机窗的起点完全不重叠（没有任何位置层同时含两类窗口）：")
        log(ct.to_string())
        log("   → is_high 与位置完全共线，D 中的'控制位置后'系数不可识别，不能作为结论。")
        log("   → 现有忠实性数据无法区分'注意力忠实'与'CLS 对读段起点敏感'，须用 00n 的干预实验检验。")
    else:
        log(f"   可比较的位置层: {shared}")
        for _, r in D.iterrows():
            k = r.pct_effect_remaining
            if k >= 70:   v = "忠实性效应在控制位置后大部分保留"
            elif k >= 30: v = "忠实性效应约一半来自位置，须以位置匹配对照重报"
            else:         v = "忠实性效应主要来自位置，须用位置匹配对照重做"
            log(f"   {r.intervention}: 控制位置后保留 {k}% → {v}")
        log("   注：分层较粗时残余位置混杂会使保留比例偏高，可视为非位置效应的上限。")
    log(f"\n[DONE] {OUT}")


if __name__ == "__main__":
    main()
