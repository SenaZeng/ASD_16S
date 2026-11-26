#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
05_meta_forest.py  —  路线 B 第 ⑤ 步：跨库随机效应元分析 + forest + I²   (v2, 2026-10-10)
================================================================
输入：../pathB_stats/stats_<cohort>_genus_subjboot.csv （02b 产出）
     每库每属: median_g, subj_ci_lo/hi → SE = (ci_hi - ci_lo) / (2 * 1.96)
方法：DerSimonian–Laird 随机效应；I²；sign-concordance；LOCO（留一库）敏感性。

v2 改动：
  (1) 判定把 LOCO 纳入（与稿件"稳健 = 留一队列下稳定"的定义一致）：
        ROBUST_*      : pooled CI 不跨 0，≥3/4 同号，I² < 50%，且 k≥3 时【剔除任一库后 CI 仍不跨 0】
        CONSISTENT_*  : pooled CI 不跨 0，≥3/4 同号，但 I² ≥ 50% 或 LOCO 不稳定
        SIGN_FLIPPING : 同号比例 < 3/4
        INCONCLUSIVE  : 其余
      旧版判定不看 LOCO，可能把“依赖单一队列”的属标为 ROBUST。
  (2) 结果表新增列：loco_stable、loco_min_lo、loco_max_hi、loco_n_cross0。
  (3) KEY_GENERA 加入 Alistipes / Eubacterium / Megamonas / Clostridium（画 forest + 打印 LOCO）。
  (4) 额外标注 pooled_sig：pooled CI 是否不跨 0（便于发现“合并显著但同号率 2/3”的属）。

输出：
  ../pathB_stats/meta_genus_forest.csv ；results/tbl5_meta_genus_forest.csv
  results/fig5_forest_<genus>.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS   = Path("/mnt/hpc/home/liyafei/06_Sena/dealmortifs/results")
STATS_DIR = RESULTS / "pathB_stats"
FIG_DIR   = RESULTS
FIG_DIR.mkdir(parents=True, exist_ok=True)

COHORTS = ["data2", "data3", "data4", "data5"]
Z = 1.959964
KEY_GENERA = ["Bifidobacterium", "Alistipes", "Parabacteroides", "Akkermansia", "Bacteroides",
              "Faecalibacterium", "Roseburia", "Eubacterium", "Megamonas", "Clostridium",
              "Desulfovibrio", "Prevotella"]
MIN_SE = 1e-3


def _rd(path, **kw):
    p = Path(str(path))
    if not p.exists():
        alt = p.with_suffix(".tsv" if p.suffix == ".csv" else ".csv")
        if alt.exists():
            p = alt
    with open(p, "r") as _f:
        head = _f.readline()
    return pd.read_csv(p, sep=("\t" if "\t" in head else ","), **kw)


def load_all():
    """→ dict[genus] = list of (cohort, g, se)"""
    per = {}
    for c in COHORTS:
        fp = STATS_DIR / f"stats_{c}_genus_subjboot.csv"
        if not fp.exists() and not fp.with_suffix(".tsv").exists():
            print(f"   [WARN] 缺 {fp}"); continue
        df = _rd(fp)
        for r in df.itertuples():
            lo, hi = r.subj_ci_lo, r.subj_ci_hi
            if pd.isna(lo) or pd.isna(hi):
                continue
            se = max((hi - lo) / (2 * Z), MIN_SE)
            per.setdefault(r.genus, []).append((c, float(r.median_g), float(se)))
    return per


def dl_meta(gs, ses):
    g = np.asarray(gs, float); v = np.asarray(ses, float) ** 2
    k = len(g)
    w = 1.0 / v
    g_fe = (w * g).sum() / w.sum()
    Q = (w * (g - g_fe) ** 2).sum()
    df = k - 1
    C = w.sum() - (w ** 2).sum() / w.sum()
    tau2 = max(0.0, (Q - df) / C) if (C > 0 and k > 1) else 0.0
    ws = 1.0 / (v + tau2)
    g_re = (ws * g).sum() / ws.sum()
    se_re = np.sqrt(1.0 / ws.sum())
    lo, hi = g_re - Z * se_re, g_re + Z * se_re
    I2 = max(0.0, (Q - df) / Q) * 100 if (Q > 0 and k > 1) else 0.0
    sign_conc = np.mean(np.sign(g) == np.sign(g_re)) if k else np.nan
    return dict(k=k, pooled_g=g_re, ci_lo=lo, ci_hi=hi, se=se_re,
                I2=I2, Q=Q, tau2=tau2, sign_conc=sign_conc)


def loco(gs, ses):
    """留一库：返回剔除每个库后的 (pooled, lo, hi)。k<3 返回空。"""
    out = []
    if len(gs) < 3:
        return out
    for i in range(len(gs)):
        g2 = [x for j, x in enumerate(gs) if j != i]
        s2 = [x for j, x in enumerate(ses) if j != i]
        m = dl_meta(g2, s2)
        out.append((m["pooled_g"], m["ci_lo"], m["ci_hi"]))
    return out


def loco_summary(m, lo_list):
    """LOCO 稳定 = 剔除任一库后 CI 仍不跨 0 且方向与全库一致。"""
    if not lo_list:
        return dict(loco_stable=np.nan, loco_min_lo=np.nan, loco_max_hi=np.nan, loco_n_cross0=np.nan)
    sign = np.sign(m["pooled_g"])
    n_cross = sum(1 for _, lo, hi in lo_list if lo <= 0 <= hi)
    same_dir = all(np.sign(p) == sign for p, _, _ in lo_list)
    return dict(loco_stable=bool(n_cross == 0 and same_dir),
                loco_min_lo=round(min(lo for _, lo, _ in lo_list), 3),
                loco_max_hi=round(max(hi for _, _, hi in lo_list), 3),
                loco_n_cross0=int(n_cross))


def verdict(m, gs, loco_stable):
    if m["k"] < 2:
        return "SINGLE_COHORT"
    lo, hi, I2 = m["ci_lo"], m["ci_hi"], m["I2"]
    same = max(np.mean(np.sign(gs) > 0), np.mean(np.sign(gs) < 0))
    pooled_sig = (lo > 0) or (hi < 0)
    side = "ASD" if lo > 0 else "CTRL"
    if pooled_sig and same >= 0.75:
        loco_ok = True if (m["k"] < 3 or pd.isna(loco_stable)) else bool(loco_stable)
        if I2 < 50 and loco_ok:
            return f"ROBUST_{side}"
        return f"CONSISTENT_{side}"
    if same < 0.75:
        return "SIGN_FLIPPING"
    return "INCONCLUSIVE"


def forest_plot(genus, entries, m, path):
    fig, ax = plt.subplots(figsize=(6.2, 0.5 * len(entries) + 1.6))
    ys = list(range(len(entries), 0, -1))
    for (c, g, se), y in zip(entries, ys):
        lo, hi = g - Z * se, g + Z * se
        ax.plot([lo, hi], [y, y], "-", color="#4C72B0", lw=1.6)
        ax.plot(g, y, "s", color="#1F4E79", ms=7)
        ax.text(hi + 0.02, y, f"{g:+.2f} [{lo:+.2f}, {hi:+.2f}]", va="center", fontsize=8, color="#333")
    yp = 0
    cx, lo, hi = m["pooled_g"], m["ci_lo"], m["ci_hi"]
    ax.fill([lo, cx, hi, cx], [yp, yp + 0.25, yp, yp - 0.25], color="#C44E52", alpha=0.85)
    ax.text(hi + 0.02, yp, f"pooled {cx:+.2f} [{lo:+.2f}, {hi:+.2f}]",
            va="center", fontsize=8, color="#C44E52", fontweight="bold")
    ax.axvline(0, color="#888", ls="--", lw=1)
    ax.set_yticks(ys + [yp])
    ax.set_yticklabels([c for c, _, _ in entries] + ["pooled (RE)"])
    ax.set_xlabel("Hedges' g  (ASD − CTRL, subject-level)")
    ax.set_title(f"{genus}   (I² = {m['I2']:.0f}%, k = {m['k']})", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    per = load_all()
    print(f"可元分析的属数（≥1库有CI）: {len(per)}")
    rows = []
    for genus, entries in per.items():
        gs = [g for _, g, _ in entries]; ses = [s for _, _, s in entries]
        m = dl_meta(gs, ses)
        ls = loco_summary(m, loco(gs, ses))
        v = verdict(m, np.array(gs), ls["loco_stable"])
        rows.append(dict(genus=genus, k=m["k"], pooled_g=round(m["pooled_g"], 3),
                         ci_lo=round(m["ci_lo"], 3), ci_hi=round(m["ci_hi"], 3),
                         pooled_sig=bool(m["ci_lo"] > 0 or m["ci_hi"] < 0),
                         I2=round(m["I2"], 1), tau2=round(m["tau2"], 4),
                         sign_conc=round(m["sign_conc"], 2), **ls, verdict=v,
                         cohorts=",".join(c for c, _, _ in entries)))
    meta = pd.DataFrame(rows)
    if len(meta):
        meta = meta.sort_values(["verdict", "I2"], ascending=[True, False])
    meta.to_csv(STATS_DIR / "meta_genus_forest.csv", index=False)
    meta.to_csv(RESULTS / "tbl5_meta_genus_forest.csv", index=False)

    drawn = []
    for genus in KEY_GENERA:
        if genus in per and len(per[genus]) >= 2:
            m = dl_meta([g for _, g, _ in per[genus]], [s for _, _, s in per[genus]])
            forest_plot(genus, per[genus], m, FIG_DIR / f"fig5_forest_{genus}.png")
            drawn.append(genus)

    pd.set_option("display.width", 250)
    print("\n================ 元分析结果（k≥2，按判定排序）================")
    cols = ["genus", "k", "pooled_g", "ci_lo", "ci_hi", "I2", "sign_conc",
            "loco_stable", "loco_n_cross0", "verdict", "cohorts"]
    print(meta[meta["k"] >= 2][cols].to_string(index=False))
    print("\n---- 合并 CI 不跨 0 的属（不论判定）----")
    print(meta[(meta["k"] >= 2) & meta["pooled_sig"]][cols].to_string(index=False))
    print(f"\n已画 forest 图: {drawn}")
    print(f"[DONE] 表: {STATS_DIR}/meta_genus_forest.csv")

    print("\n================ 留一库(LOCO)敏感性 · 关键属 ================")
    for genus in KEY_GENERA:
        if genus in per and len(per[genus]) >= 3:
            gs = [g for _, g, _ in per[genus]]; ses = [s for _, _, s in per[genus]]
            cohs = [c for c, _, _ in per[genus]]
            base = dl_meta(gs, ses)
            print(f"\n{genus}: 全库 pooled {base['pooled_g']:+.2f} "
                  f"[{base['ci_lo']:+.2f},{base['ci_hi']:+.2f}], I²={base['I2']:.0f}%")
            for (pg, lo, hi), drop in zip(loco(gs, ses), cohs):
                flip = " ← CI跨0" if lo <= 0 <= hi else ""
                print(f"   剔除{drop}: pooled {pg:+.2f} [{lo:+.2f},{hi:+.2f}]{flip}")


if __name__ == "__main__":
    main()
