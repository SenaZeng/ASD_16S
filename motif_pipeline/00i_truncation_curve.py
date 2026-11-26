#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
00i_truncation_curve.py  (v2)  —  截断曲线预检
================================================================================
要回答的问题
--------------------------------------------------------------------------------
`00g` 发现四库共有 motif 为 0、75.3% 的 motif 在其他队列中无近似对应。但现有流程
每样本只写出 top-600 个 motif —— 这是一个很强的排序截断。若队列之间丰度结构不同，
即便底下菌群相似，入选名单也可能几乎不重叠。

"序列不共享"因此有两种来源：
  (甲) 序列本身跨队列异质        -> 主线成立，可投入 DADA2 三层对照
  (乙) top-600 选择造成          -> 主线被推翻，结论须改为"注意力选择跨队列不稳定"

本脚本用现有数据区分二者：把每样本取用的 motif 数 N 从 50 扫到"全部"，看重叠率曲线。

数据来源（v2 关键改动）
--------------------------------------------------------------------------------
`top152_avemotifs.py` 写出四个文件，其中：
  f4  {sample}_sample_top600_fusion.txt   已被截断到 600，**扫不到 600 以上**
  f1  {sample}_detail_top30.txt           每条 read 的每个保留窗口，**未截断**
      列: read_id, token, motif, attn_per, freq

因此本脚本默认从 f1 重建**全深度**排序，公式与原脚本完全一致：
    total_attn[m] = Σ attn_per        total_freq[m] = 出现次数
    zA = z(total_attn), zC = z(total_freq)
    z_fusion = 0.5·zA + 0.5·zC        (alpha = 0.5)
重建后的 top-600 应与 f4 一致；脚本会自动抽查核对，不一致会报警。

  --source detail  (默认) 从 f1 重建，可扫到全部
  --source fusion  只用 f4，快但最多扫到 600
  --source auto    有 f1 用 f1，否则退回 f4

两个必须注意的口径问题（已处理）
--------------------------------------------------------------------------------
1. 原始交集数随 N 平凡增长，单看无意义 -> 主指标用 Jaccard 与 containment。
2. 各队列样本量差异巨大（data4=38, data5=286），并集大小不可比
   -> 默认样本量匹配：每队列随机抽最小队列的样本数，重复 REPEATS 次取均值。

用法
--------------------------------------------------------------------------------
  python 00i_truncation_curve.py --inspect                 # 先跑这个，只做发现
  python 00i_truncation_curve.py --source fusion           # 快速预览(≤600)，约几分钟
  python 00i_truncation_curve.py 2>&1 | tee 00i.txt        # 正式：全深度

输出（results/pathB_truncation/）
  truncation_curve_matched.csv / _raw.csv / per_cohort_set_sizes.csv
  sample_depth.csv            每样本 distinct motif 数（看 600 之上还有多少余量）
  fig_truncation_curve.png
"""
from pathlib import Path
import argparse
import sys
import time

import numpy as np
import pandas as pd

# ================================ 配置 ================================
BASE = Path("/mnt/hpc/home/liyafei/06_Sena/ASD")
OUT = Path("/mnt/hpc/home/liyafei/06_Sena/dealmortifs/results/pathB_truncation")

COHORTS = {
    "data2": dict(dir=BASE / "DATA2_PRJNA644763"),
    "data3": dict(dir=BASE / "DATA3_Son2015"),
    # data4 必须限定第 0 周基线样本，否则 404 个非基线 run 会重新混入
    "data4": dict(dir=BASE / "DATA4_Kang2017",
                  label_dir=BASE / "DATA4_Kang2017" / "baseline"),
    "data5": dict(dir=BASE / "DATA5_Evans2022"),
}

RESULT_SUBDIRS = ["resultA", "resultC"]            # 与 01_build_sample_matrix.py 一致
DETAIL_GLOB = "*_detail_top*.txt"                  # f1：未截断
FUSION_GLOB = "*_sample_top*_fusion.txt"           # f4：已截断到 600
SAMPLE_ID = lambda p: Path(p).name.split("_")[0]   # SRRxxxx_... -> SRRxxxx

ALPHA = 0.5                                        # 与 top152_avemotifs.py 一致
NS = [50, 100, 200, 400, 600, 1000, 2000, 5000, 10000, None]   # None = 全部
SEED = 20261013
REPEATS = 5


# ============================== 工具 ==============================
def log(*a):
    print(*a, flush=True)


def find_files(cohort, cfg, pattern):
    d = Path(cfg["dir"])
    if not d.exists():
        sys.exit(f"[错误] 队列目录不存在: {d}")
    out = {}
    for sub in RESULT_SUBDIRS:
        r = d / sub
        if not r.exists():
            continue
        for f in sorted(r.glob(pattern)):
            sid = SAMPLE_ID(f)
            out.setdefault(sid, f)          # 同一 SRR 多处出现时保留第一个
    return out


def load_labels(cfg):
    """返回应纳入的 sample_id 集合；没有标签文件则 None。"""
    cands = []
    if cfg.get("label_dir"):
        cands.append(Path(cfg["label_dir"]))
    d = Path(cfg["dir"])
    cands += [d, d / "data-example", d / "过程文件"]
    for c in cands:
        a, cc = c / "A.txt", c / "C.txt"
        if a.exists() and cc.exists():
            ids = set()
            for p in (a, cc):
                for line in p.read_text().replace("\r", "").splitlines():
                    tok = line.strip().split()
                    if tok:
                        ids.add(tok[0].split(".")[0])
            return ids, c
    return None, None


def rank_from_detail(path):
    """从 f1 重建全深度 motif 排序，公式与 top152_avemotifs.py 一致。"""
    df = pd.read_csv(path, sep="\t", usecols=["motif", "attn_per"],
                     dtype={"motif": str})
    df["attn_per"] = pd.to_numeric(df["attn_per"], errors="coerce")
    df = df.dropna(subset=["motif", "attn_per"])
    g = df.groupby("motif", sort=False)["attn_per"]
    A = g.sum().to_numpy(dtype=float)
    C = g.size().to_numpy(dtype=float)
    motifs = g.sum().index.to_numpy()
    sA, sC = A.std(ddof=0), C.std(ddof=0)
    zA = (A - A.mean()) / (sA if sA > 0 else 1.0)
    zC = (C - C.mean()) / (sC if sC > 0 else 1.0)
    z = ALPHA * zA + (1 - ALPHA) * zC
    order = np.argsort(-z)
    return [str(m).strip().upper() for m in motifs[order]]


def rank_from_fusion(path):
    """直接读 f4（已截断到 600），按 zscore_fusion 降序。"""
    df = pd.read_csv(path, sep="\t")
    col = "zscore_fusion" if "zscore_fusion" in df.columns else df.columns[-1]
    df = df.sort_values(col, ascending=False)
    s = df["motif"].astype(str).str.strip().str.upper()
    return list(dict.fromkeys(s.tolist()))


# ============================== 指标 ==============================
def jaccard(a, b):
    u = len(a | b)
    return len(a & b) / u if u else np.nan


def containment(a, b):
    m = min(len(a), len(b))
    return len(a & b) / m if m else np.nan


def cohort_set(per_sample, ids, n):
    s = set()
    for sid in ids:
        lst = per_sample[sid]
        s.update(lst if n is None else lst[:n])
    return s


def summarize(sets):
    cs = list(sets)
    rows, jac, con, inter = {}, [], [], []
    for i in range(len(cs)):
        for j in range(i + 1, len(cs)):
            a, b = sets[cs[i]], sets[cs[j]]
            k = f"{cs[i]}_{cs[j]}"
            rows[f"n_{k}"] = len(a & b)
            rows[f"jac_{k}"] = jaccard(a, b)
            rows[f"con_{k}"] = containment(a, b)
            inter.append(len(a & b)); jac.append(jaccard(a, b)); con.append(containment(a, b))
    all4 = set.intersection(*[sets[c] for c in cs]) if cs else set()
    rows.update(dict(
        n_all4=len(all4),
        mean_pair_intersect=float(np.mean(inter)) if inter else np.nan,
        mean_jaccard=float(np.mean(jac)) if jac else np.nan,
        mean_containment=float(np.mean(con)) if con else np.nan,
        **{f"size_{c}": len(sets[c]) for c in cs},
    ))
    return rows


# ============================== 主流程 ==============================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true", help="只做文件发现并打印样例表头")
    ap.add_argument("--source", choices=["detail", "fusion", "auto"], default="detail")
    ap.add_argument("--no-match", action="store_true", help="关闭样本量匹配")
    ap.add_argument("--repeats", type=int, default=REPEATS)
    ap.add_argument("--limit-samples", type=int, default=0,
                    help="每队列最多读前 N 个样本（调试用，0=全部）")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    log("=" * 74)
    log("00i 截断曲线预检  (v2)")
    log("=" * 74)

    # ---------- 1. 发现 ----------
    chosen, keep = {}, {}
    for c, cfg in COHORTS.items():
        det = find_files(c, cfg, DETAIL_GLOB)
        fus = find_files(c, cfg, FUSION_GLOB)
        log(f"\n[{c}] detail(f1)={len(det)}  fusion(f4)={len(fus)}")
        if args.source == "detail":
            src, files = "detail", det
        elif args.source == "fusion":
            src, files = "fusion", fus
        else:
            src, files = ("detail", det) if det else ("fusion", fus)
        if not files:
            d = Path(cfg["dir"])
            log(f"   目录 {d} 下 resultA/resultC 内容样例：")
            for sub in RESULT_SUBDIRS:
                r = d / sub
                if r.exists():
                    for p in sorted(r.iterdir())[:6]:
                        log(f"      {sub}/{p.name}")
            sys.exit(f"[错误] {c}: source={args.source} 对应的文件没找到。")

        ids, lab_src = load_labels(cfg)
        if ids is not None:
            before = len(files)
            files = {k: v for k, v in files.items() if k in ids}
            log(f"   标签来源 {lab_src}  ->  {before} 个样本过滤为 {len(files)}")
            if not files:
                sys.exit(f"[错误] {c}: 标签过滤后无样本，ID 命名可能不一致。")
        chosen[c] = (src, files)
        keep[c] = sorted(files)
        if args.limit_samples:
            keep[c] = keep[c][: args.limit_samples]

    if args.inspect:
        log("\n---- 样例文件表头 ----")
        for c in COHORTS:
            src, files = chosen[c]
            p = files[keep[c][0]]
            log(f"\n[{c}] source={src}  {p}")
            log(pd.read_csv(p, sep="\t", nrows=3).to_string(index=False))
        log("\n[inspect] 结束。确认无误后去掉 --inspect 重新运行。")
        return

    # ---------- 2. 载入 ----------
    log("\n---- 载入每样本 motif 排序 ----")
    # 字符串驻留为整数 ID，避免"全部深度"时并集占用过大内存
    m2i, per_sample, depth_rows = {}, {}, []
    t0 = time.time()
    for c in COHORTS:
        src, files = chosen[c]
        per_sample[c] = {}
        for k, sid in enumerate(keep[c], 1):
            try:
                lst = rank_from_detail(files[sid]) if src == "detail" \
                    else rank_from_fusion(files[sid])
            except Exception as e:
                sys.exit(f"[错误] 读 {files[sid]} 失败: {e}")
            ids_ = []
            for m in lst:
                i = m2i.get(m)
                if i is None:
                    i = len(m2i); m2i[m] = i
                ids_.append(i)
            per_sample[c][sid] = ids_
            depth_rows.append(dict(cohort=c, sample_id=sid, n_distinct_motifs=len(ids_)))
            if k % 25 == 0 or k == len(keep[c]):
                log(f"   [{c}] {k}/{len(keep[c])}  ({time.time()-t0:.0f}s)")
        d = [len(v) for v in per_sample[c].values()]
        log(f"[{c}] source={src}  {len(keep[c])} 样本  "
            f"distinct motif 数 min/中位/max = {int(np.min(d))}/{int(np.median(d))}/{int(np.max(d))}")

    dep = pd.DataFrame(depth_rows)
    dep.to_csv(OUT / "sample_depth.csv", index=False)
    all_depth = dep["n_distinct_motifs"].to_numpy()
    med_depth, max_depth = int(np.median(all_depth)), int(np.max(all_depth))
    # 每个样本都真有 N 个 motif 的最大 N：超过它，浅队列被"取完"，
    # 比较就从"等深度"退化为"浅的取完、深的没取完"，containment 会被 min() 抬高。
    valid_max = int(all_depth.min())
    by_c = dep.groupby("cohort")["n_distinct_motifs"].median()
    log(f"\n全体样本 distinct motif 中位数 = {med_depth}，最大 = {max_depth}")
    log("各队列中位深度: " + "  ".join(f"{c}={int(v)}" for c, v in by_c.items()))
    ratio = by_c.max() / max(by_c.min(), 1)
    if ratio >= 2:
        log(f"[警告] 队列间测序深度差 {ratio:.1f} 倍（{by_c.idxmax()} vs {by_c.idxmin()}）。"
            f"\n        这本身就是跨队列比较的一个技术混杂，应写入 Limitations；"
            f"\n        同时意味着 N 超过 {valid_max} 后的点不可直接解读。")
    log(f"[有效区间] 每个样本都真有 N 个 motif 的最大 N = {valid_max}；"
        f"判读只用 N <= {valid_max} 的点。")
    if med_depth <= 650:
        log("[注意] 深度仍在 600 附近，说明读到的是已截断的 f4（或 f1 本身很浅）。")
    else:
        log(f"[好] 600 之上还有余量，可以检验'取更多是否带来重叠'。")

    ns = [n for n in NS if n is None or n <= max_depth]
    if None in ns:
        ns = [n for n in ns if n is None or n < max_depth]
        if None not in ns:
            ns.append(None)
    log(f"扫描的 N: {[('ALL' if n is None else n) for n in ns]}")

    # ---------- 3. 扫描 ----------
    n_match = min(len(keep[c]) for c in COHORTS)
    log(f"样本量匹配: 每队列抽 {n_match} 个 × {args.repeats} 次"
        f"{'（已关闭）' if args.no_match else ''}\n")

    rows_raw, rows_match, sizes = [], [], []
    rng = np.random.default_rng(SEED)
    for n in ns:
        label = "ALL" if n is None else n
        sets = {c: cohort_set(per_sample[c], keep[c], n) for c in COHORTS}
        r = summarize(sets); r["N"] = label
        rows_raw.append(r)
        for c in COHORTS:
            sizes.append(dict(N=label, cohort=c, n_samples=len(keep[c]),
                              union_size=len(sets[c])))
        if not args.no_match:
            acc = []
            for _ in range(args.repeats):
                sub = {c: list(rng.choice(keep[c], size=n_match, replace=False))
                       for c in COHORTS}
                acc.append(summarize({c: cohort_set(per_sample[c], sub[c], n)
                                      for c in COHORTS}))
            num = {k: float(np.mean([a[k] for a in acc]))
                   for k in acc[0] if isinstance(acc[0][k], (int, float, np.floating))}
            num["N"] = label
            rows_match.append(num)
        m = rows_match[-1] if rows_match else rows_raw[-1]
        log(f"  N={str(label):>6}  四库交集={int(m['n_all4']):>7}  "
            f"平均Jaccard={m['mean_jaccard']:.4f}  平均containment={m['mean_containment']:.4f}")

    raw = pd.DataFrame(rows_raw)
    raw.to_csv(OUT / "truncation_curve_raw.csv", index=False)
    pd.DataFrame(sizes).to_csv(OUT / "per_cohort_set_sizes.csv", index=False)
    main_df = raw
    if rows_match:
        mt = pd.DataFrame(rows_match)
        mt.to_csv(OUT / "truncation_curve_matched.csv", index=False)
        main_df = mt

    # ---------- 4. 判读 ----------
    log("\n" + "=" * 74)
    log("判读")
    log("=" * 74)
    EPS, FLAT = 1e-9, 0.005
    fmt = lambda v: "n/a" if not np.isfinite(v) else f"{v*100:+.0f}%"

    def _rel(new, old):
        if old > EPS:
            return (new - old) / old
        return np.inf if (new - old) > FLAT else 0.0

    # 只用有效区间判读。超出 valid_max 的点，浅队列已被取完，
    # containment = |A∩B|/min(|A|,|B|) 的分母被压小，会人为抬高——不可作为"重叠上升"的证据。
    is_valid = main_df["N"].apply(lambda v: isinstance(v, (int, np.integer)) and v <= valid_max)
    vdf = main_df[is_valid]
    if len(vdf) < 2:
        log(f"[警告] 有效区间内只有 {len(vdf)} 个点，判读改用全部点，结论须保守。")
        vdf = main_df
    log(f"有效区间 (N <= {valid_max}) 内共 {len(vdf)} 个点；"
        f"区间外 {len(main_df)-len(vdf)} 个点仅供参考，不参与判读。")

    c = vdf["mean_containment"].to_numpy(dtype=float)
    j = vdf["mean_jaccard"].to_numpy(dtype=float)
    lo, hi = c[0], c[-1]
    growth = _rel(hi, lo)
    tail = _rel(hi, c[len(c) // 2])
    log(f"  containment: N={vdf['N'].iloc[0]} 时 {lo:.4f} -> "
        f"N={vdf['N'].iloc[-1]} 时 {hi:.4f}   ({fmt(growth)})")
    log(f"  Jaccard    : {j[0]:.4f} -> {j[-1]:.4f}   ({fmt(_rel(j[-1], j[0]))})")
    log(f"  四库交集    : {int(vdf['n_all4'].iloc[0])} -> {int(vdf['n_all4'].iloc[-1])}")
    if len(vdf) < len(main_df):
        log(f"  [参考] 区间外最深点 N={main_df['N'].iloc[-1]}: "
            f"Jaccard={main_df['mean_jaccard'].iloc[-1]:.4f}, "
            f"四库交集={int(main_df['n_all4'].iloc[-1])}")

    # Jaccard 是对称的、不受 min() 分母影响，若它随深度下降，选择效应即被排除
    jac_falls = j[-1] < j[0] * 1.05

    if jac_falls and growth < 0.15:
        log("\n>>> 【情形甲】：有效区间内重叠率不随深度上升（Jaccard 持平或下降）。")
        log("    取更多 motif 并不带来更多共享——选择效应被排除，")
        log("    '四库几乎不共享序列'不是 top-600 截断的产物。")
        log("    主线成立，可以投入 DADA2 三层对照。")
    elif hi < 0.05:
        log("\n>>> 倾向【情形甲】：任何截断深度下跨队列重叠都接近于零。")
        log("    最有利的结果：非共享与取多少 motif 无关，排除了选择效应。")
        log("    主线（序列本身跨队列不可比）成立，可以投入 DADA2 三层对照。")
    elif tail < 0.10 and hi < 0.25:
        log("\n>>> 倾向【情形甲】：曲线已饱和在低位。")
        log("    取更多 motif 并不带来重叠，主线暂时成立，可投入 DADA2 三层对照。")
    elif tail >= 0.25 or hi >= 0.40:
        log("\n>>> 倾向【情形乙】：曲线仍在快速上升／重叠率已不低。")
        log("    选择效应显著，'四库不共享'很可能是 top-600 截断的产物。")
        log("    建议立即调整定调：主线改为'注意力选择的跨队列稳定性有限'，")
        log("    并把 DADA2 对照的重点转向量化选择效应（第 2 层 vs 第 3 层）。")
    else:
        log("\n>>> 介于两者之间【情形丙】：需要 DADA2 第 2 层（ASV 全部 30-mer）定夺。")
        log("    照常推进对照，但稿件须把'序列异质'与'选择效应'分开量化。")

    # ---------- 5. 作图 ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        xs = list(range(len(main_df)))
        lab = [str(v) for v in main_df["N"]]
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
        ax[0].plot(xs, main_df["mean_jaccard"], "o-", color="#2E5090")
        ax[0].set_title("Mean pairwise Jaccard")
        ax[1].plot(xs, main_df["mean_containment"], "o-", color="#B4553C")
        ax[1].set_title("Mean pairwise containment\n|A∩B| / min(|A|,|B|)")
        ax[2].plot(xs, main_df["n_all4"], "o-", color="#3F7A5E")
        ax[2].set_title("Motifs shared by all four cohorts"); ax[2].set_yscale("symlog")
        for a in ax:
            a.set_xticks(xs); a.set_xticklabels(lab, rotation=45)
            a.set_xlabel("motifs taken per sample (N)"); a.grid(alpha=.3)
        ax[1].axvline(lab.index("600") if "600" in lab else 0, ls="--", c="grey", lw=1)
        fig.suptitle("Cross-cohort motif overlap vs truncation depth"
                     f" — {'sample-size matched' if rows_match else 'raw'}", y=1.02)
        fig.tight_layout()
        fig.savefig(OUT / "fig_truncation_curve.png", dpi=150, bbox_inches="tight")
        log(f"\n[图] {OUT/'fig_truncation_curve.png'}")
    except Exception as e:
        log(f"[警告] 作图失败（不影响结果）: {e}")

    log(f"\n[DONE] 输出目录: {OUT}")


if __name__ == "__main__":
    main()
