#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
00n_position_vs_content.py  —  注意力窗口偏向 5′ 端：是"位置"还是"内容"？（GPU，小规模）
================================================================
背景：
  00l：每读段保留的窗口约一半起点 < 20 nt。
  00m：06a 的 1000 条读段中，最高注意力窗口【100%】起点为 0；随机对照窗【0%】起点 < 20。
       高窗与位置完全共线，现有忠实性数据无法区分"注意力忠实"与"CLS 对读段起点敏感"。
       （00m 的线性模型"保留 102% / 83%"是共线下不可识别的数值，无效。）

本脚本用与主流程完全相同的窗口选择代码（从 top152_avemotifs1.py 导入），做四个干预：
  E1 原始读段                      → 最高窗口起点（基线）
  E2 去掉前 40 nt                  → 原第 40 nt 处的内容现位于起点。
                                     若最高窗口仍在起点 → 选择跟着【位置】走
  E3 前接 40 nt 随机序列           → 起点是无意义的随机序列。
                                     最高窗口落在随机前缀内 → 【位置】；落在 40±5 → 【内容】
  E4 CLS 敏感度随位置的曲线        → 在若干固定起点处 shuffle 30 nt，记录 1 − cos(CLS)；
                                     对原始读段和 E3 读段各做一次。
                                     若起点 0 处的偏移远大于其他位置，且对随机前缀同样如此
                                     → 06a 的"高窗偏移更大"来自位置敏感，而非注意力忠实

用法（在任一队列目录下运行，模型路径与 06a 相同）：
  cd /mnt/hpc/home/liyafei/06_Sena/ASD/DATA2_PRJNA644763
  CUDA_VISIBLE_DEVICES=0 nohup python /mnt/hpc/home/liyafei/06_Sena/dealmortifs/core/00n_position_vs_content.py \
        > /mnt/hpc/home/liyafei/06_Sena/dealmortifs/results/log_00n.log 2>&1 &
  （GPU 约 5–15 分钟；纯 CPU 约 1–2 小时）
输出：results/pathB_posvscontent/{per_read.csv, E4_profile.csv, summary.csv, posvscontent.log}
"""
import contextlib
import glob
import importlib.util
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO

BASE     = Path("/mnt/hpc/home/liyafei/06_Sena/ASD")
RESULTS  = Path("/mnt/hpc/home/liyafei/06_Sena/dealmortifs/results")
OUT      = RESULTS / "pathB_posvscontent"
EXTRACT  = Path(os.environ.get("EXTRACT_SCRIPT", str(BASE / "DATA2_PRJNA644763" / "top152_avemotifs1.py")))
COHORTS  = {"data2": "DATA2_PRJNA644763", "data3": "DATA3_Son2015",
            "data4": "DATA4_Kang2017",    "data5": "DATA5_Evans2022"}
N_READS  = int(os.environ.get("N_READS", 150))
PREFIX   = 40
OFFSETS  = [0, 10, 20, 30, 45, 60, 90, 120, 160, 200, 240]
SEED     = 0
OUT.mkdir(parents=True, exist_ok=True)

_LOG = open(OUT / "posvscontent.log", "w")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); _LOG.write(s + "\n"); _LOG.flush()


# ---------------------------------------------------------------- 导入主流程（模型 + 函数）
def load_extractor():
    """在 EXTRACT 所在目录执行导入，使其 './DNABERT2-AttentionExtracted' 相对路径可用。"""
    cwd = os.getcwd()
    os.chdir(EXTRACT.parent)
    try:
        spec = importlib.util.spec_from_file_location("extract_mod", EXTRACT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)          # __main__ 段不会执行
    finally:
        os.chdir(cwd)
    return mod

def _np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)

def _no_grad():
    try:
        import torch
        return torch.no_grad()
    except Exception:
        return contextlib.nullcontext()


def select_windows(mod, seq):
    """与 process_one_fasta 内的单读段逻辑逐行对应；返回按分数降序的保留窗口 [(start, score), ...]。"""
    span = mod.WINDOW_SPAN
    L = len(seq)
    if L < span:
        return []
    tokens, scores_T, offsets_T, token_ids = mod._forward_subword(seq)
    valid = mod._valid_token_mask(tokens, offsets_T, token_ids)
    tokens_v  = [t for t, m in zip(tokens, valid) if m]
    offsets_v = [o for o, m in zip(offsets_T, valid) if m]
    scores_v  = _np(scores_T)[np.asarray(valid, bool)]
    if len(tokens_v) == 0:
        return []
    k = min(mod.TOPK_SEEDS, len(tokens_v))
    idxs = np.argsort(-scores_v, kind="stable")[:k]
    seeds = [(tokens_v[i], float(scores_v[i]), int(i)) for i in idxs]
    if mod.DEDUP_SAME_TOKEN_BEST:
        best = {}
        for tok, sc, i in seeds:
            if tok not in best or sc > best[tok][0]:
                best[tok] = (sc, i)
        seeds = sorted([(t, sc, i) for t, (sc, i) in best.items()], key=lambda x: x[1], reverse=True)
    sv_list = scores_v.tolist()
    cands = []
    for tok, sc, i in seeds:
        s_i, e_i = offsets_v[i]
        S, E, base = mod._refine_center_best_score((s_i + e_i) // 2, mod.LOCAL_REFINE_RADIUS, L, span,
                                                   sv_list, offsets_v)
        if S is None or base is None:
            continue
        cands.append(dict(start=S, end=E, center=(S + E) // 2, score=base))
    kept = mod._nms_windows(cands, span=span, variant=mod.NMS_VARIANT,
                            overlap_frac=mod.NMS_OVERLAP_FRAC, min_start_dist=mod.NMS_MIN_START_DIST,
                            center_dist_min=mod.NMS_CENTER_DIST_MIN, iou_thresh=mod.NMS_IOU_THRESH)
    if cands and not kept:
        kept = sorted(cands, key=lambda c: c["score"], reverse=True)[:mod.N_MAX_PER_READ]
    kept = kept[:mod.N_MAX_PER_READ]
    return [(c["start"], c["score"]) for c in kept]


def cls_vec(mod, seq):
    enc = mod.tokenizer(seq, return_tensors="pt")
    enc = {k: v.to(mod.device) for k, v in enc.items()} if hasattr(mod, "device") else enc
    with _no_grad():
        out = mod.model(**enc)
    return _np(out[0][0, 0]).astype(float)

def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na and nb else np.nan

def shuffle_at(seq, S, rng, span=30):
    w = list(seq[S:S + span])
    for _ in range(10):
        rng.shuffle(w)
        if "".join(w) != seq[S:S + span]:
            break
    return seq[:S] + "".join(w) + seq[S + span:]


# ---------------------------------------------------------------- 抽样
def sample_reads(dname, n, rng):
    files = sorted(glob.glob(str(BASE / dname / "data[ac][0-9]*" / "*.fasta")))
    rng.shuffle(files)
    reads = []
    for fp in files[:8]:
        for i, rec in enumerate(SeqIO.parse(fp, "fasta")):
            s = str(rec.seq).upper()
            if len(s) >= 120 and set(s) <= set("ACGT"):
                reads.append(s)
            if i > 3000:
                break
        if len(reads) >= n * 20:
            break
    rng.shuffle(reads)
    return reads[:n]


def main():
    log(f"[load] 主流程脚本: {EXTRACT}")
    mod = load_extractor()
    rng = random.Random(SEED)
    rows, prof = [], []
    for c, d in COHORTS.items():
        reads = sample_reads(d, N_READS, rng)
        log(f"===== {c}: {len(reads)} 条读段 =====")
        for r_i, s in enumerate(reads):
            pre = "".join(rng.choice("ACGT") for _ in range(PREFIX))
            w1 = select_windows(mod, s)
            w2 = select_windows(mod, s[PREFIX:])
            w3 = select_windows(mod, pre + s)
            if not (w1 and w2 and w3):
                continue
            rows.append(dict(cohort=c, read_len=len(s),
                             e1_top_start=w1[0][0], e1_all_starts=";".join(str(x[0]) for x in w1),
                             e2_top_start=w2[0][0],
                             e3_top_start=w3[0][0], e3_all_starts=";".join(str(x[0]) for x in w3)))
            # E4：CLS 敏感度曲线（原始 / 前接随机前缀）
            for tag, seq in [("orig", s), ("prefixed", pre + s)]:
                c0 = cls_vec(mod, seq)
                for off in OFFSETS:
                    if off + 30 > len(seq):
                        continue
                    prof.append(dict(cohort=c, variant=tag, offset=off,
                                     shift=1 - cos(c0, cls_vec(mod, shuffle_at(seq, off, rng)))))
            if (r_i + 1) % 50 == 0:
                log(f"   {c}: {r_i + 1}/{len(reads)}")

    R = pd.DataFrame(rows); R.to_csv(OUT / "per_read.csv", index=False)
    P = pd.DataFrame(prof); P.to_csv(OUT / "E4_profile_raw.csv", index=False)

    log("\n================ E1–E3：最高注意力窗口的起点 ================")
    srows = []
    for c, g in R.groupby("cohort"):
        e3_all = np.concatenate([np.array(x.split(";"), int) for x in g["e3_all_starts"]])
        srows.append(dict(
            cohort=c, n=len(g),
            E1_top_at_start=round(100 * float((g.e1_top_start < 5).mean()), 1),
            E2_top_at_start=round(100 * float((g.e2_top_start < 5).mean()), 1),
            E3_top_in_random_prefix=round(100 * float((g.e3_top_start < PREFIX - 10).mean()), 1),
            E3_top_at_original_start=round(100 * float(((g.e3_top_start - PREFIX).abs() <= 5).mean()), 1),
            E3_all_windows_in_prefix=round(100 * float((e3_all < PREFIX - 10).mean()), 1)))
    S = pd.DataFrame(srows); S.to_csv(OUT / "summary.csv", index=False)
    log(S.to_string(index=False))
    log("   列含义（%）：E1 原始读段最高窗在起点；E2 去前 40 nt 后最高窗仍在起点；")
    log("               E3 前接随机 40 nt 后最高窗落在随机前缀内 / 落在原起点(40±5)；以及全部保留窗口落在前缀内的比例")

    log("\n================ E4：在不同起点 shuffle 30 nt 的 CLS 偏移（中位数） ================")
    E4 = P.pivot_table(index=["cohort", "variant"], columns="offset", values="shift", aggfunc="median").round(3)
    E4.to_csv(OUT / "E4_profile.csv")
    log(E4.to_string())

    log("\n================ 判读 ================")
    for _, r in S.iterrows():
        if r.E3_top_in_random_prefix >= 50 and r.E2_top_at_start >= 50:
            v = "【位置】主导：随机前缀也被选为最高窗口，窗口选择跟随读段起点而非序列内容"
        elif r.E3_top_at_original_start >= 50:
            v = "【内容】主导：窗口跟随原起点处的序列移动"
        else:
            v = "混合：位置与内容均有作用"
        log(f"   {r.cohort}: {v}")
    if len(E4):
        o = E4.reindex(columns=[0, 60]).dropna()
        for idx, r in o.iterrows():
            ratio = r[0] / r[60] if r[60] > 0 else float("inf")
            log(f"   E4 {idx}: 起点 0 处偏移 {r[0]:.3f}，起点 60 处偏移 {r[60]:.3f}，比值 {ratio:.1f}")
        log("   若 prefixed 读段在起点 0（随机序列）的偏移同样远大于其他位置 → CLS 对读段起点天然敏感，")
        log("   06a 的忠实性对比（高窗 100% 在起点 vs 随机窗不在起点）不能证明注意力忠实。")
    log(f"\n[DONE] {OUT}")


if __name__ == "__main__":
    main()
