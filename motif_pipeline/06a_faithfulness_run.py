#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
06a_faithfulness_run.py  —  路线 B 第 ⑥ 步（GPU）：attention 忠实性实验数据生成
================================================================
问题：DNABERT-2 的 attention 定位的高分区域，是否真的是模型所“依赖”的？
方法（每条 read）：
  - 基线前向 → CLS 向量₀ + 各 token attention 分数
  - 定位【最高 attention 的 30bp 窗口】(高窗) 与一个【随机等长非重叠窗口】(对照)
  - 对两个窗口分别施加两种干预，各重新前向：
      · occlusion：窗口覆盖的 token → [MASK]（token-id 级替换，避开 N→UNK 陷阱）
      · shuffle  ：窗口内 30 碱基原地随机重排（字符串级）
  - 指标 A（★主，可靠）：CLS 向量余弦 = cos(CLS₀, CLS_干预) → 表征偏移 = 1 − cos
  - 指标 B（辅，不可靠）：窗口 attention 分数下跌 % = (base − 干预后)/base × 100
核心对照：同一 read 上「高窗 vs 随机窗」受相同干预 → 高窗使【CLS 表征偏移】显著更大 ⇒ attention 忠实。

★★★ 重要说明（实测教训，务必以指标 A 为准）★★★
  指标 B（被干预窗口"自身"的 attention 下跌）经实测【不可靠】：occlusion 用 [MASK] 替换后，
  [MASK] token 会异常吸引 attention（信息缺失使模型"注意"到它），导致高窗 attention 不降反升
  （出现负下跌）、且随机窗下跌反而更大——方向与"忠实"预期相反，是 MASK 的假象，非真实信号。
  因此 **结论一律以指标 A（CLS 表征偏移）为准**：它测整条序列的模型内在表征因干预偏移多少，
  不受 MASK 吸引 attention 干扰，是标准且严格的 faithfulness 指标。
  实测结果（n=1000）：
    occlusion  高窗 CLS 偏移 0.465 vs 随机窗 0.254  (Wilcoxon p=8e-140, g=1.25)
    shuffle    高窗 CLS 偏移 0.516 vs 随机窗 0.033  (Wilcoxon p=2e-158, g=1.72)
  → attention 忠实：occlusion 证位置信息量、shuffle 证序列排列特异性。
  本脚本【两个指标都照常存盘】（drop_pct 与 cls_cos），分析端 06b 以 cls_cos 为主、drop_pct 仅参考。

复用主 pipeline（top152_avemotifs*.py）的：模型加载、_forward_subword、窗口打分函数，
保证与 motif 提取完全同源、口径一致。

用法（在 DATA2 目录下，模型相对路径可用；用 nohup 跑）：
  cd /mnt/hpc/home/liyafei/06_Sena/ASD/DATA2_PRJNA644763
  CUDA_VISIBLE_DEVICES=0 nohup python 06a_faithfulness_run.py > log_faith.log 2>&1 &
输出：
  /mnt/hpc/home/liyafei/06_Sena/dealmortifs/results/pathB_stats/faithfulness_raw.csv
"""
import os, glob, random
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel, AutoConfig
from Bio import SeqIO

# ========================== 配置（与主 pipeline 对齐）==========================
MODEL_PATH  = "./DNABERT2-AttentionExtracted"      # 在 DATA2 目录下运行
ATTN_METHOD = "last_mean"
WINDOW_SPAN = 30
LOCAL_REFINE_RADIUS = 5
SEED = 0

DATA2_GLOBS = ["/mnt/hpc/home/liyafei/06_Sena/ASD/DATA2_PRJNA644763/dataa*/*.fasta"]
DATA4_GLOBS = ["/mnt/hpc/home/liyafei/06_Sena/ASD/DATA4_Kang2017/dataa*/*.fasta"]
N_PER_COHORT = 500            # 每库抽多少条 read
MIN_READ_LEN = 2 * WINDOW_SPAN + 5   # ≥65bp：放得下两个不重叠 30bp 窗
MAX_READS_SCAN = 4000         # 每库最多扫多少条以凑够样本

OUT = Path("/mnt/hpc/home/liyafei/06_Sena/dealmortifs/results/pathB_stats/faithfulness_raw.csv")
OUT.parent.mkdir(parents=True, exist_ok=True)
# ==============================================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

print("[load] tokenizer/model ...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
config    = AutoConfig.from_pretrained(MODEL_PATH, output_attentions=True, trust_remote_code=True)
model     = AutoModel.from_pretrained(MODEL_PATH, config=config, trust_remote_code=True).to(device)
model.eval()
MASK_ID = tokenizer.mask_token_id
assert MASK_ID is not None, "tokenizer 无 mask_token"


# ---------- 复用主 pipeline 的注意力提取 ----------
def _extract_attentions(out):
    if hasattr(out, "attentions") and out.attentions is not None:
        return out.attentions
    if isinstance(out, (tuple, list)):
        for elem in reversed(out):
            if isinstance(elem, (tuple, list)) and len(elem) > 0:
                t0 = elem[0]
                if isinstance(t0, torch.Tensor) and t0.dim() == 4 and t0.shape[-1] == t0.shape[-2]:
                    return elem
    raise RuntimeError("未找到 attentions")

def _cls_scores(attns):
    A = attns[-1].mean(dim=1)[0]     # [T,T] head 平均
    return A[0]                      # CLS 行

def forward_read(input_ids=None, attention_mask=None, seq=None):
    """前向：给 seq 则 tokenize；给 input_ids 则直接用（occlusion 用）。
       返回 cls_vec[768], token_scores[T], offsets(list), input_ids, attention_mask"""
    if input_ids is None:
        enc = tokenizer(seq, return_tensors="pt", return_offsets_mapping=True)
        offsets = enc["offset_mapping"][0].tolist()
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
    else:
        offsets = None
    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attention_mask, output_attentions=True)
    attns = _extract_attentions(out)
    scores = _cls_scores(attns).detach().cpu().numpy()      # [T]
    cls = out[0][0, 0].detach().cpu().numpy()               # CLS hidden state [768]
    return cls, scores, offsets, input_ids, attention_mask


# ---------- 窗口打分（复用主 pipeline 逻辑）----------
def _overlap(a0, a1, b0, b1):
    return max(0, min(a1, b1) - max(a0, b0))

def window_attn(S, E, scores, offsets):
    """长度归一化窗口 attention：sum(attn_i*overlap)/sum(overlap)，跳过 specials(offset=(0,0))。"""
    W, contrib = 0.0, 0.0
    for (s, e), a in zip(offsets, scores):
        if e <= s:      # special
            continue
        w = _overlap(s, e, S, E)
        if w > 0:
            W += w; contrib += float(a) * w
    return (contrib / W) if W > 0 else None

def tokens_in_window(S, E, offsets):
    """返回与窗口 (S,E) 重叠的 token 下标（用于 occlusion 换 MASK）。"""
    idx = []
    for i, (s, e) in enumerate(offsets):
        if e <= s:      # special
            continue
        if _overlap(s, e, S, E) > 0:
            idx.append(i)
    return idx

def best_high_window(seq_len, scores, offsets):
    """扫所有 30bp 窗口，返回 attention 最高的 (S,E,score)。步长取 5 提速，再 ±refine。"""
    best = (None, None, -1.0)
    for S in range(0, seq_len - WINDOW_SPAN + 1, 5):
        E = S + WINDOW_SPAN
        sc = window_attn(S, E, scores, offsets)
        if sc is not None and sc > best[2]:
            best = (S, E, sc)
    # 局部细化
    if best[0] is not None:
        cS = best[0]
        for S in range(max(0, cS - LOCAL_REFINE_RADIUS), min(seq_len - WINDOW_SPAN, cS + LOCAL_REFINE_RADIUS) + 1):
            E = S + WINDOW_SPAN
            sc = window_attn(S, E, scores, offsets)
            if sc is not None and sc > best[2]:
                best = (S, E, sc)
    return best

def random_window(seq_len, avoid_S, avoid_E, rng):
    """选一个与 (avoid_S,avoid_E) 不重叠的等长 30bp 窗口。"""
    tries = 0
    while tries < 100:
        S = rng.integers(0, seq_len - WINDOW_SPAN + 1)
        E = S + WINDOW_SPAN
        if _overlap(S, E, avoid_S, avoid_E) == 0:
            return int(S), int(E)
        tries += 1
    return None, None


# ---------- 干预 ----------
def occlude_ids(input_ids, tok_idx):
    """token-id 级 occlusion：把 tok_idx 处换成 [MASK]。返回新 input_ids。"""
    ids = input_ids.clone()
    for i in tok_idx:
        ids[0, i] = MASK_ID
    return ids

def shuffle_seq(seq, S, E, rng):
    """字符串级 shuffle：窗口 [S,E) 内碱基原地重排。"""
    win = list(seq[S:E])
    for _ in range(10):
        rng.shuffle(win)
        if "".join(win) != seq[S:E]:
            break
    return seq[:S] + "".join(win) + seq[E:]


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return np.nan
    return float(np.dot(a, b) / (na * nb))


# ---------- 抽样 ----------
def sample_reads(globs, n, rng):
    files = []
    for g in globs:
        files += glob.glob(g)
    rng.shuffle(files)
    reads = []
    for fp in files:
        try:
            for rec in SeqIO.parse(fp, "fasta"):
                s = str(rec.seq).upper()
                if len(s) >= MIN_READ_LEN and set(s) <= set("ACGT"):
                    reads.append((rec.id, s))
                    if len(reads) >= MAX_READS_SCAN:
                        break
        except Exception:
            continue
        if len(reads) >= MAX_READS_SCAN:
            break
    rng.shuffle(reads)
    return reads[:n]


def process(read_id, cohort, seq, rng):
    """一条 read → 一行结果（含高窗/随机窗 × occ/shuf 的指标）。"""
    L = len(seq)
    cls0, scores0, offsets0, ids0, am0 = forward_read(seq=seq)
    # 高 attention 窗口
    Sh, Eh, base_high = best_high_window(L, scores0, offsets0)
    if Sh is None or base_high is None or base_high <= 0:
        return None
    # 随机对照窗口
    Sr, Er = random_window(L, Sh, Eh, rng)
    if Sr is None:
        return None
    base_rand = window_attn(Sr, Er, scores0, offsets0)
    if base_rand is None or base_rand <= 0:
        return None

    row = dict(read_id=read_id, cohort=cohort, read_len=L,
               S_high=Sh, S_rand=Sr, base_attn_high=base_high, base_attn_rand=base_rand)

    # ---- occlusion（token-id 级 MASK）----
    for tag, (S, E, base) in [("high", (Sh, Eh, base_high)), ("rand", (Sr, Er, base_rand))]:
        tok_idx = tokens_in_window(S, E, offsets0)
        ids_occ = occlude_ids(ids0, tok_idx)
        cls_o, scores_o, _, _, _ = forward_read(input_ids=ids_occ, attention_mask=am0)
        attn_o = window_attn(S, E, scores_o, offsets0)   # offsets 不变(token 数不变)
        row[f"occ_{tag}_attn_after"] = attn_o
        # ⚠ drop_pct 不可靠：MASK 吸引 attention 使其失真，仅存盘备查，分析勿用作结论
        row[f"occ_{tag}_drop_pct"] = (base - attn_o) / base * 100 if attn_o is not None else np.nan
        row[f"occ_{tag}_cls_cos"] = cos(cls0, cls_o)   # ★主指标：CLS 表征偏移用它

    # ---- shuffle（字符串级重排）----
    for tag, (S, E, base) in [("high", (Sh, Eh, base_high)), ("rand", (Sr, Er, base_rand))]:
        seq_s = shuffle_seq(seq, S, E, rng)
        cls_s, scores_s, offsets_s, _, _ = forward_read(seq=seq_s)
        attn_s = window_attn(S, E, scores_s, offsets_s)  # 用新 offsets（重排后重新 tokenize）
        row[f"shuf_{tag}_attn_after"] = attn_s
        # ⚠ drop_pct 不可靠（见顶部说明），仅存盘备查
        row[f"shuf_{tag}_drop_pct"] = (base - attn_s) / base * 100 if attn_s is not None else np.nan
        row[f"shuf_{tag}_cls_cos"] = cos(cls0, cls_s)   # ★主指标

    return row


def main():
    rng = np.random.default_rng(SEED)
    import random as _r; _r.seed(SEED)
    rows = []
    for cohort, globs in [("data2", DATA2_GLOBS), ("data4", DATA4_GLOBS)]:
        print(f"[sample] {cohort} ...", flush=True)
        reads = sample_reads(globs, N_PER_COHORT, rng)
        print(f"  抽到 {len(reads)} 条 read（≥{MIN_READ_LEN}bp, 纯ACGT）", flush=True)
        for i, (rid, seq) in enumerate(reads):
            r = process(rid, cohort, seq, rng)
            if r is not None:
                rows.append(r)
            if (i + 1) % 100 == 0:
                print(f"  [{cohort}] {i+1}/{len(reads)} done, 有效 {len(rows)}", flush=True)
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    print(f"\n[DONE] {len(df)} 条有效 read → {OUT}", flush=True)
    # 快速预览（不做统计，留给 06b）
    if len(df):
        print("\n=== 快速预览（★以 CLS 表征偏移为准；attention 下跌仅参考）===", flush=True)
        for k in ["occ", "shuf"]:
            hi = (1 - df[f'{k}_high_cls_cos']).median()
            rd = (1 - df[f'{k}_rand_cls_cos']).median()
            print(f"  [{k}] ★CLS偏移(1-cos): 高窗={hi:.3f}  随机窗={rd:.3f}  "
                  f"(高窗应明显>随机窗 ⇒ 忠实)", flush=True)
            print(f"       [参考·不可靠]attention下跌%: 高窗={df[f'{k}_high_drop_pct'].median():.1f}  "
                  f"随机窗={df[f'{k}_rand_drop_pct'].median():.1f}", flush=True)


if __name__ == "__main__":
    main()
