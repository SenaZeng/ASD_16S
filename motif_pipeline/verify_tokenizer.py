#!/usr/bin/env python
"""
verify_tokenizer.py
-------------------
Decide EMPIRICALLY whether the model you actually ran uses:
    - BPE           -> DNABERT-2   (variable-length subword tokens)
    - fixed k-mer   -> DNABERT v1  (fixed 3-/4-/5-/6-mer tokens)

Vocab size is NOT decisive (6-mer vocab ~= 4101, BPE vocab ~= 4096).
The TOKEN SHAPE is what settles it.

Usage:
    python verify_tokenizer.py [MODEL_PATH_OR_NAME]

IMPORTANT: point MODEL_PATH_OR_NAME at the *local cached checkpoint you
actually loaded a year ago* (the exact string your runC_*.py used), NOT a
fresh Hugging Face download -- a re-download may be a different revision.
Find the string with:
    grep -n "from_pretrained" runC_*.py core/*.py
"""
import os
import sys
import json
import glob

MODEL = sys.argv[1] if len(sys.argv) > 1 else "zhihan1996/DNABERT-2-117M"
print(f"[info] inspecting: {MODEL}")

from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)

print("\n== tokenizer identity ==")
print("  class         :", type(tok).__name__,
      "  (PreTrainedTokenizerFast => usually BPE/DNABERT-2; BertTokenizer => usually k-mer/v1)")
print("  is_fast       :", getattr(tok, "is_fast", None))
print("  vocab_size    :", tok.vocab_size, "  (NOT decisive: 6-mer~=4101, BPE~=4096)")
print("  model_max_len :", getattr(tok, "model_max_length", None))

# A deliberately varied 51-nt sequence (mixed composition so BPE yields mixed lengths)
TEST = "ACGTACGTACGTTTGGCCAATTGGCCAAACGTACGTTTGGCCAAGGTTACGT"
specials = set(tok.all_special_tokens)
unk = tok.unk_token

raw = tok.tokenize(TEST)
core = [t for t in raw if t not in specials]
n_unk = sum(1 for t in raw if t == unk)

print("\n== raw tokenization (feed the RAW DNA string) ==")
print("  seq   :", TEST, f"(len={len(TEST)})")
print("  tokens:", raw[:24], "..." if len(raw) > 24 else "")
print("  #UNK  :", n_unk)


def seq2kmer(s, k):
    return " ".join(s[i:i + k] for i in range(len(s) - k + 1))


# nucleotide-only token lengths (ignore any subword markers just in case)
def clean_len(t):
    return len(t.replace("##", "").replace("\u0120", ""))


lens = sorted({clean_len(t) for t in core
               if set(t.replace("##", "").replace("\u0120", "")) <= set("ACGTNacgtn")})

verdict = "UNKNOWN -- inspect the printed tokens by eye"

if core and n_unk == 0 and len(lens) == 1 and lens[0] in (3, 4, 5, 6):
    verdict = (f"K-MER  (all tokens are fixed {lens[0]}-mers, no pre-spacing needed) "
               f"-> DNABERT v1 style")
elif core and n_unk == 0 and len(lens) >= 2:
    verdict = "BPE  (variable-length subword tokens) -> DNABERT-2"
else:
    # Raw input produced UNK/ambiguous: a v1 k-mer tokenizer expects
    # whitespace-separated k-mers, not a raw DNA string. Test that path.
    print("\n[info] raw tokenization was UNK/ambiguous; testing PRE-K-MERIZED input...")
    for k in (3, 4, 5, 6):
        kt = tok.tokenize(seq2kmer(TEST, k))
        kunk = sum(1 for t in kt if t == unk)
        print(f"  k={k}: #UNK={kunk:>3}   sample={kt[:6]}")
        if kt and kunk == 0:
            verdict = (f"K-MER  (fixed {k}-mer; REQUIRES pre-spacing via a seq2kmer step) "
                       f"-> DNABERT v1 style")
            break

print("\n>>> VERDICT:", verdict)

# ---- on-disk corroboration -------------------------------------------------
print("\n== on-disk tokenizer files (corroboration) ==")
root = MODEL if os.path.isdir(MODEL) else None

if root is not None:
    for f in ("tokenizer.json", "vocab.txt", "tokenizer_config.json", "config.json"):
        p = os.path.join(root, f)
        print(f"  {'FOUND ' if os.path.exists(p) else 'absent'}: {f}")
    tj = os.path.join(root, "tokenizer.json")
    if os.path.exists(tj):
        with open(tj) as fh:
            mtype = json.load(fh).get("model", {}).get("type")
        print("  tokenizer.json  model.type =", mtype, " (BPE => DNABERT-2)")
    cfg = os.path.join(root, "config.json")
    if os.path.exists(cfg):
        with open(cfg) as fh:
            c = json.load(fh)
        print("  config.json     model_type =", c.get("model_type"),
              "| position_embedding_type =", c.get("position_embedding_type"),
              "| auto_map =", bool(c.get("auto_map")))
else:
    print("  (MODEL is a hub name, not a local dir) scanning HF cache for DNABERT tokenizer files:")
    pats = ["~/.cache/huggingface/hub/**/tokenizer.json",
            "~/.cache/huggingface/hub/**/vocab.txt"]
    hits = []
    for p in pats:
        hits += glob.glob(os.path.expanduser(p), recursive=True)
    for h in hits:
        if any(s in h.lower() for s in ("dnabert", "dna_bert")):
            print("   ", h)
    if not hits:
        print("    (none found in default cache)")

print("\n[done] If VERDICT is BPE  -> manuscript should say 'BPE'  and keep 'DNABERT-2'.")
print("[done] If VERDICT is KMER -> manuscript 'k-mer' is correct, but rename model to 'DNABERT (v1)'.")
