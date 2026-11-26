#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
00d_data4_baseline_labels.py  —  Data4 (PRJNA529598, Kang MTT 试验) 只保留基线样本
================================================================================
背景：PRJNA529598 是菌群移植（MTT）开放标签试验（18 周 + 约 2 年随访，484 个 BioSample），
不是独立的病例–对照队列。现有 A.txt/C.txt 把所有时间点的 run 都算作独立样本（263/179），
且 MTT 后 Bifidobacterium 上升，会直接混杂主结论。修正：每位受试者只保留 1 个
“干预前（含万古霉素预处理之前）”的粪便基线 run。

两步用法：
  1) python 00d_data4_baseline_labels.py --inspect
       (v2) 合并 runinfo + SRA 样本属性（EXPERIMENT_PACKAGE XML，自动下载并缓存），打印取值较少的列（找出 时间点 / 受试者 / 分组 / 样本类型 列）。
  2) 根据 inspect 输出填写下面【配置区】，然后：
     python 00d_data4_baseline_labels.py --build
       输出 DATA4_Kang2017/baseline/A.txt、C.txt（不覆盖原文件）+ 核对报告。

注意：不需要重跑 DNABERT-2。基线 run 的 per-sample fusion 文件已存在，只需换分组表后从 01 重跑下游。
"""
import argparse, sys
import xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd

PROV   = Path("/mnt/hpc/home/liyafei/06_Sena/dealmortifs/results/provenance")
D4_DIR = Path("/mnt/hpc/home/liyafei/06_Sena/ASD/DATA4_Kang2017")
OUT_LB = D4_DIR / "baseline"

# ========================== 配置区（--inspect 之后填写）==========================
# （已按 2026-10-08 --inspect 输出填写）
TIME_COL        = "weeks-since-experiment-start"   # 取值 0,2,3,4,6,8,10,12,14,16,18,100
BASELINE_VALUES = ["0", "0.0"]                     # 第 0 周 = 万古霉素与 MTT 之前
SUBJECT_COL     = "host_subject_id"                # 60 个 ID（含母亲、供体）
GROUP_COL       = "group"
GROUP_MAP       = {"autism": "ASD", "neurotypical": "CTRL"}   # 排除 neurotypical_mom / donor-*
SAMPLE_TYPE_COL = "collection-method"              # stool / swab
# 样本类型策略：
#   "auto"  : 若两组所有受试者都有 stool 基线 → 只用 stool；否则若都有 swab → 只用 swab；
#             都不满足 → 每人优先 stool、没有再用 swab（并在报告中列出混用情况）
#   "stool" / "swab" : 强制只用该类型（缺该类型的受试者被剔除）
SAMPLE_TYPE_MODE = "auto"
# ===============================================================================


EU = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def _http(url, data=None, tries=3):
    """简单 HTTP（GET 或 POST），带重试。"""
    import urllib.request, urllib.parse, time
    body = urllib.parse.urlencode(data).encode() if data else None
    err = None
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=body), timeout=300) as r:
                return r.read()
        except Exception as e:          # noqa
            err = e; time.sleep(2 * (k + 1))
    raise err


def fetch_sra_packages(project="PRJNA529598", batch=150):
    """v2：从 SRA 的 EXPERIMENT_PACKAGE XML 取样本属性（按 Run 对应，比 BioSample 检索可靠）。
       结果缓存为 PROV/data4_sra_pkg_XX.xml，已存在则不重复下载。"""
    import json, time
    cached = sorted(PROV.glob("data4_sra_pkg_*.xml"))
    if cached:
        return cached
    ids = json.loads(_http(f"{EU}/esearch.fcgi?db=sra&term={project}&retmax=5000&retmode=json")
                     )["esearchresult"]["idlist"]
    print(f"   SRA 条目: {len(ids)}，分 {((len(ids)-1)//batch)+1} 批下载 XML ...")
    out = []
    for i in range(0, len(ids), batch):
        p = PROV / f"data4_sra_pkg_{i//batch:02d}.xml"
        p.write_bytes(_http(f"{EU}/efetch.fcgi",
                            dict(db="sra", id=",".join(ids[i:i+batch]), retmode="xml")))
        out.append(p); time.sleep(0.4)
    return out


def parse_sra_packages(paths) -> pd.DataFrame:
    rows = []
    for p in paths:
        root = ET.parse(p).getroot()
        for pkg in root.iter("EXPERIMENT_PACKAGE"):
            attrs = {}
            samp = pkg.find("SAMPLE")
            if samp is not None:
                attrs["sample_acc"] = samp.get("accession")
                attrs["sample_alias"] = samp.get("alias")
                attrs["sample_title"] = samp.findtext("TITLE")
                for sa in samp.iter("SAMPLE_ATTRIBUTE"):
                    k = (sa.findtext("TAG") or "").strip()
                    if k:
                        attrs[k] = (sa.findtext("VALUE") or "").strip()
            exp = pkg.find("EXPERIMENT")
            if exp is not None:
                attrs["exp_title"] = exp.findtext("TITLE")
                attrs["library_name"] = exp.findtext(".//LIBRARY_NAME")
            for run in pkg.iter("RUN"):
                r = dict(attrs); r["Run"] = run.get("accession"); rows.append(r)
    return pd.DataFrame(rows)


def load_merged() -> pd.DataFrame:
    ri = pd.read_csv(PROV / "data4_runinfo.csv")
    ri = ri[ri["Run"].astype(str).str.startswith(("SRR", "ERR", "DRR"))]
    attrs = parse_sra_packages(fetch_sra_packages())
    if attrs.empty:
        sys.exit("[ERROR] 未取到任何 SRA 样本属性；请改用 Run Selector 手动下载 SraRunTable.txt。")
    keep_ri = [c for c in ["Run", "BioSample", "SampleName", "spots", "avgLength",
                           "LibraryLayout", "ReleaseDate"] if c in ri.columns]
    m = ri[keep_ri].merge(attrs, on="Run", how="left")
    print(f"   runinfo {len(ri)} runs；带属性的 run: {m['sample_acc'].notna().sum()}")
    m.to_csv(PROV / "data4_metadata_merged.csv", index=False)
    return m


def inspect(m: pd.DataFrame):
    print(f"合并后: {len(m)} runs × {m.shape[1]} 列；已写出 data4_metadata_merged.csv\n")
    skip = {"Run", "BioSample", "Experiment", "Sample", "SRAStudy", "download_path"}
    many = []
    for c in m.columns:
        if c in skip:
            continue
        nu = m[c].nunique(dropna=True)
        if 1 < nu <= 60:
            vc = m[c].value_counts(dropna=False).head(25)
            print(f"--- {c}  (唯一值 {nu})")
            print("    " + "; ".join(f"{k}={v}" for k, v in vc.items()))
        elif nu > 60:
            many.append(f"{c}({nu}; 例: {m[c].dropna().astype(str).iloc[0][:40]})")
    if many:
        print("\n[取值较多的列] " + " | ".join(many))
    print("\n请据此在【配置区】填写 TIME_COL / BASELINE_VALUES / SUBJECT_COL / GROUP_COL / GROUP_MAP"
          "（必要时 SAMPLE_TYPE_COL），再运行 --build。")


def _read_ac(name):
    for cand in [D4_DIR / name, D4_DIR / "data-example" / name, D4_DIR / "过程文件" / name]:
        if cand.exists():
            return {l.split()[0].split(".")[0] for l in cand.read_text().splitlines() if l.strip()}
    return set()


def build(m: pd.DataFrame):
    if not (TIME_COL and BASELINE_VALUES and SUBJECT_COL and GROUP_COL and GROUP_MAP):
        sys.exit("[ERROR] 配置区未填完整，请先 --inspect 再填写。")
    d = m.copy()
    d = d[d[TIME_COL].astype(str).isin([str(v) for v in BASELINE_VALUES])]
    d["group"] = d[GROUP_COL].map(GROUP_MAP)
    print("---- 第 0 周 run 的组别 × 样本类型（含未纳入组）----")
    print(pd.crosstab(d[GROUP_COL], d[SAMPLE_TYPE_COL] if SAMPLE_TYPE_COL else "all").to_string())
    d = d.dropna(subset=["group"])
    d["spots"] = pd.to_numeric(d.get("spots"), errors="coerce")

    # 全部 ASD/NT 受试者（任意时间点）→ 用于报告“谁没有基线”
    all_subj = m.assign(group=m[GROUP_COL].map(GROUP_MAP)).dropna(subset=["group"])
    all_subj = all_subj.groupby(SUBJECT_COL)["group"].first()

    # 样本类型策略
    if SAMPLE_TYPE_COL:
        cov = (d.groupby([SUBJECT_COL, SAMPLE_TYPE_COL]).size().unstack(fill_value=0) > 0)
        cov = cov.reindex(all_subj.index, fill_value=False)
        print("---- 每组受试者中、第 0 周有该类型样本的人数 ----")
        print(cov.groupby(all_subj).sum().assign(总人数=all_subj.value_counts()).to_string())
        mode = SAMPLE_TYPE_MODE
        if mode == "auto":
            if "stool" in cov and cov["stool"].all():
                mode = "stool"
            elif "swab" in cov and cov["swab"].all():
                mode = "swab"
            else:
                mode = "prefer_stool"
        print(f"→ 样本类型策略: {mode}")
        if mode in ("stool", "swab"):
            d = d[d[SAMPLE_TYPE_COL] == mode]
        else:
            d["_pref"] = (d[SAMPLE_TYPE_COL] != "stool").astype(int)   # stool 优先
            d = d.sort_values(["_pref", "spots"], ascending=[True, False])
    # 每位受试者只留 1 个 run（同类型多个时取测序量最大者）
    if "_pref" not in d:
        d = d.sort_values("spots", ascending=False)
    d = d.drop_duplicates(SUBJECT_COL, keep="first")
    if SAMPLE_TYPE_COL:
        print("---- 最终入选：组别 × 样本类型 ----")
        print(pd.crosstab(d["group"], d[SAMPLE_TYPE_COL]).to_string())
    no_base = sorted(set(all_subj.index) - set(d[SUBJECT_COL]))
    if no_base:
        print(f"[注意] {len(no_base)} 名受试者无可用基线样本，被剔除: "
              + ", ".join(f"{s}({all_subj[s]})" for s in no_base))

    # 与现有 A/C 及 per-sample 结果文件核对
    old_a, old_c = _read_ac("A.txt"), _read_ac("C.txt")
    have = {p.name.split("_")[0] for r in ("resultA", "resultC")
            for p in (D4_DIR / r).glob("*_sample_top600_fusion.txt")}
    d["in_old_A"] = d["Run"].isin(old_a)
    d["in_old_C"] = d["Run"].isin(old_c)
    d["has_fusion_file"] = d["Run"].isin(have)
    conflict = d[((d.group == "ASD") & d.in_old_C) | ((d.group == "CTRL") & d.in_old_A)]
    missing = d[~d.has_fusion_file]

    OUT_LB.mkdir(exist_ok=True)
    (OUT_LB / "A.txt").write_text("\n".join(d.loc[d.group == "ASD", "Run"]) + "\n")
    (OUT_LB / "C.txt").write_text("\n".join(d.loc[d.group == "CTRL", "Run"]) + "\n")
    d.to_csv(PROV / "data4_baseline_selected.csv", index=False)

    print("================ Data4 基线筛选结果 ================")
    print(f"原 A/C: ASD={len(old_a)}  CTRL={len(old_c)}  (按 run 计)")
    print(f"新 基线: ASD={int((d.group=='ASD').sum())}  CTRL={int((d.group=='CTRL').sum())}  (按受试者计)")
    print(f"分组与旧 A/C 冲突: {len(conflict)}   缺 per-sample fusion 文件: {len(missing)}")
    if len(conflict):
        print("   冲突示例:", conflict[["Run", SUBJECT_COL, GROUP_COL]].head().to_string(index=False))
    if len(missing):
        print("   缺文件示例:", list(missing["Run"].head(8)), "→ 这些 run 需补跑 DNABERT-2，或从分析中剔除")
    print(f"[OK] 写出 {OUT_LB/'A.txt'} / {OUT_LB/'C.txt'} ；明细 {PROV/'data4_baseline_selected.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--inspect", action="store_true")
    g.add_argument("--build", action="store_true")
    a = ap.parse_args()
    merged = load_merged()
    inspect(merged) if a.inspect else build(merged)
