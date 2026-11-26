#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v2_05k_metadata_audit.py — 盘点四队列的 SRA 元数据：批次字段与协变量

两个目的
--------
1. **批次字段**：PRJNA453621 的分组与 run 编号完全分离（重叠 0.0%，p=2.11e-48），
   但 run 编号只是提交批次的【代理指标】。若 SraRunTable 含 ReleaseDate /
   LoadDate / Instrument / LibraryName，就能把"代理推断"升级为"已确认批次差异"，
   或予以否定。这决定稿件 Results 4 能否直接指出 Dan 2020 已发表结果的问题。

2. **协变量**：genus/metadata.tsv 仅含 sample_id / project / cohort / group，
   没有任何协变量。项目原则第 6 条要求处理饮食、胃肠症状（尤其便秘）、年龄、
   性别、对照类型、用药、地域。本脚本盘点这些在各队列中实际可得多少。

为什么不按目录名判定队列
------------------------
已发现旧目录名与实际队列【不一致】：
    DATA3_Son2015   实际为 PRJNA687773（Huang 2021）
    DATA5_Evans2022 实际为 PRJNA453621（Dan 2020）
见 claude/四个队列来源核查.md。因此本脚本【不信目录名】，而是读每个表的 Run
列，与 metadata.tsv 的 sample_id 取交集来判定归属。

用法：python3 v2_05k_metadata_audit.py
"""
import argparse, csv, glob, os, re, sys
from collections import Counter, defaultdict
import numpy as np
from scipy import stats

print = __import__("functools").partial(print, flush=True)
ROOT = "/mnt/hpc/home/liyafei/06_Sena"
META = "/mnt/hpc/home/liyafei/06_Sena/asd_verify/02_baseline/genus/metadata.tsv"

RUN_KEYS = ["run", "run_accession", "accession", "sra_run"]
BATCH_KEYS = ["releasedate", "release_date", "loaddate", "load_date", "create_date",
              "instrument", "model", "platform", "libraryname", "library_name",
              "libraryselection", "librarylayout", "centername", "center_name",
              "submission", "srastudy", "experiment", "avglength", "insertsize",
              "collection_date", "sequencing_run", "run_date"]
COVAR_KEYS = {
    "年龄": ["age", "host_age", "age_years", "ageatcollection"],
    "性别": ["sex", "gender", "host_sex"],
    "地域": ["geo_loc_name", "geographic_location", "country", "region"],
    "表型/诊断": ["host_disease", "host_phenotype", "disease", "diagnosis",
                 "disease_state", "phenotype", "group", "subject_status"],
    "胃肠症状": ["gi", "gsrs", "constipation", "stool", "bristol", "gi_symptom"],
    "用药": ["medication", "antibiotic", "drug", "treatment", "probiotic"],
    "饮食": ["diet", "feeding", "breastfed", "food"],
    "对照类型": ["sibling", "relationship", "family", "related"],
    "BMI/体格": ["bmi", "weight", "height"],
    "采样": ["isolation_source", "sample_type", "body_site", "env_medium"],
}


def norm(s):
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


# 键名也必须规范化，否则 geo_loc_name / host_age / release_date 这类带下划线的
# 键永远匹配不上已规范化的列名（geolocname / hostage / releasedate）。
BATCH_N = [norm(k) for k in BATCH_KEYS]
COVAR_N = {lab: [norm(k) for k in ks] for lab, ks in COVAR_KEYS.items()}


def load_meta():
    g, proj = {}, {}
    with open(META) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            g[r["sample_id"]] = r["group"]; proj[r["sample_id"]] = r["project"]
    return g, proj


def read_table(path):
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            with open(path, newline="", encoding=enc, errors="strict") as fh:
                sn = csv.Sniffer()
                head = fh.read(8192); fh.seek(0)
                try:
                    dial = sn.sniff(head, delimiters=",\t;")
                except Exception:
                    dial = csv.excel
                rows = list(csv.DictReader(fh, dialect=dial))
            if rows and rows[0]:
                return rows, enc
        except UnicodeDecodeError:
            continue
        except Exception:
            continue
    return None, None


def find_run_col(cols):
    nm = {norm(c): c for c in cols}
    for k in RUN_KEYS:
        if k in nm: return nm[k]
    for c in cols:
        if norm(c).startswith("run"): return c
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    a = ap.parse_args()
    grp, proj = load_meta()
    samp_by_proj = defaultdict(set)
    for s, p in proj.items(): samp_by_proj[p].add(s)
    print("metadata.tsv：")
    for p in sorted(samp_by_proj):
        c = Counter(grp[s] for s in samp_by_proj[p])
        print(f"  {p}: {len(samp_by_proj[p])} 例　{dict(c)}")
    print()

    pats = ["**/SraRunTable*.csv", "**/*runinfo*.csv", "**/*RunInfo*.csv",
            "**/*SraRunTable*.txt", "**/*biosample*.xml"]
    files = []
    for pt in pats:
        files += glob.glob(os.path.join(a.root, pt), recursive=True)
    files = sorted({f for f in files if "ipynb_checkpoints" not in f})
    print(f"找到候选元数据文件 {len(files)} 个\n")

    assigned = defaultdict(list)
    print("=" * 78)
    print("一　文件与队列的归属（按 Run 列与 metadata.tsv 取交集，不信目录名）")
    print("=" * 78)
    for f in files:
        if f.endswith(".xml"):
            print(f"  {os.path.relpath(f, a.root)}\n      XML，跳过自动解析")
            continue
        rows, enc = read_table(f)
        if not rows:
            print(f"  {os.path.relpath(f, a.root)}\n      无法解析，跳过"); continue
        rc = find_run_col(rows[0].keys())
        if rc is None:
            print(f"  {os.path.relpath(f, a.root)}\n      未找到 Run 列，列名：{list(rows[0].keys())[:8]}")
            continue
        runs = {(r.get(rc) or "").strip() for r in rows}
        hits = {p: len(runs & samp_by_proj[p]) for p in samp_by_proj}
        best = max(hits, key=hits.get)
        print(f"  {os.path.relpath(f, a.root)}")
        print(f"      {len(rows)} 行，Run 列='{rc}'，编码={enc}")
        if hits[best] == 0:
            print(f"      与四队列无交集（可能属其他队列）")
            continue
        cov = hits[best] / len(samp_by_proj[best]) * 100
        print(f"      → {best}：命中 {hits[best]}/{len(samp_by_proj[best])} 例（{cov:.0f}%）"
              + (f"　其他：{ {k:v for k,v in hits.items() if v and k!=best} }" if
                 sum(1 for v in hits.values() if v) > 1 else ""))
        assigned[best].append((f, rows, rc))
    print()

    print("=" * 78)
    print("二　协变量可得性")
    print("=" * 78)
    for p in sorted(samp_by_proj):
        if p not in assigned:
            print(f"  {p}: 无元数据表　—— 协变量全部不可得"); continue
        f, rows, rc = max(assigned[p], key=lambda t: len(t[1][0]))
        nm = {norm(c): c for c in rows[0].keys()}
        print(f"  {p}　（{os.path.basename(f)}，{len(rows[0])} 列）")
        for label, keys in COVAR_N.items():
            got = []
            for c_norm, c_real in nm.items():
                if any(k in c_norm for k in keys):
                    vals = {(r.get(c_real) or "").strip() for r in rows}
                    vals.discard("")
                    uniq = len(vals)
                    if uniq <= 1:
                        got.append(f"{c_real}(恒定)"); continue
                    got.append(f"{c_real}({uniq}个取值)")
            print(f"      {label:<8}{'、'.join(got) if got else '—'}")
        print()

    print("=" * 78)
    print("三　批次字段 vs 分组（重点：PRJNA453621）")
    print("=" * 78)
    for p in sorted(samp_by_proj):
        if p not in assigned:
            print(f"  {p}: 无元数据表，无法检验批次\n"); continue
        f, rows, rc = max(assigned[p], key=lambda t: len(t[1][0]))
        byrun = {(r.get(rc) or "").strip(): r for r in rows}
        ids = [s for s in samp_by_proj[p] if s in byrun]
        if len(ids) < 10:
            print(f"  {p}: 可匹配样本仅 {len(ids)} 例，跳过\n"); continue
        g = np.array([grp[s] for s in ids])
        ia, ic = np.where(g == "ASD")[0], np.where(g == "CTRL")[0]
        nm = {norm(c): c for c in rows[0].keys()}
        print(f"  {p}　可匹配 {len(ids)} 例（ASD {len(ia)} / CTRL {len(ic)}）"
              f"　表：{os.path.basename(f)}")
        found = False
        for c_norm, c_real in nm.items():
            if not any(k in c_norm for k in BATCH_N): continue
            vals = [(byrun[s].get(c_real) or "").strip() for s in ids]
            uniq = sorted({v for v in vals if v})
            if len(uniq) <= 1:
                continue
            found = True
            va = Counter(vals[i] for i in ia); vc = Counter(vals[i] for i in ic)
            if len(uniq) <= 6:
                tab = [[va.get(u, 0) for u in uniq], [vc.get(u, 0) for u in uniq]]
                try:
                    chi = stats.chi2_contingency(np.array(tab))[1] if min(
                        map(min, tab)) >= 0 and np.array(tab).sum() > 0 else float("nan")
                except Exception:
                    chi = float("nan")
                detail = "　".join(f"{u}: ASD {va.get(u,0)}/CTRL {vc.get(u,0)}" for u in uniq)
                flag = "⚠ 与分组相关" if (chi == chi and chi < 0.05) else ""
                print(f"      {c_real:<18}{len(uniq)} 个取值　χ² p={chi:.3g} {flag}")
                print(f"          {detail}")
            else:
                # 多取值：按排序位次作数值检验（适用于日期、accession、长度）
                order = {u: k for k, u in enumerate(uniq)}
                x = np.array([order[v] for v in vals if v], float)
                gg = np.array([g[i] for i, v in enumerate(vals) if v])
                xa, xc = x[gg == "ASD"], x[gg == "CTRL"]
                if len(xa) < 3 or len(xc) < 3: continue
                pv = float(stats.mannwhitneyu(xa, xc, alternative="two-sided").pvalue)
                r = stats.rankdata(np.concatenate([xa, xc]))
                d = 2.0*(r[:len(xa)].sum()-len(xa)*(len(xa)+1)/2.0)/(len(xa)*len(xc))-1.0
                lo_a, hi_a = xa.min(), xa.max(); lo_c, hi_c = xc.min(), xc.max()
                ov = max(0.0, min(hi_a, hi_c) - max(lo_a, lo_c)) / max(
                    1e-9, max(hi_a, hi_c) - min(lo_a, lo_c))
                flag = "⚠ 完全分离" if ov <= 0.001 else ("⚠ 与分组相关" if pv < 0.05 else "")
                print(f"      {c_real:<18}{len(uniq)} 个取值　delta={d:+.3f}"
                      f" p={pv:.3g} 区段重叠={ov*100:.1f}% {flag}")
                print(f"          ASD 范围 [{uniq[int(lo_a)]} … {uniq[int(hi_a)]}]")
                print(f"          CTRL范围 [{uniq[int(lo_c)]} … {uniq[int(hi_c)]}]")
        if not found:
            print("      无可变的批次字段（全部恒定或缺失）")
        print()

    print("判读：")
    print("  第三节若 453621 的 ReleaseDate / LoadDate / Instrument 之一与分组完全分离")
    print("     → 批次差异【已确认】，Results 4 可直接写明，并指出该限制同样适用于")
    print("        Dan 2020 已发表的属级结果。")
    print("  若这些字段恒定或与分组无关 → 只能写『run 编号为提交批次的代理指标』，")
    print("     不可写『已确认分批测序』。")
    print("  第二节决定 Discussion 混杂段能写到什么程度；缺失的协变量须如实列为局限。")


if __name__ == "__main__":
    main()
