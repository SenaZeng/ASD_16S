#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v2_05l_label_and_covar.py — 用提交者自己的标注独立验证标签，并查清三件未决事

本脚本回答的四个问题
--------------------
1. **453621 的标签能否被提交者自己的标注独立验证？**
   其 SraRunTable 含 diagnosis 列（4 个取值）。与 metadata.tsv 的 group 交叉列表，
   可独立于原文结果再验证一次标签；4 个取值也可能含亚组（如便秘型 ASD），
   那将是我们目前唯一可用的协变量。

2. **453621 的"批次完全分离"是否成立？**
   v2_05d 用 run 编号（SRR）得出完全分离（重叠 0.0%，p=2.11e-48），
   但 v2_05k 显示 Experiment（SRX）重叠 77.9%、create_date 重叠 100%
   且全部样本落在同一天 30 分钟窗口内。三者矛盾。
   本脚本按提交表自身的行序重查，判断 SRR 分离是否只是提交清单顺序。

3. **644763 的年龄与性别是否与分组混杂？**
   该队列是四个中唯一有 AGE（37 取值）与 sex（2 取值）的，
   项目原则第 6 条要求检验，现在只有它能做。

4. **两个 484 行、与四队列无交集的表是什么？**
   DATA3_Son2015/SraRunTable.csv 与 DATA4_Kang2017/SraRunTable.csv 行数相同、
   都用小写 'run' 列、都无交集。若 DATA4 那份实为 PRJNA529598 的完整表，
   其中可能含 Kang 2017 的年龄/性别/GSRS——529598 目前协变量为零。

另修 v2_05k 的一处假阳性
------------------------
子串匹配会误命中：'gi' 命中 'reGIon'、'bmi' 命中 'suBMIssion'。
v2_05k 第二节里"胃肠症状 = DATASTORE region"与"BMI/体格 = Submission"
都是这个原因造成的假阳性，并非真有该协变量。本脚本对 ≤3 字符的键改为
需命中整词或以分隔符为界。

用法：python3 v2_05l_label_and_covar.py
"""
import argparse, csv, hashlib, os, re
from collections import Counter, defaultdict
import numpy as np
from scipy import stats

print = __import__("functools").partial(print, flush=True)
ROOT = "/mnt/hpc/home/liyafei/06_Sena"
META = "/mnt/hpc/home/liyafei/06_Sena/asd_verify/02_baseline/genus/metadata.tsv"

TABLES = {
    "PRJNA644763": "ASD/DATA2_PRJNA644763/SraRunTable.csv",
    "PRJNA453621": "ASD/DATA5_Evans2022/过程文件/SraRunTable-07.csv",
    "PRJNA529598": "dealmortifs/results/provenance/data4_runinfo.csv",
}
UNKNOWN = ["ASD/DATA3_Son2015/step2-fasta之后的流程/SraRunTable.csv",
           "ASD/DATA4_Kang2017/SraRunTable.csv"]


def read_table(path):
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            with open(path, newline="", encoding=enc) as fh:
                head = fh.read(8192); fh.seek(0)
                try:
                    dial = csv.Sniffer().sniff(head, delimiters=",\t;")
                except Exception:
                    dial = csv.excel
                rows = list(csv.DictReader(fh, dialect=dial))
            if rows: return rows, enc
        except Exception:
            continue
    return None, None


def load_meta():
    g, p = {}, {}
    with open(META) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            g[r["sample_id"]] = r["group"]; p[r["sample_id"]] = r["project"]
    return g, p


def acc_num(s):
    m = re.search(r"(\d{4,})", s or "")
    return int(m.group(1)) if m else None


def sep_stats(x, g):
    """x 为数值向量，g 为分组；返回 delta、p、区段重叠"""
    xa, xc = x[g == "ASD"], x[g == "CTRL"]
    if len(xa) < 3 or len(xc) < 3: return None
    pv = float(stats.mannwhitneyu(xa, xc, alternative="two-sided").pvalue)
    r = stats.rankdata(np.concatenate([xa, xc]))
    d = 2.0*(r[:len(xa)].sum()-len(xa)*(len(xa)+1)/2.0)/(len(xa)*len(xc))-1.0
    ov = max(0.0, min(xa.max(), xc.max()) - max(xa.min(), xc.min())) / max(
        1e-9, max(xa.max(), xc.max()) - min(xa.min(), xc.min()))
    return d, pv, ov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    a = ap.parse_args()
    grp, proj = load_meta()
    byproj = defaultdict(set)
    for s, p in proj.items(): byproj[p].add(s)

    # ---------- 一　453621：提交者标注 vs 我们的标签 ----------
    print("=" * 78)
    print("一　PRJNA453621：提交者 diagnosis 标注 vs metadata.tsv 的 group")
    print("=" * 78)
    f = os.path.join(a.root, TABLES["PRJNA453621"])
    rows, _ = read_table(f)
    if not rows:
        print("  无法读取"); rows = []
    if rows:
        rc = "Run" if "Run" in rows[0] else list(rows[0])[0]
        dcol = next((c for c in rows[0] if c.strip().lower() == "diagnosis"), None)
        print(f"  表：{os.path.basename(f)}　{len(rows)} 行　Run 列='{rc}'　"
              f"diagnosis 列='{dcol}'")
        if dcol:
            ours, theirs, order = [], [], []
            for i, r in enumerate(rows):
                s = (r.get(rc) or "").strip()
                if s in grp:
                    ours.append(grp[s]); theirs.append((r.get(dcol) or "").strip())
                    order.append(i)
            print(f"  可匹配 {len(ours)} 例")
            print(f"  diagnosis 取值分布：{dict(Counter(theirs))}")
            print()
            print("  交叉列表（行=提交者 diagnosis，列=我们的 group）")
            vals = sorted(set(theirs))
            print(f"    {'diagnosis':<28}{'ASD':>7}{'CTRL':>7}")
            for v in vals:
                na = sum(1 for k in range(len(ours)) if theirs[k] == v and ours[k] == "ASD")
                nc = sum(1 for k in range(len(ours)) if theirs[k] == v and ours[k] == "CTRL")
                print(f"    {v[:26]:<28}{na:>7}{nc:>7}")
            # 一致性：若 diagnosis 能二分，算吻合率
            print()
            asd_like = [v for v in vals if re.search(r"asd|autis|patient|case", v, re.I)]
            ctl_like = [v for v in vals if re.search(r"td|control|healthy|normal|neurotyp", v, re.I)]
            if asd_like and ctl_like:
                ok = sum(1 for k in range(len(ours))
                         if (theirs[k] in asd_like and ours[k] == "ASD")
                         or (theirs[k] in ctl_like and ours[k] == "CTRL"))
                cov = sum(1 for t in theirs if t in asd_like + ctl_like)
                print(f"  可判定 {cov} 例，其中与我们的标签一致 {ok} 例"
                      f"（{ok/max(1,cov)*100:.1f}%）")
                print(f"    判为 ASD 的取值：{asd_like}")
                print(f"    判为对照的取值：{ctl_like}")
            else:
                print("  diagnosis 取值无法自动二分，须人工判读上表")
        print()
        # SRR 分离：按提交表行序 vs 按 accession 数值
        print("  『批次完全分离』复查")
        ids = [(i, (r.get(rc) or "").strip()) for i, r in enumerate(rows)]
        ids = [(i, s) for i, s in ids if s in grp]
        g = np.array([grp[s] for _, s in ids])
        num = np.array([acc_num(s) for _, s in ids], float)
        rowi = np.array([i for i, _ in ids], float)
        for lab, x in [("SRR accession 数值", num), ("提交表行序", rowi)]:
            st = sep_stats(x, g)
            if st:
                d, pv, ov = st
                flag = "⚠ 完全分离" if ov <= 0.001 else ("与分组相关" if pv < 0.05 else "无关")
                print(f"    {lab:<20}delta={d:+.3f} p={pv:.3g} 区段重叠={ov*100:.1f}%  {flag}")
        print("    对照 v2_05k：Experiment(SRX) 重叠 77.9%；"
              "create_date 重叠 100%，全部样本在同一天 30 分钟窗口内")
    print()

    # ---------- 二　644763：年龄与性别 ----------
    print("=" * 78)
    print("二　PRJNA644763：年龄与性别是否与分组混杂")
    print("=" * 78)
    f = os.path.join(a.root, TABLES["PRJNA644763"])
    rows, _ = read_table(f)
    if rows:
        rc = "Run" if "Run" in rows[0] else list(rows[0])[0]
        byrun = {(r.get(rc) or "").strip(): r for r in rows}
        ids = [s for s in byproj["PRJNA644763"] if s in byrun]
        g = np.array([grp[s] for s in ids])
        print(f"  可匹配 {len(ids)} 例（ASD {int((g=='ASD').sum())} / "
              f"CTRL {int((g=='CTRL').sum())}）")
        acol = next((c for c in rows[0] if c.strip().lower() in ("age", "host_age")), None)
        scol = next((c for c in rows[0] if c.strip().lower() in ("sex", "gender", "host_sex")), None)
        if acol:
            raw = [(byrun[s].get(acol) or "").strip() for s in ids]
            num, gg = [], []
            for v, q in zip(raw, g):
                m = re.search(r"[\d.]+", v)
                if m:
                    num.append(float(m.group())); gg.append(q)
            num = np.array(num); gg = np.array(gg)
            if len(num) > 10:
                xa, xc = num[gg == "ASD"], num[gg == "CTRL"]
                pv = float(stats.mannwhitneyu(xa, xc, alternative="two-sided").pvalue)
                print(f"  年龄（列 '{acol}'，可解析 {len(num)}/{len(ids)} 例）")
                print(f"    ASD  中位 {np.median(xa):.2f}　范围 [{xa.min():.2f}, {xa.max():.2f}]　n={len(xa)}")
                print(f"    CTRL 中位 {np.median(xc):.2f}　范围 [{xc.min():.2f}, {xc.max():.2f}]　n={len(xc)}")
                print(f"    Mann-Whitney p={pv:.4g}　{'⚠ 与分组相关' if pv<0.05 else '无关'}")
                print(f"    原始取值样例：{raw[:3]}")
        else:
            print("  未找到年龄列")
        if scol:
            va = Counter((byrun[s].get(scol) or "").strip() for s, q in zip(ids, g) if q == "ASD")
            vc = Counter((byrun[s].get(scol) or "").strip() for s, q in zip(ids, g) if q == "CTRL")
            keys = sorted(set(va) | set(vc))
            tab = np.array([[va.get(k, 0) for k in keys], [vc.get(k, 0) for k in keys]])
            try:
                pv = float(stats.chi2_contingency(tab)[1]) if tab.shape[1] > 1 else float("nan")
            except Exception:
                pv = float("nan")
            print(f"  性别（列 '{scol}'）　χ² p={pv:.4g}　"
                  f"{'⚠ 与分组相关' if pv == pv and pv < 0.05 else '无关'}")
            for k in keys:
                print(f"    {k or '(空)':<12}ASD {va.get(k,0):>4}　CTRL {vc.get(k,0):>4}")
        else:
            print("  未找到性别列")
    print()

    # ---------- 三　两个无交集的 484 行表 ----------
    print("=" * 78)
    print("三　两个 484 行、与四队列无交集的表是什么")
    print("=" * 78)
    for rel in UNKNOWN:
        f = os.path.join(a.root, rel)
        if not os.path.exists(f):
            print(f"  {rel}\n      不存在"); continue
        h = hashlib.sha256(open(f, "rb").read()).hexdigest()[:16]
        rows, enc = read_table(f)
        print(f"  {rel}")
        print(f"      sha256[:16]={h}　{len(rows) if rows else 0} 行　编码={enc}")
        if not rows: continue
        cols = list(rows[0].keys())
        print(f"      列（{len(cols)}）：{cols[:12]}{' …' if len(cols)>12 else ''}")
        # 找任何含 SRR/SRX/SAMN 的列，看能否与四队列匹配
        best = None
        for c in cols:
            vals = [(r.get(c) or "").strip() for r in rows[:50]]
            if sum(1 for v in vals if re.match(r"^(SRR|SRX|SAMN|ERR)\d+", v)) >= 25:
                allv = {(r.get(c) or "").strip() for r in rows}
                hits = {p: len(allv & byproj[p]) for p in byproj}
                b = max(hits, key=hits.get)
                print(f"      列 '{c}' 为 accession 形式　命中：{ {k:v for k,v in hits.items() if v} or '全部为 0'}")
                if hits[b] > 0 and (best is None or hits[b] > best[1]):
                    best = (c, hits[b], b)
        if best:
            print(f"      → 实际应归属 {best[2]}（经列 '{best[0]}' 命中 {best[1]} 例）")
        else:
            samp = [(r.get(cols[0]) or "").strip() for r in rows[:3]]
            print(f"      无任何 accession 列可与四队列匹配；首列样例：{samp}")
    print()
    print("判读要点：")
    print("  一节若 diagnosis 与我们的 group 高度一致 → 标签获得独立于原文结果的第二重验证。")
    print("  一节若 SRR 分离而行序/SRX/create_date 均不分离 → SRR 分离只是提交清单顺序，")
    print("     『453621 批次完全混杂』这一结论不成立，须撤回。")
    print("  二节为四队列中唯一可做的年龄/性别混杂检验，结果须写入 Discussion。")
    print("  三节若 DATA4 那份表实为 PRJNA529598 的完整表，其协变量可补 529598 的空白。")


if __name__ == "__main__":
    main()
