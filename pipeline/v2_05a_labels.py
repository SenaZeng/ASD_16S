#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v2_05a_labels.py — V2.5a：装配并核验 ASD / CTRL 分组标签

标签来源（按可信度）
--------------------
1. dealmortifs/results/pathB_matrix_v25/y_data{2,3,4,5}.csv  ← 本脚本采用
   格式：sample_id,group（group ∈ {ASD, CTRL}）。v25 与论文当前版本对应。
2. dealmortifs/results/pathB_matrix/y_data*.csv —— 旧版，data4 与 v25 不一致，不用。
3. ASD/DATA*/A.txt（ASD）与 C.txt（CTRL）—— 源头。Data4 另有
   DATA4_Kang2017/baseline/ 下的基线版（由 00d_data4_baseline_labels.py 生成）。

必须避开的坑（取自老脚本 01_build_sample_matrix.py 注释）
----------------------------------------------------------
Data4（Kang 2017）是 MTT 纵向研究，同一受试者有多个时点。病例对照分析只能用
**基线**样本。老版本把非基线 run 以 group=NaN 写入 y，而下游 `(y=="ASD").astype(int)`
会把 NaN 当成 CTRL —— 非基线 run 被误算为对照。本脚本因此：
  · 只接受 group 严格等于 "ASD" 或 "CTRL" 的行；
  · 任何空值、NaN、其他取值一律记为「未标注」并单独报告，绝不默认归入对照。

队列对应
--------
  DATA2 → PRJNA644763   DATA3 → PRJNA687773
  DATA4 → PRJNA529598（Kang 2017）   DATA5 → PRJNA453621（Evans 2022）

用法
----
  python3 v2_05a_labels.py
输出
----
  genus/metadata.tsv       sample_id, project, cohort, group
  屏幕报告：每队列 ASD/CTRL 数、未标注数、标签与 ASV 表的交集情况
"""
import csv, os, sys
from collections import Counter, OrderedDict

WORK = "/mnt/hpc/home/liyafei/06_Sena/asd_verify/02_baseline"
YDIR = "/mnt/hpc/home/liyafei/06_Sena/dealmortifs/results/pathB_matrix_v25"
MAP = OrderedDict([
    ("data2", "PRJNA644763"),
    ("data3", "PRJNA687773"),
    ("data4", "PRJNA529598"),
    ("data5", "PRJNA453621"),
])
VALID = {"ASD", "CTRL"}


def read_y(path):
    """返回 ({sample: group}, 未标注列表)。只接受严格的 ASD/CTRL。"""
    good, bad = {}, []
    with open(path, newline="") as fh:
        rd = csv.DictReader(fh)
        cols = {c.lower().strip(): c for c in (rd.fieldnames or [])}
        sid = cols.get("sample_id") or cols.get("run") or (rd.fieldnames or [None])[0]
        grp = cols.get("group") or cols.get("label")
        if sid is None or grp is None:
            raise ValueError(f"{path}: 找不到 sample_id/group 列，实际列={rd.fieldnames}")
        for row in rd:
            s = (row.get(sid) or "").strip()
            g = (row.get(grp) or "").strip()
            if not s:
                continue
            if g in VALID:
                good[s] = g
            else:
                bad.append((s, g if g else "<空>"))
    return good, bad


def asv_samples(work, proj):
    p = os.path.join(work, "genus", f"{proj}_genus_count.tsv")
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        return fh.readline().rstrip("\n").split("\t")[1:]


def main():
    work = sys.argv[1] if len(sys.argv) > 1 else WORK
    rows = []
    print(f"标签目录：{YDIR}\n")
    print(f"{'队列':<8}{'项目':<14}{'ASD':>5}{'CTRL':>6}{'未标注':>8}{'ASV表样本':>10}"
          f"{'两者交集':>10}{'仅标签有':>10}{'仅ASV有':>10}")
    print("-" * 92)
    total_bad = []

    for cohort, proj in MAP.items():
        y = os.path.join(YDIR, f"y_{cohort}.csv")
        if not os.path.exists(y):
            print(f"{cohort:<8}{proj:<14}  找不到 {y}")
            continue
        lab, bad = read_y(y)
        total_bad += [(cohort, s, g) for s, g in bad]

        asv = asv_samples(work, proj)
        if asv is None:
            inter = only_lab = only_asv = n_asv = -1
        else:
            sa, sl = set(asv), set(lab)
            inter, only_lab, only_asv, n_asv = len(sa & sl), len(sl - sa), len(sa - sl), len(sa)

        c = Counter(lab.values())
        print(f"{cohort:<8}{proj:<14}{c['ASD']:>5}{c['CTRL']:>6}{len(bad):>8}"
              f"{n_asv:>10}{inter:>10}{only_lab:>10}{only_asv:>10}")

        for s, g in lab.items():
            if asv is None or s in set(asv):
                rows.append((s, proj, cohort, g))

    out = os.path.join(work, "genus", "metadata.tsv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        fh.write("sample_id\tproject\tcohort\tgroup\n")
        for r in sorted(rows, key=lambda x: (x[1], x[3], x[0])):
            fh.write("\t".join(r) + "\n")

    print("-" * 92)
    cc = Counter(r[3] for r in rows)
    print(f"写入 {out}：{len(rows)} 个样本（ASD {cc['ASD']}，CTRL {cc['CTRL']}）")

    if total_bad:
        print(f"\n【注意】共 {len(total_bad)} 行 group 取值非 ASD/CTRL，已全部排除，未默认归入对照：")
        for cohort, s, g in total_bad[:20]:
            print(f"    {cohort}  {s}  group={g}")
        if len(total_bad) > 20:
            print(f"    …另有 {len(total_bad)-20} 行")
        print("    若这些是 Data4 的非基线时点样本，排除是正确的；否则需回查来源。")
    else:
        print("\n所有行的 group 取值均为 ASD 或 CTRL，无需排除。")

    print("\n核对要点：")
    print("  · 『仅ASV有』应为 0 —— 不为 0 说明有样本测了序却没有标签，不能进差异分析。")
    print("  · 『仅标签有』不为 0 说明标签里有样本未进入 ASV 表（下载或质控阶段丢失）。")


if __name__ == "__main__":
    main()
