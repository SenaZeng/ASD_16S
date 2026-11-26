#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
00f_whitelist_audit.py  —  肠道属白名单审计：新旧名单对比 + 数据中实际出现的属归类
================================================================
解决两个已知问题：
  (1) 代码与 Methods 不一致。Methods §2.5 与 Table S3 称属级分析只用白名单内的 1,801 个 motif，
      但 02 / 02b 实际使用了全部 5,451 个高置信 motif（涉及 63 个属），未应用白名单。
  (2) 白名单用的是旧分类名。NCBI 已将部分 Bacteroides 划归 Phocaeicola、Prevotella copri 等划归
      Segatella、部分 Ruminococcus 划归 Mediterraneibacter、部分 Clostridium 划归 Enterocloster /
      Lacrimispora。旧名单因此漏掉了这些属——这正是 Prevotella 在四个队列中全部显示为缺失的原因。

本脚本【只做审计，不修改任何数据】，输出三类信息供人工确认后再决定如何应用白名单：
  A 新旧白名单差异
  B 数据中实际出现的属 → 落在新名单内 / 外，各带 motif 数与元分析判定
  C 若应用新名单，属级分析的规模变化（motif 数、属数）

用法：
  python 00f_whitelist_audit.py                      # 用默认路径
  python 00f_whitelist_audit.py --new gut_genera_v2.txt
输出：results/pathB_whitelist/{A_whitelist_diff.csv, B_genus_audit.csv, C_scale_change.csv}
"""
from pathlib import Path
import argparse
import pandas as pd

RESULTS    = Path("/mnt/hpc/home/liyafei/06_Sena/dealmortifs/results")
MATRIX_DIR = RESULTS / "pathB_matrix"
STATS_DIR  = RESULTS / "pathB_stats"
ANNOT      = MATRIX_DIR / "motif_annotation_all.csv"
OLD_WL     = Path("/mnt/hpc/home/liyafei/06_Sena/dealmortifs/gut_genera.txt")
OUT        = RESULTS / "pathB_whitelist"
OUT.mkdir(parents=True, exist_ok=True)

GENUS_CONF = 0.70
COHORTS = ["data2", "data3", "data4", "data5"]

# 2018–2024 年间的属级重分类：旧属 → 拆出的新属（用于解释差异，不参与过滤）
RECLASS = {
    "Bacteroides":  ["Phocaeicola"],
    "Prevotella":   ["Segatella", "Hallella", "Xylanibacter", "Palleniella", "Leyella"],
    "Ruminococcus": ["Mediterraneibacter"],
    "Clostridium":  ["Enterocloster", "Lacrimispora", "Hungatella", "Thomasclavelia", "Anaerotignum"],
    "Eubacterium":  ["Agathobacter", "Anaerobutyricum"],
}


def _rd(path, **kw):
    p = Path(str(path))
    if not p.exists():
        alt = p.with_suffix(".tsv" if p.suffix == ".csv" else ".csv")
        if alt.exists():
            p = alt
    with open(p) as f:
        head = f.readline()
    return pd.read_csv(p, sep=("\t" if "\t" in head else ","), **kw)


def read_list(p):
    s = set()
    for line in Path(p).read_text().splitlines():
        g = line.strip()
        if g and g.lower() != "gut_genus":
            s.add(g)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default="gut_genera_v2.txt", help="新白名单文件")
    ap.add_argument("--old", default=str(OLD_WL), help="现有白名单文件")
    a = ap.parse_args()

    old = read_list(a.old)
    new = read_list(a.new)
    print(f"现有白名单: {len(old)} 属   新白名单: {len(new)} 属")

    # ---------- A. 名单差异 ----------
    added, removed = sorted(new - old), sorted(old - new)
    rows = []
    for g in added:
        why = next((f"{k} 的新拆分属" for k, v in RECLASS.items() if g in v), "补充的常见肠道属")
        rows.append(dict(genus=g, change="新增", reason=why))
    for g in removed:
        rows.append(dict(genus=g, change="移除", reason="需人工确认"))
    A = pd.DataFrame(rows)
    A.to_csv(OUT / "A_whitelist_diff.csv", index=False)
    print(f"\n================ A. 白名单差异 ================")
    print(f"   新增 {len(added)} 属，移除 {len(removed)} 属")
    if len(A):
        for ch, grp in A.groupby("change"):
            print(f"\n   【{ch}】")
            for r in grp.itertuples():
                print(f"     {r.genus:24} {r.reason}")

    # ---------- B. 数据中实际出现的属 ----------
    ann = _rd(ANNOT, dtype={"motif_seq": str, "genus": str})
    ann = ann[pd.to_numeric(ann["genus_conf"], errors="coerce") >= GENUS_CONF]
    ann = ann[~ann["genus"].isin(["Ambiguous", "Unassigned", "nan", ""])].dropna(subset=["genus"])
    cnt = ann["genus"].value_counts().rename("n_motif_highconf")

    meta_fp = STATS_DIR / "meta_genus_forest.csv"
    meta = _rd(meta_fp)[["genus", "k", "pooled_g", "I2", "verdict"]] if meta_fp.exists() else \
           pd.DataFrame(columns=["genus", "k", "pooled_g", "I2", "verdict"])

    B = (cnt.reset_index().rename(columns={"index": "genus"})
            .merge(meta, on="genus", how="left"))
    B["in_old_wl"] = B["genus"].isin(old)
    B["in_new_wl"] = B["genus"].isin(new)
    B["status"] = B.apply(
        lambda r: "两份名单均有" if r.in_old_wl and r.in_new_wl
        else ("新名单新增" if r.in_new_wl else "两份名单均无"), axis=1)
    B = B.sort_values(["status", "n_motif_highconf"], ascending=[True, False])
    B.to_csv(OUT / "B_genus_audit.csv", index=False)

    print(f"\n================ B. 数据中出现的属（高置信注释）================")
    print(f"   共 {len(B)} 个属，{int(B['n_motif_highconf'].sum())} 个 motif")
    for st, grp in B.groupby("status"):
        print(f"\n   【{st}】{len(grp)} 属 / {int(grp['n_motif_highconf'].sum())} motif")
        show = grp.head(25)[["genus", "n_motif_highconf", "k", "pooled_g", "I2", "verdict"]]
        print(show.to_string(index=False))
        if len(grp) > 25:
            print(f"     …… 另有 {len(grp)-25} 个属，详见 B_genus_audit.csv")

    print("\n   ⚠ 请重点核对【两份名单均无】这一组：若其中有真实肠道属（尤其是元分析判定不是"
          "INCONCLUSIVE 的），应补进新名单；若是环境/土壤/口腔属，则说明新名单的过滤是必要的。")

    # ---------- C. 规模变化 ----------
    rows = []
    for name, wl in [("不应用白名单（现状）", None), ("应用旧白名单", old), ("应用新白名单", new)]:
        sub = ann if wl is None else ann[ann["genus"].isin(wl)]
        rows.append(dict(scheme=name, n_motif=len(sub), n_genus=sub["genus"].nunique()))
    C = pd.DataFrame(rows)
    C.to_csv(OUT / "C_scale_change.csv", index=False)
    print(f"\n================ C. 属级分析规模对比 ================")
    print(C.to_string(index=False))
    print("\n   注：Methods §2.5 与 Table S3 称分析集为 1,801 个 motif，对应'应用旧白名单'一行。")
    print("       若决定改用新白名单，这两处的数字需同步更新。")
    print(f"\n[DONE] 输出目录: {OUT}")


if __name__ == "__main__":
    main()
