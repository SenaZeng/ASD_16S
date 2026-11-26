#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
patch_apply_whitelist.py  —  给 02_subject_level_stats.py 打上"应用肠道属白名单"的补丁
================================================================
为什么打补丁而不是直接替换：02 在本机可能已有改动，直接覆盖会丢失。
本脚本只在 load_genus_map() 的 return 处插入白名单过滤，其余一行不动，并先自动备份。

背景：Methods §2.5 与 Table S3 称属级分析只用白名单内的 1,801 个 motif，
      但代码从未执行该过滤，实际用了全部 5,451 个（涉及 805 个属，其中含
      Pseudomonas / Acinetobacter 等提取试剂盒污染菌）。本补丁使代码与 Methods 一致。

用法（在 core/ 目录下）：
  python patch_apply_whitelist.py            # 打补丁
  python patch_apply_whitelist.py --revert   # 还原备份
"""
from pathlib import Path
import argparse
import re
import shutil
import sys

TARGET = Path("02_subject_level_stats.py")
BACKUP = Path("02_subject_level_stats.py.prewhitelist.bak")

HEAD = '''# ===== 白名单补丁（patch_apply_whitelist.py 自动插入）=====
from pathlib import Path as _P
GUT_WHITELIST = _P("/mnt/hpc/home/liyafei/06_Sena/dealmortifs/gut_genera_v3.txt")
APPLY_WHITELIST = True          # 设为 False 可做"不过滤"的敏感性分析


def _load_whitelist():
    if not GUT_WHITELIST.exists():
        raise FileNotFoundError(f"找不到白名单 {GUT_WHITELIST}")
    return {l.strip() for l in GUT_WHITELIST.read_text().splitlines()
            if l.strip() and l.strip() != "gut_genus"}


def _filter_by_whitelist(m2g):
    """对 {motif: genus} 字典应用肠道属白名单。"""
    if not m2g:
        return m2g
    if not APPLY_WHITELIST:
        print(f"   [注意] 未应用白名单: {len(m2g)} motif / {len(set(m2g.values()))} 属")
        return m2g
    wl = _load_whitelist()
    out = {m: g for m, g in m2g.items() if g in wl}
    print(f"   白名单过滤: {len(m2g)} motif / {len(set(m2g.values()))} 属 -> "
          f"{len(out)} motif / {len(set(out.values()))} 属  "
          f"({GUT_WHITELIST.name}, {len(wl)} 属)")
    return out
# ===== 补丁结束 =====
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--revert", action="store_true", help="还原打补丁前的备份")
    a = ap.parse_args()

    if a.revert:
        if not BACKUP.exists():
            sys.exit("没有找到备份文件，无法还原")
        shutil.copy(BACKUP, TARGET)
        print(f"已还原 {TARGET}（来源 {BACKUP}）")
        return

    if not TARGET.exists():
        sys.exit(f"找不到 {TARGET}，请在 core/ 目录下运行")

    src = TARGET.read_text()
    if "_filter_by_whitelist" in src:
        sys.exit("该文件已打过补丁（如需重打，先运行 --revert）")

    anchor = "def load_genus_map(cohort):"
    if anchor not in src:
        sys.exit("找不到 load_genus_map 定义，脚本结构可能已变动，请把 02 发来人工处理")

    if not BACKUP.exists():
        shutil.copy(TARGET, BACKUP)
        print(f"已备份到 {BACKUP}")

    # 1) 在 load_genus_map 之前插入辅助函数
    src = src.replace(anchor, HEAD + "\n\n" + anchor, 1)

    # 2) 把 load_genus_map 函数体内的每个 return 包上过滤
    start = src.index(anchor)
    nxt = src.find("\ndef ", start + len(anchor))
    end = nxt if nxt != -1 else len(src)
    body = src[start:end]
    hits = re.findall(r"^(\s+)return (.+)$", body, flags=re.M)
    if not hits:
        sys.exit("load_genus_map 内没找到 return 语句，请人工处理")
    body = re.sub(r"^(\s+)return (.+)$", r"\1return _filter_by_whitelist(\2)", body, flags=re.M)
    src = src[:start] + body + src[end:]

    TARGET.write_text(src)
    print(f"已为 {TARGET} 打补丁：包装了 load_genus_map 内的 {len(hits)} 处 return")
    print("可用以下命令核对：grep -n '_filter_by_whitelist' 02_subject_level_stats.py")


if __name__ == "__main__":
    main()
