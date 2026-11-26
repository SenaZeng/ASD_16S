#!/usr/bin/env bash
# v2_04b_sintax.sh — V2.4a：用 SINTAX 给四个队列的 ASV 做分类学指派
#
# 依赖：db/silva138.1_sintax.fa（由 v2_04a_build_sintax_db.py 生成）
#       asv/<项目>/asv.fa（由 v2_03_denoise.sh 生成）
#
# 说明：
#   · SINTAX 用自举法给每一级一个置信度，截断值 0.8 为通行默认值。
#     低于截断的级留空，不强行指派 —— 这对我们很重要，宁可"未定属"也不要假阳性属。
#   · 四个队列覆盖三个可变区，必须各自独立指派，不能合并后再做。
#
# 用法（asd_verify/02_baseline 下，asv_env）：
#   bash v2_04b_sintax.sh 2>&1 | tee v2_04b_sintax.log
#   可用 THREADS=8 CUTOFF=0.8 覆盖默认值

set -u
WORK=/mnt/hpc/home/liyafei/06_Sena/asd_verify/02_baseline
DB=$WORK/db/silva138.1_sintax.fa
ASV=$WORK/asv
THREADS=${THREADS:-8}
CUTOFF=${CUTOFF:-0.8}
PROJECTS="PRJNA644763 PRJNA687773 PRJNA529598 PRJNA453621"

sec(){ echo; echo "=================== $1 ==================="; }
command -v vsearch >/dev/null || { echo "缺少 vsearch，中止"; exit 1; }
[ -s "$DB" ] || { echo "找不到数据库 $DB，先跑 v2_04a_build_sintax_db.py"; exit 1; }

sec "0. 配置"
printf "数据库  %s（%s）\n" "$DB" "$(du -h "$DB" | cut -f1)"
printf "参考序列 %s 条\n" "$(grep -c '^>' "$DB")"
printf "线程 %s   置信度截断 %s\n" "$THREADS" "$CUTOFF"

for p in $PROJECTS; do
  f=$ASV/$p/asv.fa
  if [ ! -s "$f" ]; then
    sec "$p —— 跳过（asv.fa 尚未生成，去噪可能还在跑）"
    continue
  fi
  sec "$p"
  n=$(grep -c '^>' "$f")
  echo "  ASV 数 $n，开始指派…"
  t0=$(date +%s)
  vsearch --sintax "$f" --db "$DB" --tabbedout "$ASV/$p/sintax.tsv" \
          --sintax_cutoff "$CUTOFF" --threads "$THREADS" --quiet 2>/dev/null
  t1=$(date +%s)
  echo "  耗时 $((t1-t0)) 秒"
  # 各级定到率
  awk -F'\t' -v n="$n" '
    {for(r in seen) delete seen[r]
     split($4,a,",")
     for(i in a){split(a[i],b,":"); if(b[2]!="") c[b[1]]++}}
    END{printf "  定到率："
        split("d p c o f g",rk," ")
        for(i=1;i<=6;i++){r=rk[i]; printf " %s=%.1f%%", r, 100*c[r]/n}
        printf "\n"}' "$ASV/$p/sintax.tsv"
  echo "  未定到属的 ASV：$(awk -F'\t' '$4 !~ /g:/' "$ASV/$p/sintax.tsv" | wc -l) / $n"
done

sec "完成"
echo "输出：asv/<项目>/sintax.tsv"
echo "下一步：python3 v2_04c_genus_table.py"
