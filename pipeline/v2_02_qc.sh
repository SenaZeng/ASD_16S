#!/usr/bin/env bash
# v2_02_qc.sh — V2.2：下载完整性 + 质量 + 引物/可变区预检（只读，不修改任何文件）
#
# 背景：Li 2021 等原文未报告 16S 引物与可变区；本脚本从读段起始序列反推。
#       同时核对 530 个 run 的下载完整性，作为 V2.3 去噪前的放行条件。
#
# 用法（在 asd_verify/02_baseline 下，asv_env 中执行；需要 seqkit）：
#   bash v2_02_qc.sh 2>&1 | tee v2_02_qc.log
#
# 只读保证：全程只有 read；唯一写入是 $OUT 目录下的汇总表。

set -u
WORK=/mnt/hpc/home/liyafei/06_Sena/asd_verify/02_baseline
OUT=$WORK/qc
STATUS=$WORK/sra_status.tsv
FQ=$WORK/fastq
PROJECTS="PRJNA644763 PRJNA687773 PRJNA529598 PRJNA453621"
NSAMPLE=${NSAMPLE:-8}      # 每项目抽多少个文件做引物/读长检查
NREAD=${NREAD:-2000}       # 每个文件看前多少条读段

mkdir -p "$OUT"
sec(){ echo; echo "=================== $1 ==================="; }

sec "0. 环境"
for t in seqkit awk; do printf "%-8s " "$t"; command -v $t || { echo "缺失，中止"; exit 1; }; done

# ---------------------------------------------------------------- 1
sec "1. 下载完整性（来自 sra_status.tsv）"
if [ ! -s "$STATUS" ]; then echo "找不到 $STATUS，中止"; exit 1; fi
echo "总行数: $(wc -l < "$STATUS")"
echo
echo "状态分布（最后一列）:"
awk -F'\t' '{c[$NF]++} END{for(s in c) printf "  %-12s %d\n", s, c[s]}' "$STATUS"
echo
echo "非 OK 的 run:"
awk -F'\t' '$NF!="OK"{print "  " $0}' "$STATUS" | head -30
nbad=$(awk -F'\t' '$NF!="OK"' "$STATUS" | wc -l)
echo "  合计 $nbad 个"
echo
echo "每项目 run 数:"
awk -F'\t' '{c[$1]++} END{for(p in c) printf "  %-14s %d\n", p, c[p]}' "$STATUS" | sort
echo
echo "读段数分位（第 4 列，若为实测读段数）:"
awk -F'\t' '$4+0>0{print $1"\t"$4}' "$STATUS" | sort -k1,1 -k2,2n | awk -F'\t' '
  {v[$1][++n[$1]]=$2}
  END{for(p in v){k=n[p]; printf "  %-14s n=%-4d min=%-9d Q1=%-9d 中位=%-9d Q3=%-9d max=%d\n",
      p,k,v[p][1],v[p][int(k*0.25)+1],v[p][int(k*0.5)+1],v[p][int(k*0.75)+1],v[p][k]}}'

# ---------------------------------------------------------------- 2
sec "2. 文件布局与双端/单端"
for prj in $PROJECTS; do
  d=$FQ/$prj
  [ -d "$d" ] || { printf "  %-14s 目录不存在\n" "$prj"; continue; }
  n1=$(ls "$d"/*_1.fastq.gz 2>/dev/null | wc -l)
  n2=$(ls "$d"/*_2.fastq.gz 2>/dev/null | wc -l)
  ns=$(ls "$d"/*.fastq.gz 2>/dev/null | grep -vE "_[12]\.fastq\.gz$" | wc -l)
  tot=$(du -sh "$d" 2>/dev/null | cut -f1)
  printf "  %-14s R1=%-4d R2=%-4d 单端=%-4d 占用=%s  →  %s\n" "$prj" "$n1" "$n2" "$ns" "$tot" \
    "$([ "$n2" -gt 0 ] && echo '双端' || echo '单端')"
done

# ---------------------------------------------------------------- 3
sec "3. 读长分布（每项目抽 $NSAMPLE 个文件）"
for prj in $PROJECTS; do
  d=$FQ/$prj; [ -d "$d" ] || continue
  files=$(ls "$d"/*.fastq.gz 2>/dev/null | grep -vE "_2\.fastq\.gz$" | head -$NSAMPLE)
  [ -z "$files" ] && continue
  echo "  --- $prj (R1/单端) ---"
  seqkit stats -T $files 2>/dev/null | awk -F'\t' 'NR>1{
      split($1,a,"/"); printf "    %-30s reads=%-9s 最短=%-5s 平均=%-7s 最长=%s\n", a[length(a)],$4,$6,$7,$8}'
done

# ---------------------------------------------------------------- 4
sec "4. 读段起始 20 bp 的高频序列（判断引物是否保留）"
: > "$OUT/prefix_top.tsv"
for prj in $PROJECTS; do
  d=$FQ/$prj; [ -d "$d" ] || continue
  files=$(ls "$d"/*.fastq.gz 2>/dev/null | grep -vE "_2\.fastq\.gz$" | head -$NSAMPLE)
  [ -z "$files" ] && continue
  echo "  --- $prj R1 前 20 bp，合并 $NSAMPLE 个文件各 $NREAD 条 ---"
  for f in $files; do gzip -dc "$f" 2>/dev/null | head -n $((NREAD*4)); done \
    | awk 'NR%4==2{print substr($0,1,20)}' \
    | sort | uniq -c | sort -rn | head -6 \
    | awk -v p="$prj" '{printf "    %7d  %6.2f%%  %s\n",$1,0,$2; print p"\tR1\t"$2"\t"$1 >> "'"$OUT"'/prefix_top.tsv"}'
  # R2
  f2=$(ls "$d"/*_2.fastq.gz 2>/dev/null | head -$NSAMPLE)
  if [ -n "$f2" ]; then
    echo "  --- $prj R2 前 20 bp ---"
    for f in $f2; do gzip -dc "$f" 2>/dev/null | head -n $((NREAD*4)); done \
      | awk 'NR%4==2{print substr($0,1,20)}' \
      | sort | uniq -c | sort -rn | head -6 \
      | awk -v p="$prj" '{printf "    %7d  %s\n",$1,$2; print p"\tR2\t"$2"\t"$1 >> "'"$OUT"'/prefix_top.tsv"}'
  fi
done

# ---------------------------------------------------------------- 5
sec "5. 与常见 16S 引物比对（简并感知，允许读段起始前 5 bp 内出现）"
cat > "$OUT/primers.tsv" <<'EOP'
27F	AGAGTTTGATCMTGGCTCAG	V1起
338F	ACTCCTACGGGAGGCAGCAG	V3起
341F	CCTACGGGNGGCWGCAG	V3起
515F	GTGYCAGCMGCCGCGGTAA	V4起
515Fold	GTGCCAGCMGCCGCGGTAA	V4起
534R	ATTACCGCGGCTGCTGG	V3止
805R	GACTACHVGGGTATCTAATCC	V4止
806R	GGACTACNVGGGTWTCTAAT	V4止
806Rold	GGACTACHVGGGTWTCTAAT	V4止
926R	CCGYCAATTYMTTTRAGTTT	V5止
1492R	TACGGYTACCTTGTTACGACTT	V9止
EOP
deg2re(){ echo "$1" | sed -e 's/R/[AG]/g' -e 's/Y/[CT]/g' -e 's/S/[GC]/g' -e 's/W/[AT]/g' \
  -e 's/K/[GT]/g' -e 's/M/[AC]/g' -e 's/B/[CGT]/g' -e 's/D/[AGT]/g' -e 's/H/[ACT]/g' \
  -e 's/V/[ACG]/g' -e 's/N/[ACGT]/g'; }

for prj in $PROJECTS; do
  d=$FQ/$prj; [ -d "$d" ] || continue
  for side in R1 R2; do
    if [ "$side" = R1 ]; then
      files=$(ls "$d"/*.fastq.gz 2>/dev/null | grep -vE "_2\.fastq\.gz$" | head -$NSAMPLE)
    else
      files=$(ls "$d"/*_2.fastq.gz 2>/dev/null | head -$NSAMPLE)
    fi
    [ -z "$files" ] && continue
    tmp=$(mktemp); for f in $files; do gzip -dc "$f" 2>/dev/null | head -n $((NREAD*4)); done \
      | awk 'NR%4==2{print substr($0,1,30)}' > "$tmp"
    tot=$(wc -l < "$tmp")
    echo "  --- $prj $side （n=$tot 条）---"
    while IFS=$'\t' read -r name seq region; do
      re=$(deg2re "$seq")
      hit=$(grep -cE "^.{0,5}$re" "$tmp")
      pct=$(awk -v h="$hit" -v t="$tot" 'BEGIN{printf "%.1f", (t?100*h/t:0)}')
      [ "$hit" -gt 0 ] && printf "    %-9s %-24s %-6s 命中 %6d  %5s%%\n" "$name" "$seq" "$region" "$hit" "$pct"
    done < "$OUT/primers.tsv"
    rm -f "$tmp"
  done
done

# ---------------------------------------------------------------- 6
sec "6. 判读要点"
cat <<'EOT'
  · 第 1 节 非 OK 数应为 0；若有失败 run，先补齐再去噪。
  · 第 2 节 决定 V2.3 用双端合并还是单端。各项目可能不同，不能一刀切。
  · 第 4 节 若 top 前缀高度集中在同一段 20 bp，说明引物未被去除 → V2.3 第一步用 cutadapt 切掉。
             若 top 前缀分散（每条占比都很低），说明引物已被去除 → 跳过 cutadapt，直接去噪。
  · 第 5 节 命中率 >70% 的那一对引物即为该项目实际使用的引物，据此确定可变区。
             若 R1 命中 338F/341F 而 R2 命中 806R，则为 V3–V4；515F + 806R 为 V4。
  · 四个项目的可变区若不一致，跨队列的 ASV 不可直接合并，只能在属/种层面汇总 —— 这一条会直接影响 V2.4 的做法。
EOT
sec "预检完成"
echo "汇总文件：$OUT/prefix_top.tsv、$OUT/primers.tsv"
