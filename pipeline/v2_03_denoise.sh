#!/usr/bin/env bash
# v2_03_denoise.sh — V2.3：切引物 → 合并 → 质控 → UNOISE3 去噪 → ASV 表（按队列分别处理）
#
# 依据 v2_02_qc.sh 与 v2_02b_primer_offset.sh 的实测结果，四个队列分三种情况：
#   PRJNA644763  V3–V4  341F/805R 保留，前有 0–3 bp 参差间隔  双端 2×300
#   PRJNA687773  V4–V5  515F 5′ 截短 3 bp、926R 完整          双端 2×300
#   PRJNA529598  V4     引物已去除                            双端 2×150
#   PRJNA453621  V4     引物已去除、且已是合并序列             单端 均长 253
#
# 关键决定：
#   1. cutadapt 用【非锚定】-g/-G。非锚定 5′ 接头会连同其前面的序列一起切掉，
#      既能处理 644763 的参差间隔，也原生支持 687773 的引物 5′ 部分缺失，
#      因此两个队列都直接用标准引物序列，不需要手工截短。
#   2. 三个可变区不同，ASV 不可跨队列合并 → 每个队列独立去噪，各出一张 ASV 表。
#      跨队列比较留到 V2.4，在属层面进行。
#   3. 453621 已是合并序列，不再做 mergepairs。
#
# 模式：
#   MODE=plan（默认）只读，核对输入、工具、参数、预计输出。
#   MODE=run         实际执行。
#
# 用法（asd_verify/02_baseline 下，asv_env）：
#   bash v2_03_denoise.sh 2>&1 | tee v2_03_plan.log
#   nohup env MODE=run NJOB=6 bash v2_03_denoise.sh > v2_03_run_$(date +%m%d_%H%M).log 2>&1 &
#
# 输出：asv/<项目>/asv.fa（代表序列）、asv_table.tsv（ASV × 样本）、stats.tsv（每样本各步读段数）

set -u
MODE=${MODE:-plan}
NJOB=${NJOB:-6}
WORK=/mnt/hpc/home/liyafei/06_Sena/asd_verify/02_baseline
FQ=$WORK/fastq
ASV=$WORK/asv
TMP=$WORK/tmp_denoise
MAXEE=${MAXEE:-1.0}
MINSIZE=${MINSIZE:-8}        # UNOISE3 最小丰度
MAPID=${MAPID:-0.97}         # 读段回贴 ASV 的相似度（vsearch 惯例）

# 项目 端型 正向引物 反向引物 合并后最短 最长
CFG="
PRJNA644763|paired|CCTACGGGNGGCWGCAG|GACTACHVGGGTATCTAATCC|380|480
PRJNA687773|paired|GTGYCAGCMGCCGCGGTAA|CCGYCAATTYMTTTRAGTTT|360|460
PRJNA529598|paired|-|-|230|280
PRJNA453621|merged|-|-|200|320
"

sec(){ echo; echo "=================== $1 ==================="; }
for t in vsearch cutadapt seqkit; do command -v $t >/dev/null || { echo "缺少 $t，中止"; exit 1; }; done

sec "0. 配置"
printf "模式=%s  并发=%s  maxEE=%s  UNOISE最小丰度=%s  回贴相似度=%s\n" "$MODE" "$NJOB" "$MAXEE" "$MINSIZE" "$MAPID"
echo
printf "%-14s %-8s %-22s %-22s %s\n" 项目 端型 正向引物 反向引物 合并长度范围
echo "$CFG" | while IFS='|' read -r p e f r lo hi; do
  [ -z "${p:-}" ] && continue
  printf "%-14s %-8s %-22s %-22s %s–%s\n" "$p" "$e" "${f/-/（无需切）}" "${r/-/（无需切）}" "$lo" "$hi"
done

sec "1. 输入核对"
echo "$CFG" | while IFS='|' read -r p e f r lo hi; do
  [ -z "${p:-}" ] && continue
  d=$FQ/$p
  if [ "$e" = paired ]; then n=$(ls "$d"/*_1.fastq.gz 2>/dev/null | wc -l)
  else n=$(ls "$d"/*.fastq.gz 2>/dev/null | grep -vE "_[12]\.fastq\.gz$" | wc -l); fi
  printf "  %-14s 样本=%-4d %s\n" "$p" "$n" "$([ "$n" -gt 0 ] && echo ✓ || echo '✗ 没有输入文件')"
done

if [ "$MODE" != run ]; then
  sec "预检完成（MODE=plan，未执行）"
  echo "确认无误后执行："
  echo "  nohup env MODE=run NJOB=$NJOB bash v2_03_denoise.sh > v2_03_run_\$(date +%m%d_%H%M).log 2>&1 &"
  exit 0
fi

# ------------------------------------------------------------------ 执行
mkdir -p "$ASV" "$TMP"

one_sample(){   # $1=项目 $2=端型 $3=正向 $4=反向 $5=最短 $6=最长 $7=样本名 $8=R1 $9=R2
  local p=$1 e=$2 fwd=$3 rev=$4 lo=$5 hi=$6 s=$7 r1=$8 r2=${9:-}
  local w=$TMP/$p; mkdir -p "$w"
  local cut1=$w/$s.c1.fq cut2=$w/$s.c2.fq mg=$w/$s.merged.fq out=$w/$s.filt.fa
  local n_in n_cut n_mg n_filt

  n_in=$(( $(gzip -dc "$r1" | wc -l) / 4 ))

  if [ "$e" = merged ]; then
    gzip -dc "$r1" > "$mg"; n_cut=$n_in; n_mg=$n_in
  else
    if [ "$fwd" = "-" ]; then
      gzip -dc "$r1" > "$cut1"; gzip -dc "$r2" > "$cut2"; n_cut=$n_in
    else
      cutadapt -g "$fwd" -G "$rev" --discard-untrimmed -e 0.15 -j 1 \
               -o "$cut1" -p "$cut2" "$r1" "$r2" >/dev/null 2>&1
      n_cut=$(( $(wc -l < "$cut1") / 4 ))
    fi
    vsearch --fastq_mergepairs "$cut1" --reverse "$cut2" --fastqout "$mg" \
            --fastq_maxdiffs 20 --fastq_minovlen 20 --quiet 2>/dev/null
    n_mg=$(( $(wc -l < "$mg" 2>/dev/null || echo 0) / 4 ))
  fi

  vsearch --fastq_filter "$mg" --fastq_maxee "$MAXEE" \
          --fastq_minlen "$lo" --fastq_maxlen "$hi" --fastq_maxns 0 \
          --fastaout "$out" --relabel "${s}." --quiet 2>/dev/null
  n_filt=$(grep -c '^>' "$out" 2>/dev/null || echo 0)

  printf "%s\t%s\t%d\t%d\t%d\t%d\n" "$p" "$s" "$n_in" "$n_cut" "$n_mg" "$n_filt" >> "$ASV/$p.stats.tsv"
  rm -f "$cut1" "$cut2" "$mg"
}
export -f one_sample
export TMP ASV MAXEE

echo "$CFG" | while IFS='|' read -r p e f r lo hi; do
  [ -z "${p:-}" ] && continue
  sec "处理 $p（$e）"
  d=$FQ/$p; o=$ASV/$p; mkdir -p "$o"
  : > "$ASV/$p.stats.tsv"
  echo -e "项目\t样本\t原始\t切引物后\t合并后\t过滤后" > "$ASV/$p.stats.tsv"

  if [ "$e" = merged ]; then
    files=$(ls "$d"/*.fastq.gz 2>/dev/null | grep -vE "_[12]\.fastq\.gz$")
  else
    files=$(ls "$d"/*_1.fastq.gz 2>/dev/null)
  fi

  n=0
  for r1 in $files; do
    s=$(basename "$r1" | sed -e 's/_1\.fastq\.gz$//' -e 's/\.fastq\.gz$//')
    r2=${r1/_1.fastq.gz/_2.fastq.gz}
    one_sample "$p" "$e" "$f" "$r" "$lo" "$hi" "$s" "$r1" "$r2" &
    n=$((n+1)); [ $((n % NJOB)) -eq 0 ] && wait
  done
  wait
  echo "  每样本处理完成，合并去重 →"

  cat $TMP/$p/*.filt.fa > "$o/pooled.fa" 2>/dev/null
  vsearch --derep_fulllength "$o/pooled.fa" --sizeout --minuniquesize 2 \
          --output "$o/derep.fa" --quiet
  vsearch --cluster_unoise "$o/derep.fa" --minsize "$MINSIZE" \
          --centroids "$o/zotus_chim.fa" --quiet
  vsearch --uchime3_denovo "$o/zotus_chim.fa" --nonchimeras "$o/asv.fa" \
          --relabel "${p}_ASV" --quiet
  vsearch --usearch_global "$o/pooled.fa" --db "$o/asv.fa" --id "$MAPID" \
          --otutabout "$o/asv_table.tsv" --quiet

  nasv=$(grep -c '^>' "$o/asv.fa" 2>/dev/null || echo 0)
  nsmp=$(( $(head -1 "$o/asv_table.tsv" | awk -F'\t' '{print NF}') - 1 ))
  echo "  → ASV=$nasv  样本=$nsmp  表：$o/asv_table.tsv"
done

sec "汇总"
for p in PRJNA644763 PRJNA687773 PRJNA529598 PRJNA453621; do
  o=$ASV/$p
  [ -s "$o/asv.fa" ] || { printf "  %-14s 未生成\n" "$p"; continue; }
  nasv=$(grep -c '^>' "$o/asv.fa")
  len=$(seqkit stats -T "$o/asv.fa" 2>/dev/null | awk -F'\t' 'NR>1{printf "%s–%s（均 %s）", $6,$8,$7}')
  printf "  %-14s ASV=%-6d 长度 %s\n" "$p" "$nasv" "$len"
  awk -F'\t' 'NR>1{i+=$3; c+=$4; m+=$5; f+=$6; n++}
    END{if(n) printf "                 留存率：切引物 %.1f%%  合并 %.1f%%  过滤 %.1f%%（n=%d 样本）\n",
        100*c/i, 100*m/i, 100*f/i, n}' "$ASV/$p.stats.tsv"
done
echo
echo "下一步 V2.4：分类学指派 → 属层面汇总 → 跨队列差异分析"
