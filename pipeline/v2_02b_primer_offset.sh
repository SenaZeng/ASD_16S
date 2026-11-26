#!/usr/bin/env bash
# v2_02b_primer_offset.sh — 确定每个队列引物的实际截短量（只读）
#
# 背景：v2_02_qc.sh 发现 PRJNA687773 的 515F / 926R 在 5′ 端被截短，完整引物匹配为 0，
#       但高频前缀明显是引物的 3′ 段。cutadapt 切错位置会把生物学碱基一起切掉，
#       所以必须先确定截掉了几个碱基。
#
# 方法：对每个可能的截短量 k（0–8），用 cutadapt 以 "^引物[k:]" 作锚定接头、允许 15% 错配，
#       在 2 万条读段上试切，统计被切中的比例。比例最高的 k 即实际截短量。
#       用 cutadapt 而非 grep，是因为它原生支持错配（观察到的序列与引物有单碱基差异）。
#
# 用法（asd_verify/02_baseline 下，asv_env 中执行；需要 cutadapt、seqkit）：
#   bash v2_02b_primer_offset.sh 2>&1 | tee v2_02b_primer_offset.log

set -u
WORK=/mnt/hpc/home/liyafei/06_Sena/asd_verify/02_baseline
FQ=$WORK/fastq
OUT=$WORK/qc
NREAD=${NREAD:-20000}
MAXK=${MAXK:-8}
ERATE=${ERATE:-0.15}

mkdir -p "$OUT"
sec(){ echo; echo "=================== $1 ==================="; }
for t in cutadapt seqkit; do command -v $t >/dev/null || { echo "缺少 $t，中止"; exit 1; }; done

# 项目 端 引物名 引物序列
TESTS="
PRJNA644763 R1 341F  CCTACGGGNGGCWGCAG
PRJNA644763 R2 805R  GACTACHVGGGTATCTAATCC
PRJNA687773 R1 515F  GTGYCAGCMGCCGCGGTAA
PRJNA687773 R2 926R  CCGYCAATTYMTTTRAGTTT
PRJNA529598 R1 515F  GTGYCAGCMGCCGCGGTAA
PRJNA529598 R2 806R  GGACTACNVGGGTWTCTAAT
PRJNA453621 R1 515F  GTGYCAGCMGCCGCGGTAA
PRJNA453621 R1 806R  GGACTACNVGGGTWTCTAAT
"

pick(){ # $1=项目 $2=R1/R2  -> 打印一个样本文件路径
  local d=$FQ/$1
  if [ "$2" = R2 ]; then ls "$d"/*_2.fastq.gz 2>/dev/null | head -1
  else ls "$d"/*.fastq.gz 2>/dev/null | grep -vE "_2\.fastq\.gz$" | head -1; fi
}

sec "引物截短量扫描（k = 5′ 端被切掉的碱基数）"
printf "%-14s %-3s %-7s %-4s %-24s %10s %8s\n" 项目 端 引物 k 用于匹配的序列 命中读段 占比
echo "--------------------------------------------------------------------------------------------"
echo "$TESTS" | while read -r prj side name seq; do
  [ -z "${prj:-}" ] && continue
  f=$(pick "$prj" "$side"); [ -z "$f" ] && continue
  tmp=$(mktemp -d)
  gzip -dc "$f" 2>/dev/null | head -n $((NREAD*4)) > "$tmp/in.fq"
  tot=$(( $(wc -l < "$tmp/in.fq") / 4 ))
  best_k=-1; best_n=0
  for k in $(seq 0 $MAXK); do
    sub=${seq:$k}
    [ ${#sub} -lt 12 ] && break          # 剩余太短不可靠
    cutadapt -g "^$sub" -e "$ERATE" --discard-untrimmed -O ${#sub} \
             -o "$tmp/out.fq" "$tmp/in.fq" >/dev/null 2>&1
    n=$(( $(wc -l < "$tmp/out.fq") / 4 ))
    pct=$(awk -v a="$n" -v b="$tot" 'BEGIN{printf "%.1f", (b? 100*a/b : 0)}')
    mark=""
    if [ "$n" -gt "$best_n" ]; then best_n=$n; best_k=$k; fi
    printf "%-14s %-3s %-7s %-4s %-24s %10d %7s%%\n" "$prj" "$side" "$name" "$k" "$sub" "$n" "$pct"
  done
  bp=$(awk -v a="$best_n" -v b="$tot" 'BEGIN{printf "%.1f", (b? 100*a/b : 0)}')
  echo "    → 最佳 k=$best_k，命中 $best_n / $tot（$bp%）"
  echo
  rm -rf "$tmp"
done

sec "判读"
cat <<'EOT'
  · 某个 k 的命中率显著高于其余（通常 >70%），该 k 即该队列引物被截掉的碱基数。
      k=0 → 引物完整保留，cutadapt 直接用标准引物序列。
      k>0 → 用 引物[k:] 作为 cutadapt 的锚定接头。
  · 所有 k 的命中率都很低（<10%）→ 引物已被完整去除，V2.3 跳过切引物。
  · 注意 PRJNA453621 为已合并的单端序列，两条引物都在同一条读段上测（正向在 5′、
    反向互补在 3′），此处只测 5′ 端，3′ 端另行处理。
EOT
