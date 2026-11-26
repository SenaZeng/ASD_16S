#!/usr/bin/env bash
# v2_01b_download_sra.sh — V2.1：从 NCBI SRA 下载 530 个 run 并转成 fastq.gz
# 背景：ENA 的 http / ftp 在本机取不到文件（2026-11-25 诊断），prefetch 已验证可用。
#
# 模式：
#   MODE=plan（默认）：只读。核对 run 数、工具版本、已有进度。
#   MODE=run         ：prefetch → fasterq-dump --split-3 → 压缩。可重复运行，已完成的 run 会跳过。
#
# 用法（在 asd_verify/02_baseline 下；需要 prefetch / fasterq-dump，dnabert2_env 中已有）：
#   bash v2_01b_download_sra.sh 2>&1 | tee v2_01b_plan.log
#   nohup env MODE=run NJOB=6 bash v2_01b_download_sra.sh > v2_01b_run.log 2>&1 &
#   tail -f v2_01b_run.log        # 进度看： wc -l sra_status.tsv
#
# 输出：fastq/<BioProject>/<run>_1.fastq.gz、_2.fastq.gz（双端）或 <run>.fastq.gz（单端）
#       sra_status.tsv（每个 run 一行：项目、run、文件数、读段数、ENA 记录的读段数、状态）
# 完整性依据：prefetch 自带校验；另把读段数与 ENA 清单的 read_count 列比对（如有该列）。

MODE=${MODE:-plan}
NJOB=${NJOB:-6}
INV=/mnt/hpc/home/liyafei/06_Sena/dealmortifs/results/stage3_dada2/00_inventory
WORK=/mnt/hpc/home/liyafei/06_Sena/asd_verify/02_baseline
SRA=$WORK/sra; OUT=$WORK/fastq; TMP=$WORK/tmp; LOGS=$WORK/logs
RUNLIST=$WORK/sra_runlist.tsv; STATUS=$WORK/sra_status.tsv
PROJECTS="PRJNA644763 PRJNA687773 PRJNA529598 PRJNA453621"
EXPECT="PRJNA644763=123 PRJNA687773=83 PRJNA529598=38 PRJNA453621=286"

sec(){ echo; echo "=================== $1 ==================="; }
mkdir -p "$WORK"

sec "1. run 清单"
: > "$RUNLIST"
for prj in $PROJECTS; do
  tsv=$INV/${prj}_ena.tsv; runs=$INV/${prj}_labeled_runs.txt
  awk -F'\t' -v prj="$prj" -v runs="$runs" '
    BEGIN{ while((getline r < runs) > 0){ gsub(/[ \r\t]/,"",r); if(r!="") want[r]=1 } }
    NR==1{ for(i=1;i<=NF;i++){ if($i=="run_accession")ra=i; if($i=="read_count")rc=i } ; next }
    ($ra in want){ print prj "\t" $ra "\t" (rc? $rc : "") }' "$tsv" >> "$RUNLIST"
  n=$(awk -F'\t' -v p="$prj" '$1==p' "$RUNLIST" | wc -l)
  exp=$(echo "$EXPECT" | tr ' ' '\n' | awk -F= -v p="$prj" '$1==p{print $2}')
  printf "%-12s run=%-4s 预期=%-4s %s\n" "$prj" "$n" "$exp" "$([ "$n" = "$exp" ] && echo '✓' || echo '✗ 数量不符')"
done
echo "合计 run=$(wc -l < "$RUNLIST")（预期 530）；有 read_count 的=$(awk -F'\t' '$3!=""' "$RUNLIST" | wc -l)"

sec "2. 工具"
for t in prefetch fasterq-dump pigz gzip; do
  command -v $t >/dev/null 2>&1 && echo "[有] $t  $($t --version 2>&1 | grep -v '^$' | head -1)" || echo "[缺] $t"
done

sec "3. 已有进度"
done_n=0; for prj in $PROJECTS; do c=$(ls "$OUT/$prj"/.done_* 2>/dev/null | wc -l); done_n=$((done_n+c)); printf "%-12s 已完成 run=%s\n" "$prj" "$c"; done
echo "合计已完成 $done_n / $(wc -l < "$RUNLIST")"

if [ "$MODE" = "plan" ]; then
  sec "预检完成"
  echo "若第 1 节四行都是 ✓ 且 prefetch、fasterq-dump 都在，即可执行："
  echo "  nohup env MODE=run NJOB=6 bash v2_01b_download_sra.sh > v2_01b_run.log 2>&1 &"
  exit 0
fi

sec "4. 下载与转换（并发 $NJOB）"
mkdir -p "$SRA" "$TMP" "$LOGS"; for prj in $PROJECTS; do mkdir -p "$OUT/$prj" "$SRA/$prj"; done
ZIP=gzip; command -v pigz >/dev/null 2>&1 && ZIP="pigz -p 2"
one(){
  prj=$1; run=$2; exp=$3; d="$OUT/$prj"; log="$LOGS/$run.log"
  if [ -f "$d/.done_$run" ]; then
    if [ -s "$d/.done_$run" ]; then cat "$d/.done_$run"; else printf "%s\t%s\t-\t-\t%s\tOK\n" "$prj" "$run" "$exp"; fi
    return
  fi
  f=""
  for try in 1 2 3; do
    prefetch "$run" --max-size 5G -O "$SRA/$prj" >> "$log" 2>&1
    f=$(ls "$SRA/$prj/$run/$run".sra* 2>/dev/null | head -1)
    [ -s "$f" ] && break; sleep 10
  done
  [ -s "$f" ] || { printf "%s\t%s\t0\t0\t%s\t下载失败\n" "$prj" "$run" "$exp"; return; }
  t="$TMP/$run"; rm -rf "$t"; mkdir -p "$t"
  if ! fasterq-dump "$f" --split-3 -e 2 -O "$t" --temp "$t" >> "$log" 2>&1; then
    printf "%s\t%s\t0\t0\t%s\t转换失败\n" "$prj" "$run" "$exp"; rm -rf "$t"; return
  fi
  cnt(){ [ -f "$1" ] && echo $(( $(wc -l < "$1") / 4 )) || echo 0; }
  if [ -f "$t/${run}_1.fastq" ]; then n=$(( $(cnt "$t/${run}_1.fastq") + $(cnt "$t/${run}.fastq") )); else n=$(cnt "$t/${run}.fastq"); fi
  nf=$(ls "$t"/*.fastq 2>/dev/null | wc -l)
  [ "$nf" -gt 0 ] || { printf "%s\t%s\t0\t0\t%s\t转换后无文件\n" "$prj" "$run" "$exp"; rm -rf "$t"; return; }
  st="OK"; [ -n "$exp" ] && [ "$n" != "$exp" ] && st="OK(读段数与ENA不符)"
  if $ZIP "$t"/*.fastq && mv "$t"/*.fastq.gz "$d"/; then
    printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$prj" "$run" "$nf" "$n" "$exp" "$st" | tee "$d/.done_$run"
  else
    printf "%s\t%s\t%s\t%s\t%s\t压缩或移动失败\n" "$prj" "$run" "$nf" "$n" "$exp"
  fi
  rm -rf "$t"
}
export -f one; export OUT SRA TMP LOGS ZIP
date
# 第三列（read_count）可能为空，用 "-" 占位后再还原
awk -F'\t' '{print $1, $2, ($3==""?"-":$3)}' "$RUNLIST" | xargs -P "$NJOB" -L 1 bash -c 'e=$3; [ "$e" = "-" ] && e=""; one "$1" "$2" "$e"' _ > "$STATUS"
date

sec "5. 结果"
cut -f6 "$STATUS" | sort | uniq -c
for prj in $PROJECTS; do
  printf "%-12s 已完成 run=%-4s fastq.gz=%-4s 大小=%s\n" "$prj" "$(ls "$OUT/$prj"/.done_* 2>/dev/null | wc -l)" \
    "$(find "$OUT/$prj" -name '*.fastq.gz' | wc -l)" "$(du -sh "$OUT/$prj" | cut -f1)"
done
echo "每个 run 的文件数分布："; awk -F'\t' '{print $1, $3}' "$STATUS" | sort | uniq -c
echo "未成功的 run（如有）："; awk -F'\t' '$6!~/^OK/' "$STATUS" | head -20
echo "有失败时重新执行同一条命令即可，已完成的 run 会跳过。全部成功后 sra/ 目录可以删除。"
