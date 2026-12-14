#!/bin/bash
# CrispASR (ggml) over the bench set: writes name, secs, compute secs, text to out/crisp-$1.tsv.
# usage: bench/crisp.sh q8_0|f16 [threads]
root=$(cd "$(dirname "$0")/.." && pwd)
quant=${1:-q8_0}; threads=${2:-8}
out=$root/out/crisp-$quant.tsv; : > "$out"
for f in $(cat "$root/bench/set.txt"); do
  log=$(~/Documents/CrispASR/build/bin/crispasr --backend cohere_v2 -m ~/Documents/CrispASR-models/cohere-transcribe-2-nano-$quant.gguf \
    -l en -t "$threads" -nt -f "$root/out/wav16/${f%.*}.wav" 2>&1)
  line=$(grep -m1 'transcribed' <<<"$log")
  secs=$(sed -E 's/.*transcribed ([0-9.]+)s audio in ([0-9.]+)s.*/\1/' <<<"$line")
  took=$(sed -E 's/.*transcribed ([0-9.]+)s audio in ([0-9.]+)s.*/\2/' <<<"$line")
  text=$(sed -n '/transcribed/,$p' <<<"$log" | tail -n +2 | grep -v '^\s*$' | tr '\n' ' ' | sed 's/ *$//')
  printf '%s\t%s\t%s\t%s\n' "$f" "$secs" "$took" "$text" >> "$out"
  echo "$f $secs $took" >&2
done
