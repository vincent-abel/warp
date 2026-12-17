#!/bin/sh
# usage: par.sh URL [MODEL_ALIAS] -- 3 concurrent long greedy requests, prints aggregate tokens/s
U=$1
A=${2:-qwen4}
one() { curl -sS -m 900 $U/v1/chat/completions -H 'Content-Type: application/json' \
  -d "{\"model\":\"$A\",\"messages\":[{\"role\":\"user\",\"content\":\"$1\"}],\"max_tokens\":1500,\"temperature\":0,\"reasoning_effort\":\"none\"}" \
  | grep -o '"completion_tokens": *[0-9]*' | grep -o '[0-9]*$' > /tmp/warp-par.$2; }
for r in 1 2; do
  t0=$(date +%s.%N)
  one "Write a Python quicksort function with a docstring and three unit tests using unittest." a &
  one "Write a C function that parses an IPv4 address string, with error handling and tests." b &
  one "List the numbers from 1 to 400, one per line." c &
  wait; t1=$(date +%s.%N)
  echo "run $r: $(cat /tmp/warp-par.a /tmp/warp-par.b /tmp/warp-par.c | tr '\n' ' ')tokens in $(echo "$t1 $t0" | awk '{printf "%.1f", $1-$2}')s = $(cat /tmp/warp-par.a /tmp/warp-par.b /tmp/warp-par.c | awk -v d="$(echo "$t1 $t0" | awk '{print $1-$2}')" '{s+=$1} END{printf "%.0f", s/d}') t/s"
done
