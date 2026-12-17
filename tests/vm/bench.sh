#!/bin/sh
# usage: bench.sh URL [MODEL_ALIAS]  -- same requests on the host and in the VM (greedy, one at a time)
U=$1
A=${2:-qwen4}
req() { curl -sS -m 600 $U/v1/chat/completions -H 'Content-Type: application/json' \
  -d "{\"model\":\"$A\",\"messages\":[{\"role\":\"user\",\"content\":\"$1\"}],\"max_tokens\":$2,\"temperature\":0,\"reasoning_effort\":\"none\"}" \
  | grep -o '"completion_tokens": *[0-9]*'; }
for i in 1 2; do
  req "Write a Python quicksort function with a docstring and three unit tests using unittest." 700
  req "Explique en trois paragraphes ce qu'est la paravirtualisation GPU." 400
  req "List the numbers from 1 to 120, one per line." 600
done
