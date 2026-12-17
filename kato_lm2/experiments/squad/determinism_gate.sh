#!/usr/bin/env bash
# The determinism gate of the plan: the same run twice, in two nodes, under two hash seeds, gives the same results file.
#   determinism_gate.sh <train.jsonl> <train-v1.1.json> [url]
set -euo pipefail
articles="$1"; squad="$2"; url="${3:-http://127.0.0.1:18000}"
out="$(mktemp -d)"
common=(--articles "$articles" --squad "$squad" --url "$url" --n-articles 2 --max-paragraphs 6 --n-questions 60)
PYTHONHASHSEED=0 python -m kato_lm2.experiments.squad.run "${common[@]}" --node kato_lm2_gate_a --sessions 1 --out "$out/a" >/dev/null
PYTHONHASHSEED=7 python -m kato_lm2.experiments.squad.run "${common[@]}" --node kato_lm2_gate_b --sessions 8 --out "$out/b" >/dev/null
sha256sum "$out/a.json" "$out/b.json"
if cmp -s "$out/a.json" "$out/b.json"; then
  echo "determinism gate passed: the two results files are the same bytes"
else
  echo "determinism gate FAILED" >&2; diff <(head -c 4000 "$out/a.json") <(head -c 4000 "$out/b.json") | head -20; exit 1
fi
