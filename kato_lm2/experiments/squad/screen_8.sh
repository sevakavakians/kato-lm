#!/usr/bin/env bash
# The screening on the first 8 training articles, as it was run on 18 Dec 2026. Each step writes
# <OUT>/<step>.jsonl (settings, summaries, digests; no text) and <OUT>/<step>.timing.jsonl.
#
#   ARTICLES=/path/train.jsonl SQUAD=/path/train-v1.1.json OUT=/path/out kato_lm2/experiments/squad/screen_8.sh [step ...]
#
# Steps: step1 step2 step3a step3b step4a step4b step4c conf live. With no step named, all run in that order.
# "Selection" questions are 500 of the 2,798 training questions on these articles, taken at a fixed stride; options
# are chosen on them. "Confirmation" questions are the other 2,298; the chosen settings are measured on 1,000 of them.
# The workspace restarted during step4b and conf. Each had written its finished passes, so the passes that were
# lost were run as step4c, and conf kept its two finished passes (the two chosen settings).
# Every step runs in process except the second half of `live`, which needs a live KATO (kato_lm2/infra/kato-stack.sh up).
set -euo pipefail
: "${ARTICLES:?}" "${SQUAD:?}" "${OUT:?}"
PY=${PY:-python}
COMMON="--articles $ARTICLES --squad $SQUAD --n-articles 8 --n-questions 500 --records $OUT/records"
RESPONSES='[{"response": "first"}, {"response": "first_at_level", "response_level": "sentence"}, {"response": "shortest_leading"}, {"response": "enclosing_sentence"}, {"response": "sentence"}]'
BEST='[{"rank_sort_algo": "good_odds"}]'

screen() {  # name, stores, asks, [more arguments]
  local name=$1 stores=$2 asks=$3; shift 3
  "$PY" -m kato_lm2.experiments.squad.screen $COMMON --backend in_process --stores "$stores" --asks "$asks" \
      --responses "$RESPONSES" --out "$OUT/$name" "$@"
}
level_asks() {  # shared symbols at mean length ..., for both ways of pooling
  "$PY" -c "
import json, sys
from kato_lm2.config import thresholds_for
print(json.dumps([{'rank_sort_algo': 'good_odds', 'level_pool': p, 'level_thresholds': dict(thresholds_for(float(m)))}
                  for m in sys.argv[1:] for p in ('pooled', 'interleaved')]))" "$@"
}

step1() { screen step1_one_node '[{}]' '[{"rank_sort_algo": "potential"}, {"rank_sort_algo": "snr"}, {"rank_sort_algo": "good_odds"}, {"rank_sort_algo": "similarity"}, {"rank_sort_algo": "predictive_information"}]'; }
step2() { screen step2_node_per_level '[{"layout": "node_per_level"}]' "$("$PY" -c "
import json
print(json.dumps([{'rank_sort_algo': k, 'level_pool': p} for k in ('good_odds', 'snr', 'potential', 'similarity') for p in ('pooled', 'interleaved')]))")"; }
step3a() { screen step3a_one_node_thresholds '[{}]' '[{"rank_sort_algo": "good_odds", "recall_threshold": 0.2}, {"rank_sort_algo": "good_odds", "recall_threshold": 0.3}, {"rank_sort_algo": "good_odds", "recall_threshold": 0.05}, {"rank_sort_algo": "snr", "recall_threshold": 0.2}]'; }
step3b() { screen step3b_level_thresholds '[{"layout": "node_per_level"}]' "$(level_asks 2.5 3.5)"; }
# Entropy thresholds: those that cut as often as the word-list rule on these 8 articles (entropy_thresholds.py).
step4a() { screen step4a_cut_rules '[{"cut": "fixed"}, {"cut": "entropy_backward", "entropy_threshold": 8.1392}, {"cut": "entropy_both", "entropy_threshold": 4.1106}, {"cut": "entropy_forward", "entropy_threshold": 7.8987}, {"cut": "entropy_backward", "entropy_threshold": 8.1392, "entropy_counts": "counting_pass"}, {"cut": "entropy_both", "entropy_threshold": 4.1106, "entropy_counts": "counting_pass"}]' "$BEST"; }
step4b() { screen step4b_merge_and_levels '[{"merge": "runs"}, {"levels": ["sentence"]}]' "$BEST"; }
step4c() { screen step4c_levels '[{"levels": ["segment", "sentence"]}, {"levels": ["segment", "merged", "sentence"]}, {"levels": ["sentence", "group2", "group3", "paragraph"]}]' "$BEST"; }
conf() { screen conf_one_node '[{}]' '[{"rank_sort_algo": "good_odds", "recall_threshold": 0.2}, {"rank_sort_algo": "good_odds"}]' --questions confirmation --limit 1000; }
live() {
  local asks='[{"rank_sort_algo": "good_odds", "recall_threshold": 0.2}, {"rank_sort_algo": "potential"}]'
  screen live8_in_process '[{}]' "$asks" --questions confirmation --limit 200
  screen live8_kato '[{}]' "$asks" --questions confirmation --limit 200 --backend rest --node kato_lm2_live8 --url "${KATO_LM2_URL:-http://127.0.0.1:18000}"
  # The two must give the same per-question records: compare records_sha256 line by line.
  "$PY" -c "
import json, sys
a, b = ([json.loads(l)['records_sha256'] for l in open(f'$OUT/{n}.jsonl')] for n in ('live8_in_process', 'live8_kato'))
print('live KATO and in-process records equal:', a == b, len(a), 'lines'); sys.exit(a != b)"
}

for step in "${@:-step1 step2 step3a step3b step4a step4b step4c conf live}"; do for one in $step; do "$one"; done; done
