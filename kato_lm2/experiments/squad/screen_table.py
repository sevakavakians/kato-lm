"""Tables from the lines that screen.py writes.

    python -m kato_lm2.experiments.squad.screen_table results/screen_8/step1.jsonl [more.jsonl ...]
    python -m kato_lm2.experiments.squad.screen_table --pair A.json B.json      # two per-question record files

The first form prints one row for each line: the settings that differ from the starting values, then the share
of questions with a reference answer in the first response and in the first five, F1 of the first response, the
share whose first response comes from the right article, the share for which any returned prediction holds an
answer, and the mean length of the first response in symbols. ``se`` is the standard error of the first share.

The second form compares two configurations on the same questions, question by question: how many only the
first got right, how many only the second, and the difference with its standard error. Two configurations
asked the same questions are compared this way and not by their separate standard errors.
"""

from __future__ import annotations

import json
import math
import sys


def label(settings: dict) -> str:
    return ", ".join(f"{k}={json.dumps(v) if not isinstance(v, str) else v}" for k, v in sorted(settings.items())) or "starting values"


def table(paths: list[str]) -> None:
    print("| # | Store | Ask | Response | Answer in first response | se | In first five | F1 of first | Right article "
          "| Answer in any returned | First response, symbols |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for path in paths:
        for i, raw in enumerate(open(path, encoding="utf-8")):
            line = json.loads(raw)
            s = line["summary"]["all"]
            n = max(s["questions"], 1)
            p = s["answer_in_response@1"] / 100.0
            se = 100.0 * math.sqrt(p * (1 - p) / n)
            print(f"| {i} | {label(line['store'])} | {label(line['ask'])} | {label(line['response'])} | "
                  f"{s['answer_in_response@1']:.1f} | {se:.1f} | {s['answer_in_response@5']:.1f} | {s['f1@1']:.1f} | "
                  f"{s['right_article@1']:.1f} | {line['answer_in_ensemble']:.1f} | {line['first_response_symbols_mean']:.1f} |")


def pair(a_path: str, b_path: str, measure: str = "answer_in_response@1") -> dict:
    a = {r["id"]: r for r in json.load(open(a_path, encoding="utf-8"))}
    b = {r["id"]: r for r in json.load(open(b_path, encoding="utf-8"))}
    if a.keys() != b.keys():
        raise SystemExit("the two files do not hold the same questions")
    both = only_a = only_b = neither = 0
    for key in a:
        x, y = bool(a[key][measure]), bool(b[key][measure])
        both += x and y
        only_a += x and not y
        only_b += y and not x
        neither += not x and not y
    n = len(a)
    difference = 100.0 * (only_b - only_a) / n
    se = 100.0 * math.sqrt(max((only_a + only_b) - (only_b - only_a) ** 2 / n, 0.0)) / n
    return {"questions": n, "both": both, "only_first": only_a, "only_second": only_b, "neither": neither,
            "second_minus_first": round(difference, 2), "standard_error": round(se, 2)}


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--pair":
        print(json.dumps(pair(sys.argv[2], sys.argv[3], *(sys.argv[4:5])), indent=1))
    else:
        table(sys.argv[1:])
