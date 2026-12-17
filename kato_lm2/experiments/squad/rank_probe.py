"""Which ranking key and which span levels put a reference answer in the response?

Learns the first N training articles into one node, asks a fixed sample of their questions once with a large
``max_predictions``, and then orders the same returned candidates by each key in turn. Nothing is asked twice, so
every key and every level filter is judged on the same candidates.

    python -m kato_lm2.experiments.squad.rank_probe --articles train.jsonl --squad train-v1.1.json \\
        --node kato_lm2_probe --n-articles 1 --n-questions 150 --out results/rank_probe

Training-set questions only. Writes ``<out>.json`` (counts, no text) and prints a table.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import sys
import time
from pathlib import Path

from kato_lm2 import data, rating, text
from kato_lm2.agent import Agent, read_trace
from kato_lm2.config import Config
from kato_lm2.node import RestPool

KEYS = ("potential", "good_odds", "bayesian_posterior", "similarity", "evidence", "confidence", "snr",
        "predictive_information", "tfidf_score", "itfdf_similarity")
FILTERS = {
    "all levels": None,
    "segment or merged": ("segment", "merged"),
    "sentence": ("sentence",),
    "groups or paragraph": ("group2", "group3", "paragraph"),
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--articles", required=True)
    parser.add_argument("--squad", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:18000")
    parser.add_argument("--node", required=True)
    parser.add_argument("--n-articles", type=int, default=1)
    parser.add_argument("--n-questions", type=int, default=150)
    parser.add_argument("--recall-threshold", type=float, default=0.1)
    parser.add_argument("--max-predictions", type=int, default=2000)
    parser.add_argument("--sessions", type=int, default=8)
    parser.add_argument("--config", default="{}")
    parser.add_argument("--out", required=True)
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args(argv)
    if "dev" in Path(args.squad).name:
        parser.error("training-set questions only")

    overrides = json.loads(args.config)
    for key in ("levels", "filter_pipeline"):
        if key in overrides:
            overrides[key] = tuple(overrides[key])
    config = dataclasses.replace(Config(), recall_threshold=args.recall_threshold,
                                 max_predictions=args.max_predictions, **overrides)
    articles = data.load_articles(args.articles)[:args.n_articles]
    titles = {a.title for a in articles}
    questions = data.stride_sample([q for q in data.load_questions(args.squad) if q.title in titles], args.n_questions)

    pool = RestPool(args.url, args.node, config.session(), args.sessions)
    pool.clear_all()
    agent = Agent(pool, config)
    started = time.perf_counter()
    for article in articles:
        agent.learn(article)
    learn_seconds = time.perf_counter() - started

    hits = {(key, name, k): 0 for key in KEYS for name in FILTERS for k in (1, 5)}
    ceiling = {name: 0 for name in FILTERS}
    first_level = {key: {} for key in KEYS}
    candidates, seconds, capped = [], [], 0
    for q in questions:
        started = time.perf_counter()
        predictions = pool.predict([text.symbol(w) for w in text.words(q.question)]).get("predictions", [])
        seconds.append(time.perf_counter() - started)
        candidates.append(len(predictions))
        capped += len(predictions) >= args.max_predictions
        rows = []
        for p in predictions:
            title, paragraph, a, b, label = read_trace(agent.where(p["name"])[0])
            holds = rating.contains_answer(q.references, agent.articles[title].paragraphs[paragraph][a:b])
            rows.append((p, set(label.split("+")), label, holds))
        for name, levels in FILTERS.items():
            kept = [r for r in rows if levels is None or r[1] & set(levels)]
            ceiling[name] += any(r[3] for r in kept)
            for key in KEYS:
                ordered = sorted(kept, key=lambda r: (-(r[0].get(key) if r[0].get(key) is not None else float("-inf")), r[0]["name"]))
                hits[(key, name, 1)] += any(r[3] for r in ordered[:1])
                hits[(key, name, 5)] += any(r[3] for r in ordered[:5])
                if name == "all levels" and ordered:
                    first = ordered[0][2].split("+")[0]
                    first_level[key][first] = first_level[key].get(first, 0) + 1

    n = len(questions)
    table = {key: {name: {"@1": 100.0 * hits[(key, name, 1)] / n, "@5": 100.0 * hits[(key, name, 5)] / n} for name in FILTERS}
             for key in KEYS}
    results = {
        "kato": pool.info()["version"], "config": config.as_dict(), "articles": [a.title for a in articles],
        "questions": n, "patterns_in_node": pool.count(), "spans_learned": dict(sorted(agent.learned.items())),
        "candidates": {"mean": statistics.fmean(candidates), "median": statistics.median(candidates), "max": max(candidates),
                       "questions_at_the_cap": capped},
        "answer_among_all_candidates": {name: 100.0 * ceiling[name] / n for name in FILTERS},
        "answer_in_response": table,
        "level_of_first_response": {key: dict(sorted(v.items())) for key, v in first_level.items()},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(results, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    out.with_suffix(".timing.json").write_text(json.dumps({
        "learn_seconds": learn_seconds, "spans_per_second": sum(agent.learned.values()) / learn_seconds,
        "ask_seconds_mean": statistics.fmean(seconds), "ask_seconds_median": statistics.median(seconds),
        "ask_seconds_max": max(seconds)}, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    if not args.keep:
        pool.clear_all()
    pool.close()

    print(f"{n} questions, {results['patterns_in_node']} patterns, candidates per question: mean {results['candidates']['mean']:.0f}, "
          f"max {results['candidates']['max']}, at the cap {capped}; learn {learn_seconds:.0f} s, ask mean {statistics.fmean(seconds):.2f} s")
    print("answer among all returned candidates:", {k: round(v, 1) for k, v in results["answer_among_all_candidates"].items()})
    print(f"{'ranking key':24s}" + "".join(f"{name:>24s}" for name in FILTERS))
    for key in KEYS:
        print(f"{key:24s}" + "".join(f"{table[key][name]['@1']:11.1f} /{table[key][name]['@5']:6.1f}    " for name in FILTERS))
    print("(answer in the first response / in the first five, % of questions)")
    print("level of the first response, all levels:", results["level_of_first_response"]["potential"], "(potential)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
