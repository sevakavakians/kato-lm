"""The parity gate: the in-process node against a live KATO, on real articles and questions.

    python -m kato_lm2.experiments.squad.parity_gate --articles train.jsonl --squad train-v1.1.json \\
        --url http://127.0.0.1:18000 --n-articles 1 --n-questions 100 --out results/parity_gate

The same articles are learned into both, in both layouts. Then, for several ways of asking, every question is
asked of both, and three things are compared:

1. every stored pattern: name, events, length, frequency and places;
2. KATO's whole answer to each question in each node: every field of every prediction, their order, and the
   figures for the ensemble (the fields a server adds about itself, such as its clock time, are left out);
3. the agent's responses and ensemble figures.

Floats are compared exactly. The gate passes when nothing differs. ``<out>.json`` holds the counts, any
difference by field, and a SHA-256 of each side's answers. It holds no text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from importlib import metadata
from pathlib import Path

from kato_lm2 import data, text
from kato_lm2.agent import Agent
from kato_lm2.experiments.squad import run as R

SERVER_ONLY = ("count", "processor_id", "session_id", "time", "unique_id")
ASKS = (
    {},
    {"rank_sort_algo": "snr"},
    {"rank_sort_algo": "good_odds", "max_predictions": 25},
    {"rank_sort_algo": "similarity", "recall_threshold": 0.05},
    {"rank_sort_algo": "tfidf_score", "recall_threshold": 0.2},
)
LEVEL_ASKS = (
    {},
    {"rank_sort_algo": "snr", "level_pool": "interleaved"},
)


def differences(local: dict, remote: dict) -> list[str]:
    """The names of what differs between two predict answers; empty when they are the same."""
    found = []
    for key in sorted(set(local) | set(remote)):
        if key in SERVER_ONLY or key == "predictions":
            continue
        if local.get(key) != remote.get(key):
            found.append(key)
    a, b = local.get("predictions", []), remote.get("predictions", [])
    if [p["name"] for p in a] != [p["name"] for p in b]:
        return found + ["predictions: names or order"]
    for x, y in zip(a, b):
        for field in sorted(set(x) | set(y)):
            if field not in x or field not in y:
                found.append(f"{field}: missing on one side")
            elif x[field] != y[field]:
                found.append(field)
    return found


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--articles", required=True)
    parser.add_argument("--squad", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:18000")
    parser.add_argument("--node", default="kato_lm2_parity")
    parser.add_argument("--n-articles", type=int, default=1)
    parser.add_argument("--n-questions", type=int, default=100)
    parser.add_argument("--sessions", type=int, default=8)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if "dev" in Path(args.squad).name:
        parser.error("development-set questions are asked only in the reported run")

    articles, questions = R.load(args.articles, args.squad, args.n_articles)
    asked = data.stride_sample(questions, args.n_questions)
    corpus, _ = R.corpus_of(articles)
    report = {"kato_in_process": metadata.version("kato"), "corpus": corpus, "questions": len(asked), "layouts": {}}
    clock = {}
    failed = False
    for layout, asks in (("one_node", ASKS), ("node_per_level", LEVEL_ASKS)):
        base = R.read_config({"layout": layout})
        sides = {}
        for backend in ("in_process", "rest"):
            node, nodes = R.make_nodes(base, backend, args.url, args.node, args.sessions)
            for one in R.every(node, nodes):
                one.clear_all()
            agent = Agent(node, base, nodes=nodes)
            started = time.perf_counter()
            R.teach(agent, articles)
            clock[f"{layout}.{backend}.learn_seconds"] = time.perf_counter() - started
            sides[backend] = (node, nodes, agent)
        local, remote = sides["in_process"], sides["rest"]
        report["kato_live"] = R.every(remote[0], remote[1])[0].info()["version"]
        keys = list(base.levels) if layout == "node_per_level" else [""]
        pick = (lambda side, key: side[1][key] if key else side[0])

        stored = {"patterns": 0, "different": 0, "counts_equal": True, "places_equal": local[2].places == remote[2].places}
        for key in keys:
            a, b = pick(local, key), pick(remote, key)
            stored["counts_equal"] &= a.count() == b.count()
            for node_key, name in sorted(k for k in local[2].places if k[0] == key):
                x, y = a.pattern(name), b.pattern(name)
                same = all(x[f] == y[f] for f in ("name", "pattern_data", "length", "frequency"))
                same &= sorted(x["metadata"]["at"]) == sorted(y["metadata"]["at"])
                stored["patterns"] += 1
                stored["different"] += not same
        entry = {"stored": stored, "asks": []}
        failed |= bool(stored["different"]) or not stored["counts_equal"] or not stored["places_equal"]

        for ask in asks:
            config = R.read_config(ask, base)
            for side in (local, remote):
                R.configure(side[0], side[1], config)
                side[2].config = config
            digest = {"in_process": hashlib.sha256(), "rest": hashlib.sha256()}
            fields, answers_checked, predictions, agent_differences = {}, 0, 0, 0
            seconds = {"in_process": 0.0, "rest": 0.0}
            for q in asked:
                symbols = [text.symbol(w) for w in text.words(q.question)]
                for key in keys:
                    got = {}
                    for backend, side in (("in_process", local), ("rest", remote)):
                        started = time.perf_counter()
                        answer = pick(side, key).predict(symbols)
                        seconds[backend] += time.perf_counter() - started
                        answer = {k: v for k, v in answer.items() if k not in SERVER_ONLY}
                        digest[backend].update(json.dumps(answer, sort_keys=True).encode("utf-8"))
                        got[backend] = answer
                    answers_checked += 1
                    predictions += len(got["rest"].get("predictions", []))
                    for field in differences(got["in_process"], got["rest"]):
                        fields[field] = fields.get(field, 0) + 1
                agent_differences += local[2].ask(q.question) != remote[2].ask(q.question)
            entry["asks"].append({
                "ask": ask, "answers_compared": answers_checked, "predictions_compared": predictions,
                "fields_different": dict(sorted(fields.items())), "agent_answers_different": agent_differences,
                "sha256_in_process": digest["in_process"].hexdigest(), "sha256_live": digest["rest"].hexdigest()})
            failed |= bool(fields) or bool(agent_differences) or digest["in_process"].digest() != digest["rest"].digest()
            clock[f"{layout}.{json.dumps(ask, sort_keys=True)}"] = {
                k: v / max(answers_checked, 1) for k, v in seconds.items()}
            print(layout, json.dumps(ask), "answers", answers_checked, "predictions", predictions,
                  "different fields", fields, "agent differences", agent_differences, flush=True)
        report["layouts"][layout] = entry
        for side in (local, remote):
            for one in R.every(side[0], side[1]):
                one.clear_all()
                one.close()
    report["passed"] = not failed
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(report, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    out.with_suffix(".timing.json").write_text(json.dumps(clock, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    print("PARITY GATE", "PASSED" if not failed else "FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
