"""Screen options: learn a store once, ask each question once for every way of asking, rate every response rule.

    python -m kato_lm2.experiments.squad.screen --articles train.jsonl --squad train-v1.1.json --n-articles 8 \\
        --n-questions 500 --backend in_process --stores '[{}]' \\
        --asks '[{"rank_sort_algo": "potential"}, {"rank_sort_algo": "snr"}]' \\
        --responses '[{"response": "first"}, {"response": "enclosing_sentence"}]' --out results/screen_8/step1

A *store* is what is learned (cut rule, merging, levels, layout). An *ask* is how KATO is asked (ranking key,
thresholds, number of predictions, how level nodes are pooled). A *response* is the rule that takes responses
from the ranked predictions. Every store is combined with every ask and every response. One question costs one
pass through KATO for each (store, ask); the response rules then read the same ranked predictions.

``<out>.jsonl`` gets one line for each (store, ask, response): the three sets of settings, the summary of the
ratings, and the SHA-256 of the per-question records. It holds no text and is the same bytes on every run.
``<out>.timing.jsonl`` holds the clock times. ``--records DIR`` also writes the per-question records.

``--questions selection`` asks the questions taken at a fixed stride; ``--questions confirmation`` asks the
others. Options are chosen on the first and the chosen configuration is then measured on the second, so the
figure reported for it is not flattered by the choosing. Development-set questions are refused here.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
import time
from pathlib import Path

from kato_lm2 import data, rating, text
from kato_lm2.agent import Agent
from kato_lm2.config import Config
from kato_lm2.experiments.squad import run as R

STORE_KEYS = ("cut", "fixed_length", "entropy_threshold", "entropy_counts", "merge", "levels", "min_symbols", "layout")
ASK_KEYS = ("recall_threshold", "max_predictions", "rank_sort_algo", "level_thresholds", "level_pool")
RESPONSE_KEYS = ("response", "response_level", "leading", "responses")


def check(settings: dict, allowed: tuple, kind: str) -> None:
    unknown = sorted(set(settings) - set(allowed))
    if unknown:
        raise SystemExit(f"{unknown} are not {kind} settings; {kind} settings are {allowed}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--articles", required=True)
    parser.add_argument("--squad", required=True)
    parser.add_argument("--backend", choices=("rest", "in_process"), default="in_process")
    parser.add_argument("--url", default="http://127.0.0.1:18000")
    parser.add_argument("--node", default="kato_lm2_screen")
    parser.add_argument("--n-articles", type=int, required=True, help="the first N articles in file order")
    parser.add_argument("--n-questions", type=int, required=True, help="size of the selection set, taken at a fixed stride")
    parser.add_argument("--questions", choices=("selection", "confirmation"), default="selection")
    parser.add_argument("--limit", type=int, default=0, help="ask only the first N questions of the chosen set, at a fixed stride")
    parser.add_argument("--stores", default="[{}]")
    parser.add_argument("--asks", default="[{}]")
    parser.add_argument("--responses", default='[{}]')
    parser.add_argument("--sessions", type=int, default=8)
    parser.add_argument("--out", required=True)
    parser.add_argument("--records", default="", help="a directory for the per-question records of every line")
    args = parser.parse_args(argv)
    if "dev" in Path(args.squad).name:
        parser.error("development-set questions are asked only in the reported run, by run.py --reported-run")

    stores, asks, responses = (json.loads(x) for x in (args.stores, args.asks, args.responses))
    for group, keys, kind in ((stores, STORE_KEYS, "store"), (asks, ASK_KEYS, "ask"), (responses, RESPONSE_KEYS, "response")):
        for settings in group:
            check(settings, keys, kind)

    articles, questions = R.load(args.articles, args.squad, args.n_articles)
    selection = data.stride_sample(questions, args.n_questions)
    if args.questions == "selection":
        asked = selection
    else:
        chosen = {q.id for q in selection}
        asked = [q for q in questions if q.id not in chosen]
    if args.limit:
        asked = data.stride_sample(asked, args.limit)
    corpus, article_text = R.corpus_of(articles)
    facts = {q.id: R.question_facts(q, article_text) for q in asked}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines, timings = [], []
    for s, store in enumerate(stores):
        store_config = R.read_config(store)
        node, nodes = R.make_nodes(store_config, args.backend, args.url, f"{args.node}_{s}", args.sessions)
        for one in R.every(node, nodes):
            one.clear_all()
        agent = Agent(node, store_config, nodes=nodes)
        learn_timing = R.teach(agent, articles)
        counts = {level: nodes[level].count() for level in nodes} if nodes else node.count()
        store_facts = {**corpus, "spans_learned": dict(sorted(agent.learned.items())), "patterns_in_node": counts}
        # Asks that differ only in how the level nodes are pooled share one pass through KATO.
        groups: dict[str, list[dict]] = {}
        for ask in asks:
            ask_config = R.read_config(ask, store_config)
            sessions = json.dumps([ask_config.session(level) for level in ([None] if node is not None else ask_config.levels)],
                                  sort_keys=True)
            groups.setdefault(sessions, []).append(ask)
        for group in groups.values():
            ask_configs = [R.read_config(ask, store_config) for ask in group]
            R.configure(node, nodes, ask_configs[0])
            variants = [[R.read_config(response, ask_config) for response in responses] for ask_config in ask_configs]
            rows = [[[] for _ in responses] for _ in group]
            records = [[[] for _ in responses] for _ in group]
            returned = [[] for _ in group]
            lengths = [[[] for _ in responses] for _ in group]     # symbols in the first response
            reachable = [[] for _ in group]
            seconds = []
            for q in asked:
                started = time.perf_counter()
                gathered = agent.gather(q.question)
                seconds.append(time.perf_counter() - started)
                for a, ask_config in enumerate(ask_configs):
                    agent.config = ask_config
                    ranked, ensemble = agent.order(gathered, ask_config)
                    returned[a].append(ensemble["predictions"])
                    # Whether any returned prediction holds a reference answer: what a perfect response rule could reach.
                    everything = agent.respond(ranked, dataclasses.replace(ask_config, response="first", responses=len(ranked) or 1))
                    reachable[a].append(any(rating.contains_answer(q.references, x.text) for x in everything))
                    for v, variant in enumerate(variants[a]):
                        answers = agent.respond(ranked, variant)
                        row = rating.rate(q.references, q.title, [rating.Response(x.text, x.article) for x in answers],
                                          first=variant.responses)
                        row.update(facts[q.id])
                        row["answer_in_ensemble"] = reachable[a][-1]
                        lengths[a][v].append(len(text.words(answers[0].text)) if answers else 0)
                        rows[a][v].append(row)
                        records[a][v].append(R.record_of(q, row, ensemble, answers))
            n = max(len(asked), 1)
            for a, ask in enumerate(group):
                for v, variant in enumerate(variants[a]):
                    body = json.dumps(records[a][v], sort_keys=True, ensure_ascii=False).encode("utf-8")
                    summary = R.summaries(rows[a][v])
                    line = {
                        "store": store, "ask": ask, "response": responses[v], "config": variant.as_dict(),
                        "kato": R.every(node, nodes)[0].info()["version"], "backend": args.backend,
                        "questions": args.questions, "questions_asked": len(asked), "questions_available": len(questions),
                        "corpus": store_facts, "summary": summary,
                        "answer_in_ensemble": 100.0 * sum(reachable[a]) / n,
                        "predictions_returned_mean": sum(returned[a]) / n,
                        "first_response_symbols_mean": sum(lengths[a][v]) / n,
                        "first_response_levels": level_counts(records[a][v]),
                        "records_sha256": hashlib.sha256(body).hexdigest(),
                    }
                    lines.append(line)
                    if args.records:
                        directory = Path(args.records)
                        directory.mkdir(parents=True, exist_ok=True)
                        (directory / f"{out.name}.{len(lines) - 1}.json").write_bytes(body)
                    print(f"{json.dumps(store)} {json.dumps(ask)} {json.dumps(responses[v])}: "
                          f"answer in response {summary['all']['answer_in_response@1']:.1f} / "
                          f"{summary['all']['answer_in_response@5']:.1f}, in ensemble {line['answer_in_ensemble']:.1f}, "
                          f"{line['first_response_symbols_mean']:.0f} symbols in the first response, "
                          f"{line['predictions_returned_mean']:.0f} returned, {sum(seconds) / n:.2f} s a question", flush=True)
                timings.append({"store": store, "ask": ask, **learn_timing, **R.timing_of(seconds)})
            # Written after every pass, so a long screening leaves its finished lines behind if it is stopped.
            out.with_suffix(".jsonl").write_text(
                "".join(json.dumps(line, sort_keys=True, ensure_ascii=False) + "\n" for line in lines), encoding="utf-8")
            out.with_suffix(".timing.jsonl").write_text("".join(json.dumps(t, sort_keys=True) + "\n" for t in timings), encoding="utf-8")
        for one in R.every(node, nodes):
            one.clear_all()
            one.close()
    out.with_suffix(".jsonl").write_text("".join(json.dumps(line, sort_keys=True, ensure_ascii=False) + "\n" for line in lines), encoding="utf-8")
    out.with_suffix(".timing.jsonl").write_text("".join(json.dumps(t, sort_keys=True) + "\n" for t in timings), encoding="utf-8")
    return 0


def level_counts(records) -> dict:
    """How many first responses came from each level label."""
    counts = {}
    for record in records:
        label = record["responses"][0]["level"] if record["responses"] else "(none)"
        counts[label] = counts.get(label, 0) + 1
    return dict(sorted(counts.items()))


if __name__ == "__main__":
    sys.exit(main())
