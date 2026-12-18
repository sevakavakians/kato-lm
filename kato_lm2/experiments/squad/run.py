"""Learn full articles into KATO, ask SQuAD's questions with nothing else supplied, and rate the responses.

    python -m kato_lm2.experiments.squad.run --articles train.jsonl --squad train-v1.1.json \\
        --url http://127.0.0.1:18000 --node kato_lm2_screen --n-articles 2 --n-questions 200 --out results/smoke

Two files are written. ``<out>.json`` holds the configuration, the counts and, for every question, its ratings and
the source of each response. It holds no question, answer or article text, and it is the same bytes on every run.
``<out>.timing.json`` holds the clock times, which are not.

``--backend in_process`` runs the same experiment on a node in this process (kato_lm2/inprocess.py). Its figures
count only once the parity gate has passed for the pinned KATO version (parity_gate.py).

Development-set questions are refused unless ``--reported-run`` is given: by the plan they are asked once, after
the configuration is frozen.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import statistics
import sys
import time
from pathlib import Path

from kato_lm2 import data, rating, text
from kato_lm2.agent import Agent
from kato_lm2.config import Config
from kato_lm2.node import RestNode, RestPool
from kato_lm2.spans import Paragraph

DEPENDENT = re.compile(r"\b(he|she|his|her|him|they|their|them|this|these|those|the article|the passage|the paragraph|the text|the author)\b", re.I)


TUPLES = ("levels", "filter_pipeline")
NOT_RATINGS = ("answer_in_article", "dependent", "question_symbols", "answer_in_ensemble")


def read_config(text: str, base: Config | None = None) -> Config:
    """A configuration from JSON of the settings that differ from `base` (the starting values when not given)."""
    overrides = json.loads(text) if isinstance(text, str) else dict(text)
    for key in TUPLES:
        if key in overrides:
            overrides[key] = tuple(overrides[key])
    return dataclasses.replace(base or Config(), **overrides)


def make_nodes(config: Config, backend: str, url: str, name: str, sessions: int = 8):
    """The node of the one_node layout, or a node for each level: (node, nodes). A level's node is `name__level`."""
    def make(node_id, session):
        if backend == "in_process":
            from kato_lm2.inprocess import InProcessNode
            return InProcessNode(node_id, session)
        return RestPool(url, node_id, session, sessions) if sessions > 1 else RestNode(url, node_id, session)

    if config.layout == "one_node":
        return make(name, config.session()), {}
    return None, {level: make(f"{name}__{level}", config.session(level)) for level in config.levels}


def every(node, nodes) -> list:
    return [node] if node is not None else [nodes[level] for level in nodes]


def configure(node, nodes, config: Config) -> None:
    """Give the nodes the session settings of `config` (ranking key, thresholds, number of predictions)."""
    if node is not None:
        node.configure(**config.session())
    for level, level_node in nodes.items():
        level_node.configure(**config.session(level))


def load(articles_path: str, squad_path: str, n_articles: int = 0, max_paragraphs: int = 0):
    articles = data.load_articles(articles_path)
    if n_articles:
        articles = articles[:n_articles]
    if max_paragraphs:
        articles = [dataclasses.replace(a, paragraphs=a.paragraphs[:max_paragraphs]) for a in articles]
    titles = {a.title for a in articles}
    return articles, [q for q in data.load_questions(squad_path) if q.title in titles]


def teach(agent: Agent, articles) -> dict:
    config = agent.config
    if config.cut.startswith("entropy") and config.entropy_counts == "counting_pass":
        agent.count_first(articles)
    started = time.perf_counter()
    for article in articles:
        agent.learn(article)
    seconds = time.perf_counter() - started
    return {"learn_seconds": seconds, "spans_per_second": sum(agent.learned.values()) / max(seconds, 1e-9)}


def corpus_of(articles) -> tuple[dict, dict]:
    """Counts of the corpus, and each article's text in the normalised form the ratings search."""
    symbols = paragraphs = 0
    article_text = {}
    for article in articles:
        paragraphs += len(article.paragraphs)
        symbols += sum(len(Paragraph.of(block).tokens) for block in article.paragraphs)
        article_text[article.title] = " " + rating.normalize_answer(" ".join(article.paragraphs)) + " "
    return {"articles": len(articles), "paragraphs": paragraphs, "symbols": symbols}, article_text


def question_facts(q, article_text) -> dict:
    return {"answer_in_article": any((" " + rating.normalize_answer(r) + " ") in article_text[q.title]
                                     for r in q.references if rating.normalize_answer(r)),
            "dependent": bool(DEPENDENT.search(q.question)),
            "question_symbols": len(text.words(q.question))}


def record_of(q, row, ensemble, answers) -> dict:
    return {"id": q.id, **row, "ensemble": ensemble,
            "responses": [{"article": a.article, "paragraph": a.paragraph, "char_start": a.char_start,
                           "char_end": a.char_end, "level": a.level, "pattern": a.pattern, "places": a.places,
                           "metrics": a.metrics, "node": a.node, "via": a.via, "via_level": a.via_level}
                          for a in answers],
            "n_responses": len(answers)}


def summaries(rows) -> dict:
    def summary(selected):
        return rating.summarise([{k: v for k, v in r.items() if k not in NOT_RATINGS} for r in selected])

    return {
        "all": summary(rows),
        "answer_in_article": summary([r for r in rows if r["answer_in_article"]]),
        "answer_not_in_article": summary([r for r in rows if not r["answer_in_article"]]),
        "dependent": summary([r for r in rows if r["dependent"]]),
        "not_dependent": summary([r for r in rows if not r["dependent"]]),
    }


def timing_of(seconds) -> dict:
    return {"questions": len(seconds), "ask_seconds_mean": statistics.fmean(seconds) if seconds else None,
            "ask_seconds_median": statistics.median(seconds) if seconds else None,
            "ask_seconds_p90": sorted(seconds)[int(0.9 * len(seconds))] if seconds else None,
            "ask_seconds_max": max(seconds) if seconds else None}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--articles", required=True)
    parser.add_argument("--squad", required=True)
    parser.add_argument("--backend", choices=("rest", "in_process"), default="rest")
    parser.add_argument("--url", default="http://127.0.0.1:18000")
    parser.add_argument("--node", required=True)
    parser.add_argument("--n-articles", type=int, default=0, help="the first N articles in file order; 0 for all")
    parser.add_argument("--max-paragraphs", type=int, default=0, help="the first N paragraphs of each article; 0 for all")
    parser.add_argument("--n-questions", type=int, default=0, help="taken at a fixed stride; 0 for all")
    parser.add_argument("--config", default="{}", help="JSON of settings that differ from the starting values")
    parser.add_argument("--out", required=True)
    parser.add_argument("--sessions", type=int, default=8, help="sessions that learn in parallel; 1 for one at a time")
    parser.add_argument("--reuse", action="store_true", help="the nodes already hold these articles: do not learn again")
    parser.add_argument("--keep", action="store_true", help="leave the nodes as they are at the end")
    parser.add_argument("--reported-run", action="store_true", help="allow development-set questions")
    args = parser.parse_args(argv)

    if "dev" in Path(args.squad).name and not args.reported_run:
        parser.error("development-set questions are asked only in the reported run (--reported-run)")
    if args.reuse and args.backend == "in_process":
        parser.error("an in-process node holds nothing from an earlier run; --reuse needs a live KATO")
    config = read_config(args.config)
    articles, questions = load(args.articles, args.squad, args.n_articles, args.max_paragraphs)
    asked = data.stride_sample(questions, args.n_questions) if args.n_questions else questions

    node, nodes = make_nodes(config, args.backend, args.url, args.node, args.sessions)
    agent = Agent(node, config, nodes=nodes)
    timing = {}
    if args.reuse:
        for article in articles:
            agent.articles[article.title] = article
    else:
        for one in every(node, nodes):
            one.clear_all()
        timing.update(teach(agent, articles))

    corpus, article_text = corpus_of(articles)
    rows, records, seconds = [], [], []
    for q in asked:
        started = time.perf_counter()
        answers, ensemble = agent.ask(q.question)
        seconds.append(time.perf_counter() - started)
        row = rating.rate(q.references, q.title, [rating.Response(a.text, a.article) for a in answers], first=config.responses)
        row.update(question_facts(q, article_text))
        rows.append(row)
        records.append(record_of(q, row, ensemble, answers))

    counts = {level: nodes[level].count() for level in nodes} if nodes else node.count()
    results = {
        "kato": every(node, nodes)[0].info()["version"],
        "backend": args.backend,
        "config": config.as_dict(),
        "corpus": {**corpus, "spans_learned": dict(sorted(agent.learned.items())) if not args.reuse else None,
                   "patterns_in_node": counts},
        "questions_available": len(questions),
        "summary": summaries(rows),
        "questions": records,
    }
    timing.update(timing_of(seconds))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(results, sort_keys=True, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    out.with_suffix(".timing.json").write_text(json.dumps(timing, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    for one in every(node, nodes):
        if not args.keep:
            one.clear_all()
        one.close()
    print(json.dumps({"corpus": results["corpus"], "all": results["summary"]["all"], "timing": timing}, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
