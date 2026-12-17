"""Learn full articles into one KATO node, ask SQuAD's questions with nothing else supplied, and rate the responses.

    python -m kato_lm2.experiments.squad.run --articles train.jsonl --squad train-v1.1.json \\
        --url http://127.0.0.1:18000 --node kato_lm2_screen --n-articles 2 --n-questions 200 --out results/smoke

Two files are written. ``<out>.json`` holds the configuration, the counts and, for every question, its ratings and
the source of each response. It holds no question, answer or article text, and it is the same bytes on every run.
``<out>.timing.json`` holds the clock times, which are not.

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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--articles", required=True)
    parser.add_argument("--squad", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:18000")
    parser.add_argument("--node", required=True)
    parser.add_argument("--n-articles", type=int, default=0, help="the first N articles in file order; 0 for all")
    parser.add_argument("--max-paragraphs", type=int, default=0, help="the first N paragraphs of each article; 0 for all")
    parser.add_argument("--n-questions", type=int, default=0, help="taken at a fixed stride; 0 for all")
    parser.add_argument("--config", default="{}", help="JSON of settings that differ from the starting values")
    parser.add_argument("--out", required=True)
    parser.add_argument("--sessions", type=int, default=8, help="sessions that learn in parallel; 1 for one at a time")
    parser.add_argument("--reuse", action="store_true", help="the node already holds these articles: do not learn again")
    parser.add_argument("--keep", action="store_true", help="leave the node as it is at the end")
    parser.add_argument("--reported-run", action="store_true", help="allow development-set questions")
    args = parser.parse_args(argv)

    if "dev" in Path(args.squad).name and not args.reported_run:
        parser.error("development-set questions are asked only in the reported run (--reported-run)")
    overrides = json.loads(args.config)
    for key in ("levels", "filter_pipeline"):
        if key in overrides:
            overrides[key] = tuple(overrides[key])
    config = dataclasses.replace(Config(), **overrides)

    articles = data.load_articles(args.articles)
    if args.n_articles:
        articles = articles[:args.n_articles]
    if args.max_paragraphs:
        articles = [dataclasses.replace(a, paragraphs=a.paragraphs[:args.max_paragraphs]) for a in articles]
    titles = {a.title for a in articles}
    questions = [q for q in data.load_questions(args.squad) if q.title in titles]
    asked = data.stride_sample(questions, args.n_questions) if args.n_questions else questions

    node = (RestPool(args.url, args.node, config.session(), args.sessions) if args.sessions > 1
            else RestNode(args.url, args.node, config.session()))
    agent = Agent(node, config)
    timing = {}
    if args.reuse:
        for article in articles:
            agent.articles[article.title] = article
    else:
        node.clear_all()
        if config.cut.startswith("entropy") and config.entropy_counts == "counting_pass":
            agent.count_first(articles)
        started = time.perf_counter()
        for article in articles:
            agent.learn(article)
        timing["learn_seconds"] = time.perf_counter() - started
        timing["spans_per_second"] = sum(agent.learned.values()) / max(timing["learn_seconds"], 1e-9)

    symbols = paragraphs = 0
    article_text = {}
    for article in articles:
        paragraphs += len(article.paragraphs)
        symbols += sum(len(Paragraph.of(block).tokens) for block in article.paragraphs)
        article_text[article.title] = " " + rating.normalize_answer(" ".join(article.paragraphs)) + " "

    rows, records, seconds = [], [], []
    for q in asked:
        started = time.perf_counter()
        answers, ensemble = agent.ask(q.question)
        seconds.append(time.perf_counter() - started)
        row = rating.rate(q.references, q.title, [rating.Response(a.text, a.article) for a in answers], first=config.responses)
        row["answer_in_article"] = any((" " + rating.normalize_answer(r) + " ") in article_text[q.title]
                                       for r in q.references if rating.normalize_answer(r))
        row["dependent"] = bool(DEPENDENT.search(q.question))
        row["question_symbols"] = len(text.words(q.question))
        rows.append(row)
        records.append({
            "id": q.id, **row, "ensemble": ensemble,
            "responses": [{"article": a.article, "paragraph": a.paragraph, "char_start": a.char_start, "char_end": a.char_end,
                           "level": a.level, "pattern": a.pattern, "places": a.places, "metrics": a.metrics} for a in answers],
            "n_responses": len(answers)})

    def summary(selected):
        return rating.summarise([{k: v for k, v in r.items() if k not in ("answer_in_article", "dependent", "question_symbols")}
                                 for r in selected])

    results = {
        "kato": node.info()["version"],
        "config": config.as_dict(),
        "corpus": {"articles": len(articles), "paragraphs": paragraphs, "symbols": symbols,
                   "spans_learned": dict(sorted(agent.learned.items())) if not args.reuse else None,
                   "patterns_in_node": node.count()},
        "questions_available": len(questions),
        "summary": {
            "all": summary(rows),
            "answer_in_article": summary([r for r in rows if r["answer_in_article"]]),
            "answer_not_in_article": summary([r for r in rows if not r["answer_in_article"]]),
            "dependent": summary([r for r in rows if r["dependent"]]),
            "not_dependent": summary([r for r in rows if not r["dependent"]]),
        },
        "questions": records,
    }
    timing.update({"questions": len(asked), "ask_seconds_mean": statistics.fmean(seconds) if seconds else None,
                   "ask_seconds_median": statistics.median(seconds) if seconds else None,
                   "ask_seconds_p90": sorted(seconds)[int(0.9 * len(seconds))] if seconds else None,
                   "ask_seconds_max": max(seconds) if seconds else None})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(results, sort_keys=True, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    out.with_suffix(".timing.json").write_text(json.dumps(timing, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    if not args.keep:
        node.clear_all()
    node.close()
    print(json.dumps({"corpus": results["corpus"], "all": results["summary"]["all"], "timing": timing}, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
