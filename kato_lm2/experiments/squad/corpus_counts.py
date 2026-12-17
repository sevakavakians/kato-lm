"""What the SQuAD 1.1 questions can find in the full-article corpus (DrQA dump of 2016-12-21).
Counts only; deterministic; nothing is learned and nothing goes through KATO."""
import json, re, string, sys, statistics as st
SQUAD, ART = sys.argv[1], sys.argv[2]
TOK = re.compile(r"\w+|[^\w\s]", re.UNICODE)
WS = re.compile(r"\s+")
SENT = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]*[A-Z0-9])")
def norm(s): return WS.sub(" ", s).strip()
def sents(t): return [s for s in SENT.split(t) if s.strip()]
PUN = set(string.punctuation)
def squad_norm(s):                      # the official evaluation script's normalisation
    s = "".join(ch for ch in s.lower() if ch not in PUN)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())
DEP = re.compile(r"\b(he|she|his|her|him|hers|they|their|them|it|its|this|these|those|that year|the article|the passage|the paragraph|the text|the author)\b", re.I)
DEP2 = re.compile(r"\b(he|she|his|her|him|they|their|them|this|these|those|the article|the passage|the paragraph|the text|the author)\b", re.I)
out = {}
for split in ("train", "dev"):
    arts = {json.loads(l)["squad_title"]: json.loads(l) for l in open(f"{ART}/{split}.jsonl")}
    data = json.load(open(f"{SQUAD}/{split}-v1.1.json"))["data"]
    A = dict(chars=[], symbols=[], blocks=[], sents=[], squad_chars=[], par_total=0, par_verb=0, sen_total=0, sen_verb=0)
    Q = dict(n=0, no_article=0, exact=0, normed=0, evidence=0, dep=0, dep2=0, exact_nodep=0, n_nodep=0)
    for art in data:
        a = arts.get(art["title"])
        nq = sum(len(p["qas"]) for p in art["paragraphs"])
        if a is None:
            Q["n"] += nq; Q["no_article"] += nq; continue
        body = a["text"].split("\n\n", 1)[1] if "\n\n" in a["text"] else a["text"]
        text = norm(body); ntext = " " + squad_norm(body) + " "
        blocks = [b for b in body.split("\n\n") if b.strip()]
        A["chars"].append(len(text)); A["symbols"].append(len(TOK.findall(text))); A["blocks"].append(len(blocks))
        A["sents"].append(sum(len(sents(norm(b))) for b in blocks))
        A["squad_chars"].append(sum(len(norm(p["context"])) for p in art["paragraphs"]))
        for p in art["paragraphs"]:
            c = norm(p["context"]); A["par_total"] += 1; A["par_verb"] += c in text
            ss = [s for s in sents(c) if len(s) > 30]
            A["sen_total"] += len(ss); A["sen_verb"] += sum(s in text for s in ss)
            for qa in p["qas"]:
                Q["n"] += 1
                refs = {r["text"] for r in qa["answers"]}
                ex = any(norm(r) in text for r in refs)
                nm = any((" " + squad_norm(r) + " ") in ntext for r in refs if squad_norm(r))
                Q["exact"] += ex; Q["normed"] += nm
                g = qa["answers"][0]; ctx = p["context"]
                # the sentence of the paragraph that holds the first reference answer
                st_, en_ = g["answer_start"], g["answer_start"] + len(g["text"])
                lo = max(ctx.rfind(". ", 0, st_), ctx.rfind("? ", 0, st_), ctx.rfind("! ", 0, st_)); lo = 0 if lo < 0 else lo + 2
                his = [x for x in (ctx.find(". ", en_), ctx.find("? ", en_), ctx.find("! ", en_)) if x >= 0]; hi = min(his) + 1 if his else len(ctx)
                Q["evidence"] += norm(ctx[lo:hi]) in text
                d = bool(DEP.search(qa["question"])); d2 = bool(DEP2.search(qa["question"]))
                Q["dep"] += d; Q["dep2"] += d2
                if not d2: Q["n_nodep"] += 1; Q["exact_nodep"] += nm
    out[split] = (A, Q)
    n = len(A["chars"])
    print(f"\n== {split}: {n} articles")
    print(f"article text: chars total {sum(A['chars']):,} mean {st.mean(A['chars']):,.0f} median {st.median(A['chars']):,.0f} max {max(A['chars']):,}")
    print(f"              symbols total {sum(A['symbols']):,} mean {st.mean(A['symbols']):,.0f}; paragraphs total {sum(A['blocks']):,}; sentences total {sum(A['sents']):,}")
    print(f"SQuAD paragraph chars / article chars: overall {sum(A['squad_chars'])/sum(A['chars']):.1%}; per article median {st.median([s/c for s,c in zip(A['squad_chars'],A['chars'])]):.1%}")
    print(f"SQuAD paragraphs found verbatim: {A['par_verb']:,}/{A['par_total']:,} = {A['par_verb']/A['par_total']:.1%}; SQuAD sentences verbatim: {A['sen_verb']:,}/{A['sen_total']:,} = {A['sen_verb']/A['sen_total']:.1%}")
    print(f"questions {Q['n']:,}; article absent {Q['no_article']:,}")
    m = Q["n"]
    print(f"  a reference answer occurs in its article: exact string {Q['exact']:,} = {Q['exact']/m:.1%}; after official normalisation {Q['normed']:,} = {Q['normed']/m:.1%}")
    print(f"  the answer's own sentence occurs verbatim in the article: {Q['evidence']:,} = {Q['evidence']/m:.1%}")
    print(f"  question holds a pronoun or demonstrative: with 'it/its' {Q['dep']:,} = {Q['dep']/m:.1%}; without 'it/its' {Q['dep2']:,} = {Q['dep2']/m:.1%}")
json.dump({k: {"articles": {kk: (vv if not isinstance(vv, list) else sum(vv)) for kk, vv in v[0].items()}, "questions": v[1]} for k, v in out.items()}, open(sys.argv[3] if len(sys.argv) > 3 else "corpus_counts.json", "w"), indent=1)
