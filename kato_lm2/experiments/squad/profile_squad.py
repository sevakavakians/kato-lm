import json, re, sys, statistics as st
from collections import Counter
D = sys.argv[1]
def load(name):
    return json.load(open(f"{D}/{name}"))["data"]
PUNCT = re.compile(r"([^\w\s])", re.UNICODE)
def words(text):
    # word-and-punctuation rule: every punctuation character is its own symbol, rest split on whitespace
    return PUNCT.sub(r" \1 ", text).split()
SENT = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]*[A-Z0-9])")
def sentences(text):
    out, start = [], 0
    for m in SENT.finditer(text):
        out.append((start, m.start())); start = m.end()
    out.append((start, len(text)))
    return [(a, b) for a, b in out if text[a:b].strip()]
def q(v, p):
    v = sorted(v); return v[min(len(v)-1, int(p*len(v)))]
def prof(name):
    data = load(name)
    paras = [p for a in data for p in a["paragraphs"]]
    qas = [(p, qa) for p in paras for qa in p["qas"]]
    pw = [len(words(p["context"])) for p in paras]
    ns, sw = [], []
    for p in paras:
        ss = sentences(p["context"]); ns.append(len(ss))
        sw += [len(words(p["context"][a:b])) for a, b in ss]
    ql = [len(words(qa["question"])) for _, qa in qas]
    al, within, tot = [], 0, 0
    unans = 0
    for p, qa in qas:
        if qa.get("is_impossible"): unans += 1; continue
        a = qa["answers"][0]; s, e = a["answer_start"], a["answer_start"] + len(a["text"])
        al.append(len(words(a["text"]))); tot += 1
        if any(x <= s and e <= y for x, y in sentences(p["context"])): within += 1
    print(f"\n== {name}")
    print(f"articles {len(data)}  paragraphs {len(paras)}  questions {len(qas)}  unanswerable {unans}")
    print(f"paragraph words: mean {st.mean(pw):.1f} median {st.median(pw)} p90 {q(pw,.9)} max {max(pw)}  total {sum(pw)}")
    print(f"sentences/paragraph: mean {st.mean(ns):.2f} median {st.median(ns)} p90 {q(ns,.9)}  total sentences {sum(ns)}")
    print(f"sentence words: mean {st.mean(sw):.1f} median {st.median(sw)} p90 {q(sw,.9)} max {max(sw)}")
    print(f"question words: mean {st.mean(ql):.1f} median {st.median(ql)} p90 {q(ql,.9)}")
    print(f"answer words (first gold): mean {st.mean(al):.2f} median {st.median(al)} p90 {q(al,.9)};  <=3 words {sum(x<=3 for x in al)/len(al):.3f}  <=5 words {sum(x<=5 for x in al)/len(al):.3f}")
    print(f"first gold answer inside one sentence (regex splitter): {within}/{tot} = {within/tot:.4f}")
    return {a["title"] for a in data}
t = prof("train-v1.1.json"); d = prof("dev-v1.1.json")
print("\ntitles shared by train and dev v1.1:", len(t & d))
t2 = prof("train-v2.0.json"); d2 = prof("dev-v2.0.json")
print("\ntitles shared by train and dev v2.0:", len(t2 & d2), "| dev v2.0 titles subset of dev v1.1:", d2 <= d, len(d2), len(d))
