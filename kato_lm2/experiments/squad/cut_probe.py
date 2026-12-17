"""First probe of segment-cut rules on SQuAD 1.1 TRAINING paragraphs (dev untouched).
Counts come from the training paragraphs themselves. No random numbers: 'chance' is analytic."""
import json, re, sys, math
from collections import Counter, defaultdict
D = sys.argv[1]
data = json.load(open(f"{D}/train-v1.1.json"))["data"]
TOK = re.compile(r"\w+|[^\w\s]", re.UNICODE)          # word-and-punctuation rule, case kept
SENT = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]*[A-Z0-9])")
def sents(text):
    out, start = [], 0
    for m in SENT.finditer(text):
        out.append((start, m.start())); start = m.end()
    out.append((start, len(text)))
    return [(a, b) for a, b in out if text[a:b].strip()]
def toks(text, a, b):
    return [(m.group(), a + m.start(), a + m.end()) for m in TOK.finditer(text[a:b])]

# ---- counts of what follows / precedes each symbol, inside sentences
fol, pre = defaultdict(Counter), defaultdict(Counter)
S = []   # (paragraph, tokens-with-offsets)
for art in data:
    for p in art["paragraphs"]:
        c = p["context"]; p["_s"] = []
        for a, b in sents(c):
            t = toks(c, a, b)
            if not t: continue
            p["_s"].append(t); S.append(t)
            w = [x[0] for x in t]
            for i in range(len(w) - 1):
                fol[w[i]][w[i+1]] += 1; pre[w[i+1]][w[i]] += 1
def H(cnt):
    n = sum(cnt.values())
    return -sum(v/n * math.log2(v/n) for v in cnt.values()) if n else 0.0
Hf = {w: H(c) for w, c in fol.items()}
Hb = {w: H(c) for w, c in pre.items()}
ntok = sum(len(t) for t in S); ngap = sum(len(t) - 1 for t in S)
print(f"sentences {len(S)}  symbols {ntok}  gaps {ngap}  distinct symbols {len(set(Hf)|set(Hb))}")

FUNC = set("""that which who whom whose where when while because although though if unless until since after before
and but or nor so yet in on at by for with from to into onto over under between among through during against
about as than including such""".split())
CLOSE = set(",;:)"); OPEN = set("(")
def score_f(w, i): return Hf.get(w[i], 0.0)                       # what follows the symbol before the gap
def score_b(w, i): return Hb.get(w[i+1], 0.0)                     # what precedes the symbol after the gap
def score_m(w, i): return min(score_f(w, i), score_b(w, i))       # both sides uncertain
def quantile_threshold(score, rate):
    v = sorted(score([x[0] for x in t], i) for t in S for i in range(len(t) - 1))
    return v[int((1 - rate) * len(v))]
def cut_fixed(w, n=5): return {i for i in range(len(w) - 1) if (i + 1) % n == 0}
def cut_rule(w):
    return {i for i in range(len(w) - 1) if w[i] in CLOSE or w[i+1] in OPEN or w[i+1].lower() in FUNC}
def cut_thr(score, th): return lambda w: {i for i in range(len(w) - 1) if score(w, i) >= th}

RATE = 0.20
rules = {"fixed length 5 (kato-lm)": cut_fixed,
         "punctuation + function-word list": cut_rule}
for name, sc in (("entropy, forward only", score_f), ("entropy, backward only", score_b), ("entropy, both sides (min)", score_m)):
    rules[name + " @20%"] = cut_thr(sc, quantile_threshold(sc, RATE))
rr = sum(len(cut_rule([x[0] for x in t])) for t in S) / ngap
for name, sc in (("entropy, backward only", score_b), ("entropy, both sides (min)", score_m)):
    rules[name + " @list-rule rate"] = cut_thr(sc, quantile_threshold(sc, rr))

# ---- answers: first gold answer of every training question that lies inside one sentence
ans = []
for art in data:
    for p in art["paragraphs"]:
        for qa in p["qas"]:
            a = qa["answers"][0]; s, e = a["answer_start"], a["answer_start"] + len(a["text"])
            for t in p["_s"]:
                if t[0][1] <= s and e <= t[-1][2]:
                    idx = [i for i, x in enumerate(t) if x[1] < e and x[2] > s]
                    if idx: ans.append(([x[0] for x in t], idx[0], idx[-1]))
                    break
print(f"answers used {len(ans)} of 87599")
print(f"\n{'rule':42s} {'gaps cut':>8s} {'mean seg':>8s} | {'whole':>6s} {'chance':>6s} | {'exact':>6s} {'chance':>6s} {'ratio':>5s}")
results = {}
for name, f in rules.items():
    ncut = sum(len(f([x[0] for x in t])) for t in S); r = ncut / ngap
    whole = exact = cw = ce = 0.0
    for w, i, j in ans:
        cuts = f(w)
        inside = any(g in cuts for g in range(i, j))
        left = i == 0 or (i - 1) in cuts; right = j == len(w) - 1 or j in cuts
        whole += not inside; exact += (not inside) and left and right
        k = j - i
        pw = (1 - r) ** k; cw += pw
        ce += pw * (1 if i == 0 else r) * (1 if j == len(w) - 1 else r)
    n = len(ans)
    print(f"{name:42s} {r:8.1%} {ntok/(ncut+len(S)):8.2f} | {whole/n:6.1%} {cw/n:6.1%} | {exact/n:6.1%} {ce/n:6.1%} {exact/ce:5.2f}")
    results[name] = dict(gaps_cut=r, mean_segment=ntok/(ncut+len(S)), answers=n, kept_whole=whole/n, kept_whole_chance=cw/n, exactly_one_piece=exact/n, exactly_one_piece_chance=ce/n)

# ---- worked example: the user's sentence, with counts from the SQuAD training paragraphs
ex = "Here is a sentence that is very long and can be parsed in multiple lengths."
w = TOK.findall(ex)
print("\nworked example (bits):")
for i in range(len(w) - 1):
    print(f"  {w[i]:>9s} | {w[i+1]:<9s} forward {score_f(w,i):5.2f}  backward {score_b(w,i):5.2f}  min {score_m(w,i):5.2f}  seen: {sum(fol[w[i]].values())}/{sum(pre[w[i+1]].values())}")
for name in rules:
    c = rules[name](w); out = []
    for i, x in enumerate(w):
        out.append(x)
        if i in c: out.append("|")
    print(f"  {name:42s} {' '.join(out)}")

if len(sys.argv) > 2:
    json.dump(dict(sentences=len(S), symbols=ntok, gaps=ngap, rules=results), open(sys.argv[2], "w"), indent=1)
