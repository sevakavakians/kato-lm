"""Size of the flat overloaded store for the 489-article corpus, by span level.
Nominal cutter: the punctuation and function-word list used in the cut probe (about one gap in five). Counts only."""
import json, re, sys, hashlib
from collections import Counter
ART = sys.argv[1]
TOK = re.compile(r"\w+|[^\w\s]", re.UNICODE); WS = re.compile(r"\s+")
SENT = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]*[A-Z0-9])")
FUNC = set("""that which who whom whose where when while because although though if unless until since after before
and but or nor so yet in on at by for with from to into onto over under between among through during against
about as than including such""".split()); CLOSE = set(",;:)"); OPEN = set("(")
def segments(w):
    out, cur = [], []
    for i, x in enumerate(w):
        cur.append(x)
        if i < len(w) - 1 and (x in CLOSE or w[i+1] in OPEN or w[i+1].lower() in FUNC): out.append(cur); cur = []
    if cur: out.append(cur)
    return out
levels = ["segment", "merged segments", "sentence", "2 sentences", "3 sentences", "paragraph"]
npat = Counter(); nsym = Counter(); distinct = {l: set() for l in levels}; lens = {l: [] for l in levels}
def add(level, toks):
    if len(toks) < 2: return
    npat[level] += 1; nsym[level] += len(toks); lens[level].append(len(toks))
    distinct[level].add(hashlib.blake2b(" ".join(toks).encode(), digest_size=8).digest())
for split in ("train", "dev"):
    for line in open(f"{ART}/{split}.jsonl"):
        a = json.loads(line); body = a["text"].split("\n\n", 1)[1] if "\n\n" in a["text"] else a["text"]
        for block in body.split("\n\n"):
            block = WS.sub(" ", block).strip()
            if not block: continue
            ss = [TOK.findall(s) for s in SENT.split(block) if s.strip()]
            for w in ss:
                segs = segments(w)
                if len(segs) > 1:
                    for s in segs: add("segment", s)
                    cur = segs
                    while len(cur) > 2:                       # merge adjacent pairs until two halves remain
                        cur = [sum(cur[i:i+2], []) for i in range(0, len(cur), 2)]
                        if len(cur) > 1:
                            for s in cur: add("merged segments", s)
                add("sentence", w)
            for i in range(len(ss) - 1): add("2 sentences", ss[i] + ss[i+1])
            for i in range(len(ss) - 2): add("3 sentences", ss[i] + ss[i+1] + ss[i+2])
            if len(ss) > 3: add("paragraph", sum(ss, []))
def q(v, p): v = sorted(v); return v[min(len(v)-1, int(p*len(v)))]
print(f"{'level':18s} {'patterns':>10s} {'distinct':>10s} {'symbols stored':>15s} {'mean len':>8s} {'p90 len':>8s} {'max':>6s}")
for l in levels:
    print(f"{l:18s} {npat[l]:10,d} {len(distinct[l]):10,d} {nsym[l]:15,d} {nsym[l]/max(1,npat[l]):8.1f} {q(lens[l],.9):8d} {max(lens[l]):6d}")
print(f"{'total':18s} {sum(npat.values()):10,d} {sum(len(d) for d in distinct.values()):10,d} {sum(nsym.values()):15,d}")
