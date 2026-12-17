"""Resolve SQuAD titles that have no article of the same name in the 2016-12-21 dump (page moves).
A candidate is accepted on content: the share of the SQuAD article's sentences found verbatim in its text."""
import json, re, sqlite3, sys, unicodedata, urllib.parse
SQUAD, DB = sys.argv[1], sys.argv[2]
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
WS = re.compile(r"\s+")
def norm(s): return WS.sub(" ", s).strip()
missing = {"train": ['Financial_crisis_of_2007%E2%80%9308', 'Cardinal_(Catholicism)', 'Sony_Music_Entertainment',
                     'List_of_numbered_streets_in_Manhattan', 'Mary_(mother_of_Jesus)', 'Multiracial_American', 'Endangered_Species_Act'],
           "dev": ['Sky_(United_Kingdom)']}
keys = {'Financial_crisis_of_2007%E2%80%9308': ["Financial crisis of 2007"], 'Cardinal_(Catholicism)': ["Cardinal (Cath"],
        'Sony_Music_Entertainment': ["Sony Music"], 'List_of_numbered_streets_in_Manhattan': ["numbered streets in Manhattan", "streets in Manhattan"],
        'Mary_(mother_of_Jesus)': ["Mary, mother of Jesus", "Mary (mother", "Mary, Mother"], 'Multiracial_American': ["Multiracial American"],
        'Endangered_Species_Act': ["Endangered Species Act"], 'Sky_(United_Kingdom)': ["Sky UK", "Sky (United", "Sky plc", "British Sky Broadcasting"]}
ids = [r[0] for r in con.execute("select id from documents")]
print("ids scanned:", len(ids))
out = {}
for split, titles in missing.items():
    data = {a["title"]: a for a in json.load(open(f"{SQUAD}/{split}-v1.1.json"))["data"]}
    for t in titles:
        sents = [s for p in data[t]["paragraphs"] for s in re.split(r"(?<=[.!?])\s+", norm(p["context"])) if len(s) > 30]
        cands = [i for i in ids if any(unicodedata.normalize("NFD", k).lower() in i.lower() for k in keys[t])]
        best = []
        for c in cands[:60]:
            text = norm(con.execute("select text from documents where id=?", (c,)).fetchone()[0])
            best.append((sum(s in text for s in sents) / len(sents), c, len(text)))
        best.sort(reverse=True)
        print(f"\n{split} {urllib.parse.unquote(t)}: {len(sents)} SQuAD sentences; candidates {len(cands)}")
        for sc, c, n in best[:4]: print(f"   {sc:6.1%}  {c!r}  ({n:,} chars)")
        if best and best[0][0] >= 0.25: out[t] = best[0][1]
json.dump(out, open(sys.argv[3] if len(sys.argv) > 3 else "renamed_titles.json", "w"), ensure_ascii=False, indent=1)
print("\naccepted:", out)
