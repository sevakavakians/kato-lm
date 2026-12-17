"""Extract the Wikipedia articles of the SQuAD 1.1 training and development sets from DrQA's docs.db (dump of 2016-12-21).
Writes one JSON line per article to the workspace only. Deterministic; no random numbers."""
import json, sqlite3, sys, unicodedata, urllib.parse, hashlib
SQUAD, DB, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
RENAMED = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else {}
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
def lookup(title):
    t = urllib.parse.unquote(title).replace("_", " ")
    for cand in ([RENAMED[title]] if title in RENAMED else []) + [t, t[0].upper() + t[1:]]:
        r = con.execute("select id, text from documents where id=?", (unicodedata.normalize("NFD", cand),)).fetchone()
        if r: return r
    return None
report = {}
for split in ("train", "dev"):
    data = json.load(open(f"{SQUAD}/{split}-v1.1.json"))["data"]
    found, missing = 0, []
    with open(f"{OUT}/{split}.jsonl", "w") as f:
        for art in data:
            r = lookup(art["title"])
            if not r: missing.append(art["title"]); continue
            found += 1
            f.write(json.dumps({"squad_title": art["title"], "id": r[0], "text": r[1],
                                "sha256": hashlib.sha256(r[1].encode()).hexdigest()}, ensure_ascii=False) + "\n")
    report[split] = (len(data), found, missing)
    print(f"{split}: {found} of {len(data)} articles found; missing: {missing}")
