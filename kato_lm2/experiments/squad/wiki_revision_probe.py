"""Feasibility probe: how much of SQuAD's paragraph text is found verbatim in a dated revision of the same Wikipedia article.
Usage: wiki_revision_probe.py <dev-v1.1.json> <date,date,...> <title> [<title> ...]
Wikipedia's interface limited the workspace to about one request per 40 seconds, so this was run once, on two articles
(results/wiki_revision_probe.txt). It led to the choice of the DrQA dump as the source of full articles. Nothing is stored."""
import json, re, sys, time, html, urllib.request, urllib.parse, urllib.error
UA = {"User-Agent": "kato-lm-squad-feasibility-probe/0.1 (https://github.com/sevakavakians/kato-lm; research)"}
API = "https://en.wikipedia.org/w/api.php"
def api(**kw):
    kw["format"] = "json"; kw["formatversion"] = "2"; kw["maxlag"] = "5"
    req = urllib.request.Request(API + "?" + urllib.parse.urlencode(kw), headers=UA)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60) as r: return json.load(r)
        except urllib.error.HTTPError as e:
            ra = e.headers.get("Retry-After")
            time.sleep(min(60, int(ra) if ra and ra.isdigit() else 20 * (attempt + 1)))
    return None
TAG = re.compile(r"<[^>]+>"); WS = re.compile(r"\s+")
REF = re.compile(r"\[\s*(?:\d+|[a-z]|note \d+|citation needed|nb \d+)\s*\]", re.I)
def norm(s): return WS.sub(" ", REF.sub("", s.replace("\xa0", " "))).strip()
def page_text(oldid):
    r = api(action="parse", oldid=oldid, prop="text", disabletoc="1")
    if not r: return None
    h = re.sub(r"<(style|script|table|sup)[^>]*>.*?</\1>", " ", r["parse"]["text"], flags=re.S)
    blocks = re.findall(r"<(p|li|h[1-6]|dd|blockquote)[^>]*>(.*?)</\1>", h, flags=re.S)
    return [x for x in (norm(html.unescape(TAG.sub("", b))) for _, b in blocks) if x]
squad = {a["title"]: [p["context"] for p in a["paragraphs"]] for a in json.load(open(sys.argv[1]))["data"]}
for title in sys.argv[3:]:
    ctx = [norm(c) for c in squad[title]]
    print(f"== {title}: {len(ctx)} SQuAD paragraphs, {sum(len(c) for c in ctx):,} characters", flush=True)
    for when in sys.argv[2].split(","):
        time.sleep(10)
        r = api(action="query", prop="revisions", titles=title.replace("_", " "), rvlimit="1", rvprop="ids|timestamp|size",
                redirects="1", rvstart=when + "T00:00:00Z", rvdir="older")
        if not r: print("  gave up"); break
        rev = r["query"]["pages"][0]["revisions"][0]
        time.sleep(10)
        blocks = page_text(rev["revid"])
        if blocks is None: print("  gave up"); break
        text = "\n".join(blocks); allchars = sum(len(b) for b in blocks)
        found = [c for c in ctx if c in text]
        print(f"  {when} rev {rev['revid']} {rev['timestamp'][:10]} | article text {allchars:,} chars in {len(blocks)} blocks"
              f" | SQuAD paragraphs verbatim {len(found)}/{len(ctx)} = {len(found)/len(ctx):.1%}"
              f" | SQuAD chars / article chars {sum(len(c) for c in ctx)/allchars:.1%}", flush=True)
