import sys, re, html, hashlib, unicodedata
import pandas as pd

def normalise(t):
    t = html.unescape(str(t)); t = re.sub(r"<br\s*/?>|</?[a-zA-Z][^>]{0,40}>", " ", t)
    t = unicodedata.normalize("NFKC", t)
    for a, b in {"\u2018":"'", "\u2019":"'", "\u201c":'"', "\u201d":'"', "\u2013":"-", "\u2014":"-", "\u2026":"..."}.items(): t = t.replace(a, b)
    t = re.sub(r"\*\*|__|^#{1,6}\s*|^-{3,}\s*$", " ", t, flags=re.M)
    t = re.sub("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]", "", t)
    return re.sub(r"\s+", " ", t).strip()

def trim(t):
    if re.search(r"[.!?][\"')\]]*$", t): return t
    m = list(re.finditer(r"[.!?][\"')\]]*(?=\s)", t))
    return t[:m[-1].end()] if m and m[-1].end() >= 0.4 * len(t) else t

def clean_text(t): return trim(normalise(t))

def sha(t): return hashlib.sha256(t.encode()).hexdigest()

# usage: python rebuild_text.py benchmark.csv licensed_source.csv out.csv
b = pd.read_csv(sys.argv[1]); s = pd.read_csv(sys.argv[2])
look = {sha(t): t for t in s.text.fillna("").map(clean_text)}
b["text"] = b.text_sha256.map(look); missing = int(b.text.isna().sum()); b.to_csv(sys.argv[3], index=False)
print("rows", len(b), "missing", missing); sys.exit(1 if missing else 0)
