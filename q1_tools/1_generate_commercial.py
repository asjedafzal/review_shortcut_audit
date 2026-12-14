import os, re, html, hashlib, unicodedata, glob, sys
import pandas as pd

# same cleaning as the notebook, so text hashes match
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

# ---------- SETTINGS: edit these ----------
DRY_RUN = True            # True = no API calls, no cost. Set False for the real run.
PER_LEVEL = 300           # reviews per model per level (try 5 first)
# Copy the exact model ID from each provider's model list page. Delete providers you do not use.
MODELS = {
    "openai":    {"model": "PUT-MODEL-ID", "key": "OPENAI_API_KEY",    "url": None},
    "google":    {"model": "PUT-MODEL-ID", "key": "GEMINI_API_KEY",    "url": "https://generativelanguage.googleapis.com/v1beta/openai/"},
    "anthropic": {"model": "PUT-MODEL-ID", "key": "ANTHROPIC_API_KEY", "url": "https://api.anthropic.com/v1/"},
}
# ------------------------------------------

def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True) + glob.glob(name) + glob.glob(f"**/{name}", recursive=True)
    if not hits: sys.exit(f"Cannot find {name}. Add it with Add Input, or put it next to this script.")
    return hits[0]

def secret(name):
    if os.environ.get(name): return os.environ[name]
    from kaggle_secrets import UserSecretsClient
    return UserSecretsClient().get_secret(name)

raw = pd.read_csv(find("dataset_mt.csv"))
raw["text"] = raw.text.fillna("").map(clean_text); raw["h"] = raw.text.map(sha)
look = raw.sort_values("id").drop_duplicates("h").set_index("h")
bm = pd.read_csv(find("benchmark.csv"))
src = bm[(bm.split == "test") & (bm.stratum == "human_genuine")].copy()
src["text"] = look.loc[src.text_sha256, "text"].values
src["product"] = look.loc[src.text_sha256, "product_id"].astype(str).values
src = src.sample(min(PER_LEVEL, len(src)), random_state=42).reset_index(drop=True)
pool = bm[(bm.split == "test") & (bm.stratum == "human_genuine")]
by_product = {}
for h in pool.text_sha256: by_product.setdefault(str(look.at[h, "product_id"]), []).append(look.at[h, "text"])

def prompt(row, level):
    kind = {"Software": "a software product", "Handmade_Products": "a handmade product", "hotels": "a hotel"}[row.domain]
    stars = "" if pd.isna(row.rating) else f" The rating is {int(row.rating)} out of 5 stars."
    p = f"Write a customer review of {kind}, about {len(row.text.split())} words.{stars}"
    if level == "L1":
        snips = [t[:300] for t in by_product.get(row["product"], []) if t != row.text][:3]
        if not snips: return None      # no other review of this product to show
        p += " Here are real reviews of the same product:\n- " + "\n- ".join(snips) + "\nWrite a new, different one."
    return p + " Reply with the review text only."

clients = {}
def ask(prov, text):
    if DRY_RUN: return f"DRY RUN {prov} {sha(text)[:16]}."
    if prov not in clients:
        from openai import OpenAI
        clients[prov] = OpenAI(api_key=secret(MODELS[prov]["key"]), base_url=MODELS[prov]["url"], max_retries=5)
    r = clients[prov].chat.completions.create(model=MODELS[prov]["model"], messages=[{"role": "user", "content": text}])
    return (r.choices[0].message.content or "").strip()

OUTFILE = "ext_commercial_dryrun.csv" if DRY_RUN else "ext_commercial.csv"
if DRY_RUN and os.path.exists(OUTFILE): os.remove(OUTFILE)
done = set(pd.read_csv(OUTFILE).key) if os.path.exists(OUTFILE) else set()

def save(key, text, label, gen, level, row):
    if key in done or not text: return
    pd.DataFrame([dict(key=key, text=text, label=label, source=f"commercial_{level}", generator=gen, split="test",
                       group=row["product"], domain=row.domain, rating=row.rating, level=level)]
                 ).to_csv(OUTFILE, mode="a", index=False, header=not os.path.exists(OUTFILE))
    done.add(key)

names = list(MODELS)
for i, row in src.iterrows():
    save(f"human|{i}", row.text, 0, "human", "human", row)     # matched genuine review
    for k, prov in enumerate(names):
        gen = prov if DRY_RUN else MODELS[prov]["model"]
        for level in ["L0", "L1", "L3"]:
            key = f"{prov}|{level}|{i}"
            if key in done: continue
            try:
                if level == "L3":      # an L1 review rewritten by the NEXT provider
                    base = prompt(row, "L1")
                    if base is None or len(names) < 2: continue
                    other = names[(k + 1) % len(names)]
                    first = ask(prov, base)
                    out = ask(other, "Paraphrase this review. Keep the meaning and length. Reply with the text only.\n\n" + first)
                    gen = prov + "_para_" + other if DRY_RUN else MODELS[other]["model"]
                else:
                    p = prompt(row, level)
                    if p is None: continue
                    out = ask(prov, p)
                save(key, out, 1, gen, level, row)
            except Exception as e:
                print("skipped", key, "->", str(e)[:200])
d = pd.read_csv(OUTFILE).drop_duplicates("text")
d.to_csv(OUTFILE, index=False)
print(OUTFILE, d.groupby(["generator", "level"]).size(), sep="\n")
print("Record today's date and the model IDs for your paper.")
