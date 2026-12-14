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

# python 2_edit_study.py make      -> one sheet per editor
# python 2_edit_study.py collect   -> ext_edited.csv from the filled sheets
import difflib
EDITORS = ["editor1", "editor2", "editor3"]   # at least 2
N = 100                                        # machine reviews to edit

def make():
    d = pd.read_csv("ext_commercial.csv")
    machine = d[(d.label == 1) & d.level.isin(["L0", "L1"])].sample(N, random_state=1).reset_index(drop=True)
    machine["item"] = range(len(machine))
    human = d[d.label == 0]
    machine.to_csv("edit_key.csv", index=False); human.to_csv("edit_human.csv", index=False)
    rows = {e: [] for e in EDITORS}
    for i, r in machine.iterrows():
        for shift, level in enumerate(["light", "heavy"]):     # never both to the same person
            rows[EDITORS[(i + shift) % len(EDITORS)]].append(dict(item=r["item"], edit_level=level, original=r.text, edited=""))
    for e, x in rows.items():
        pd.DataFrame(x).sample(frac=1, random_state=2).to_csv(f"sheet_{e}.csv", index=False, encoding="utf-8-sig")
        print(f"sheet_{e}.csv: {len(x)} reviews")

def collect():
    key = pd.read_csv("edit_key.csv").set_index("item")
    s = pd.concat([pd.read_csv(f"sheet_{e}.csv", encoding="utf-8-sig").assign(editor=e) for e in EDITORS])
    s["edited"] = s.edited.fillna("").str.strip()
    s["changed"] = [1 - difflib.SequenceMatcher(None, str(a).split(), str(b).split()).ratio() for a, b in zip(s.original, s.edited)]
    bad = s[(s.edited == "") | (s.changed == 0)]
    if len(bad): print("Not done or unchanged, left out:"); print(bad[["editor", "item", "edit_level"]].to_string(index=False))
    s = s.drop(bad.index)
    full = s.groupby("item").edit_level.nunique(); full = full[full == 2].index    # same reviews at all 3 levels
    s = s[s["item"].isin(full)]
    print("Average share of words changed:"); print(s.groupby("edit_level").changed.mean().round(2))
    def row(text, label, gen, level, group): return dict(text=text, label=label, source="edit_study", generator=gen, split="test", edit_level=level, group=group)
    out = [row(key.at[i, "text"], 1, key.at[i, "generator"], "none", key.at[i, "group"]) for i in full]
    out += [row(r.edited, 1, key.at[r["item"], "generator"], r.edit_level, key.at[r["item"], "group"]) for _, r in s.iterrows()]
    out += [row(r.text, 0, "human", "none", r["group"]) for _, r in pd.read_csv("edit_human.csv").iterrows()]
    out = pd.DataFrame(out); out = out[~out.text.map(clean_text).duplicated()]
    out.to_csv("ext_edited.csv", index=False)
    print("ext_edited.csv"); print(out.groupby(["label", "edit_level"]).size())

{"make": make, "collect": collect}[sys.argv[1]]()
