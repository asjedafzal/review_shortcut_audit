# %%
import os, re, gc, json, glob, html, random, shutil, hashlib, inspect, zipfile, unicodedata
import numpy as np, pandas as pd, requests, torch
import matplotlib; import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, accuracy_score, roc_curve, precision_recall_curve
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM,
                          get_linear_schedule_with_warmup)

E = os.environ.get
def find(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True) + glob.glob(pattern))
    return hits[0] if hits else ""

CONFIG = dict(
    # required inputs
    DATA_CSV=E("DATA_CSV") or find("dataset_mt.csv"),
    PREV_RUN=E("PREV_RUN") or find("trace_q_outputs.zip") or os.path.dirname(os.path.dirname(find("release/benchmark.csv"))),
    OUT=E("OUT", "/kaggle/working/final"),
    # Q1 extension files (CSV: text,label,source,generator,split ; edited set also edit_level). "" = not provided
    EXT_COMMERCIAL=E("EXT_COMMERCIAL") or find("ext_commercial.csv"),
    EXT_EDITED=E("EXT_EDITED") or find("ext_edited.csv"),
    EXT_DECEPTION2=E("EXT_DECEPTION2") or find("ext_deception2.csv"),
    # external benchmarks. HC3 and RAID download automatically; the others need a CSV with text,label[,split,group]
    PUBLIC_AUTO=["hc3", "raid"],
    PUBLIC_CSV={"ghostbuster": find("ghostbuster.csv"), "tweepfake": find("tweepfake.csv"),
                "maideup": find("maideup.csv"), "salminen": find("salminen.csv")},
    PUBLIC_MAX_PER_CLASS=3000, RAID_MAX_SCAN=10_000_000,
    INCLUDE_TRACE=False, TRACE_JSON=find("trace_legacy_results.json"),
    RUN_Q1_EXTENSIONS=True,
    # models
    ENCODER=E("ENCODER", "roberta-base"), OBSERVER=E("OBSERVER", "Qwen/Qwen2.5-1.5B"),
    PERFORMER=E("PERFORMER", "Qwen/Qwen2.5-1.5B-Instruct"),
    SENTIMENT=E("SENTIMENT", "distilbert-base-uncased-finetuned-sst-2-english"),
    ZERO_SHOT=True, GATE=float(E("GATE", "0.9")),
    SEED=42, SEEDS=[42, 43, 44], MAX_LEN=256, EPOCHS=3, BATCH=32, LR=2e-5, N_BOOT=1000,
    METRICS=["AUROC", "AUPRC", "MacroF1", "FPR@95TPR", "TPR@1%FPR", "Accuracy", "DetectionRate"],
    # release
    USE_PRODUCTION=False, CONFIRM_PUBLISH=False, VERSION="1.0.0",
    AUTHORS=[{"name": "Ibrahim, Hamza", "affiliation": "", "orcid": ""}],   # add every author
    CODE_PATH=find("final_experiments.py"),
)
if E("SMOKE") == "1":
    CONFIG.update(SEEDS=[42], EPOCHS=1, MAX_LEN=48, N_BOOT=50, PUBLIC_AUTO=[], PUBLIC_MAX_PER_CLASS=200)

OUT = CONFIG["OUT"]
for sub in ["tables", "figures", "scores", "models", "templates", "release"]:
    os.makedirs(f"{OUT}/{sub}", exist_ok=True)

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
set_seed(CONFIG["SEED"])
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
torch.use_deterministic_algorithms(True, warn_only=True); torch.backends.cudnn.benchmark = False
DEV = "cuda" if torch.cuda.is_available() else "cpu"
assert DEV == "cuda" or E("SMOKE") == "1", "Enable a GPU"
STATUS = {}

def free():
    gc.collect()
    if DEV == "cuda": torch.cuda.empty_cache()

# %%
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
REQUIRED = ["text", "label", "source", "generator", "split"]

def check_schema(df, name):
    missing = [c for c in REQUIRED if c not in df]
    assert not missing, f"{name}: missing columns {missing}"
    assert df.text.str.len().gt(0).all(), f"{name}: empty text"
    assert set(df.label.unique()) <= {0, 1}, f"{name}: label must be 0 (genuine human) or 1"
    return df.reset_index(drop=True)

# previous run
prev = CONFIG["PREV_RUN"]
assert CONFIG["DATA_CSV"] and prev, "Attach dataset_mt.csv and the previous run's outputs"
if prev.endswith(".zip"):
    with zipfile.ZipFile(prev) as z: z.extractall(f"{OUT}/prev")
    prev = f"{OUT}/prev"
raw = pd.read_csv(CONFIG["DATA_CSV"])
raw["text"] = raw.text.fillna("").map(clean_text); raw["h"] = raw.text.map(sha)
lookup = raw.sort_values("id").drop_duplicates("h").set_index("h")

bm = pd.read_csv(f"{prev}/release/benchmark.csv", keep_default_na=False, na_values={"rating": [""]})
assert bm.text_sha256.isin(lookup.index).all(), "Some benchmark rows cannot be rebuilt from this dataset file"
bm["text"] = lookup.loc[bm.text_sha256, "text"].values
bm["generator"] = np.where(lookup.loc[bm.text_sha256, "W"].values == "H", "human", lookup.loc[bm.text_sha256, "source"].values)
bm["source"] = bm.stratum
bm["group"] = lookup.loc[bm.text_sha256, "product_id"].astype(str).values
bm["label"] = bm.y.astype(int)
bm = check_schema(bm, "benchmark")
assert bm.rid.is_unique and bm.groupby("group").split.nunique().max() == 1, "benchmark integrity"
assert bm.groupby("text_sha256").split.nunique().max() == 1
TRAIN = bm[(bm.split == "train") & (bm.role == "bench")].reset_index(drop=True)
VAL = bm[(bm.split == "val") & (bm.role == "bench")].reset_index(drop=True)
TEST = bm[bm.split == "test"].reset_index(drop=True)
GENUINE = TEST[TEST.stratum == "human_genuine"]
GENERATORS = sorted(g for g in bm.generator.unique() if g != "human")
TRAIN_HASH = set(TRAIN.text_sha256) | set(VAL.text_sha256)
print(len(TRAIN), len(VAL), len(TEST), GENERATORS)

def load_extension(path, name, need_edit=False):
    cols = REQUIRED + (["edit_level"] if need_edit else [])
    if not (CONFIG["RUN_Q1_EXTENSIONS"] and path):
        pd.DataFrame(columns=cols).to_csv(f"{OUT}/templates/{name}.csv", index=False)
        STATUS[name] = "NOT PROVIDED"; return None
    d = pd.read_csv(path); d["text"] = d.text.fillna("").map(clean_text)
    d = check_schema(d[d.text.str.len() > 0], name)
    if need_edit:
        assert "edit_level" in d and set(d.edit_level) <= {"none", "light", "heavy"}, "edit_level: none|light|heavy"
    leak = d.text.map(sha).isin(TRAIN_HASH)
    assert not leak.any(), f"{name}: {int(leak.sum())} rows also occur in train/val"
    assert not d.text.duplicated().any(), f"{name}: duplicate texts"
    d["group"] = d["group"].astype(str) if "group" in d else [f"{name}{i}" for i in range(len(d))]
    STATUS[name] = f"loaded {len(d)} rows"; return d

EXT_COMM = load_extension(CONFIG["EXT_COMMERCIAL"], "ext_commercial")
EXT_EDIT = load_extension(CONFIG["EXT_EDITED"], "ext_edited", need_edit=True)
EXT_DEC2 = load_extension(CONFIG["EXT_DECEPTION2"], "ext_deception2")
if EXT_DEC2 is not None:
    assert set(EXT_DEC2.label) == {0, 1}, "Second deception source needs its own genuine AND deceptive rows"
    assert (EXT_DEC2.generator == "human").all(), "Second deception source must be human-written only"

# %%
def split_by_group(d, seed=42):
    d = d.copy(); d["text"] = d.text.fillna("").map(clean_text)
    d = d[d.text.str.split().str.len() >= 3].drop_duplicates("text")
    if "group" not in d: d["group"] = d.text.map(sha)
    for c, v in [("rating", np.nan), ("domain", "all")]:
        if c not in d: d[c] = v
    if "split" not in d:
        g = np.random.default_rng(seed).permutation(d.group.unique())
        a, b = int(.6 * len(g)), int(.7 * len(g))
        where = {**{x: "train" for x in g[:a]}, **{x: "val" for x in g[a:b]}, **{x: "test" for x in g[b:]}}
        d["split"] = d.group.map(where)
    parts = {s: d[d.split == s].reset_index(drop=True) for s in ["train", "val", "test"]}
    assert all(p.label.nunique() == 2 for p in parts.values()), "each split needs both classes"
    assert not set(parts["train"].text) & set(parts["test"].text)
    return parts

def cap(d):
    n = CONFIG["PUBLIC_MAX_PER_CLASS"]
    return pd.concat([g.sample(min(n, len(g)), random_state=42) for _, g in d.groupby("label")])

def load_hc3():
    from huggingface_hub import hf_hub_download
    rows = []
    with open(hf_hub_download("Hello-SimpleAI/HC3", "all.jsonl", repo_type="dataset"), encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            for key, y in [("human_answers", 0), ("chatgpt_answers", 1)]:
                if r[key]: rows.append((r[key][0], y, i, r.get("source", "all")))
    return pd.DataFrame(rows, columns=["text", "label", "group", "domain"])

def load_raid():
    from datasets import load_dataset
    want, rows = CONFIG["PUBLIC_MAX_PER_CLASS"], {0: [], 1: []}
    for i, r in enumerate(load_dataset("liamdugan/raid", split="train", streaming=True)):
        if r["domain"] == "reviews" and r["attack"] == "none":
            y = int(r["model"] != "human")
            if len(rows[y]) < want * (3 if y else 1): rows[y].append((r["generation"], y, r["source_id"], "reviews"))
        if i >= CONFIG["RAID_MAX_SCAN"] or (len(rows[0]) >= want and len(rows[1]) >= 3 * want): break
    return pd.DataFrame(rows[0] + rows[1], columns=["text", "label", "group", "domain"])

BENCH = {"ours": {"train": TRAIN, "val": VAL, "test": TEST}}
op = raw[raw.source.isin(["opspam", "tripadvisor_truthful"])].drop_duplicates("h").copy()
op["label"] = (op.E == "N").astype(int); op["group"] = op.product_id.astype(str)
loaders = {"opspam": lambda: op[["text", "label", "group", "domain", "rating"]]}
loaders.update({k: {"hc3": load_hc3, "raid": load_raid}[k] for k in CONFIG["PUBLIC_AUTO"]})
loaders.update({k: (lambda p=p: pd.read_csv(p)) for k, p in CONFIG["PUBLIC_CSV"].items() if p})
for name, fn in loaders.items():
    if name != "opspam" and not CONFIG["RUN_Q1_EXTENSIONS"]: continue
    try:
        d = fn(); d = d if name == "opspam" else cap(d)
        BENCH[name] = split_by_group(d); STATUS[f"public:{name}"] = f"loaded {sum(map(len, BENCH[name].values()))} rows"
    except Exception as ex:
        STATUS[f"public:{name}"] = f"SKIPPED: {type(ex).__name__}: {ex}"[:200]
print(json.dumps(STATUS, indent=2))

# %%
def cached(tag, texts, fn):
    key = sha(tag + "\x00" + "\x00".join(texts))[:20]
    path = f"{OUT}/scores/{key}.npy"
    if os.path.exists(path): return np.load(path)
    s = np.asarray(fn(list(texts)), float); np.save(path, s); return s

class Tfidf:
    def __init__(self, train, val, tag, seed):
        self.tag = sha(f"tfidf{tag}{''.join(train.text)}")
        self.v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.m = LogisticRegression(C=4, max_iter=3000).fit(self.v.fit_transform(train.text), train.label)
    def score(self, texts):
        return self.m.predict_proba(self.v.transform(texts))[:, 1]

class Encoder:
    def __init__(self, train, val, tag, seed):
        sig = sha(json.dumps([CONFIG[k] for k in ["ENCODER", "MAX_LEN", "EPOCHS", "BATCH", "LR"]] + [seed, "".join(train.text), "".join(val.text)]))[:16]
        self.tag, self.dir = sig, f"{OUT}/models/{sig}"
        if os.path.exists(f"{self.dir}/done"): return
        set_seed(seed)
        tok = AutoTokenizer.from_pretrained(CONFIG["ENCODER"])
        model = AutoModelForSequenceClassification.from_pretrained(CONFIG["ENCODER"], num_labels=2).to(DEV)
        dl = DataLoader(list(zip(train.text, train.label)), batch_size=CONFIG["BATCH"], shuffle=True,
                        generator=torch.Generator().manual_seed(seed),
                        collate_fn=lambda b: (tok([x[0] for x in b], truncation=True, max_length=CONFIG["MAX_LEN"], padding=True, return_tensors="pt"),
                                              torch.tensor([x[1] for x in b])))
        opt = torch.optim.AdamW(model.parameters(), lr=CONFIG["LR"], weight_decay=0.01)
        n = len(dl) * CONFIG["EPOCHS"]; sch = get_linear_schedule_with_warmup(opt, n // 10, n)
        scaler = torch.amp.GradScaler(enabled=DEV == "cuda"); best = -1
        for ep in range(CONFIG["EPOCHS"]):
            model.train()
            for x, y in dl:
                with torch.autocast(DEV, enabled=DEV == "cuda"):
                    loss = model(**x.to(DEV), labels=y.to(DEV)).loss
                opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
            a = roc_auc_score(val.label, self._predict(model, tok, list(val.text)))
            print(tag, seed, "epoch", ep, "val AUROC", round(a, 4))
            if a > best: best = a; model.save_pretrained(self.dir); tok.save_pretrained(self.dir)
        open(f"{self.dir}/done", "w").write(str(best)); del model, opt; free()

    @staticmethod
    @torch.no_grad()
    def _predict(model, tok, texts):
        model.eval(); out = []
        for i in range(0, len(texts), 64):
            x = tok(texts[i:i+64], truncation=True, max_length=CONFIG["MAX_LEN"], padding=True, return_tensors="pt").to(DEV)
            out.append(model(**x).logits.float().softmax(-1)[:, 1].cpu().numpy())
        return np.concatenate(out)

    def score(self, texts):
        tok = AutoTokenizer.from_pretrained(self.dir)
        model = AutoModelForSequenceClassification.from_pretrained(self.dir).to(DEV)
        s = self._predict(model, tok, list(texts)); del model; free(); return s

def fit(kind, train, val, tag):
    cls, seeds = (Tfidf, [CONFIG["SEED"]]) if kind == "tfidf_lr" else (Encoder, CONFIG["SEEDS"])
    return [cls(train, val, tag, s) for s in seeds]

def predict(models, texts):
    """returns [n_texts, n_seeds]"""
    return np.column_stack([cached(m.tag, list(texts), m.score) for m in models])

def thresholds(y, S):
    out = []
    for s in S.T:
        grid = np.unique(np.quantile(s, np.linspace(0, 1, 201)))
        out.append(max(grid, key=lambda t: f1_score(y, s >= t, average="macro")))
    return np.array(out)

def metrics(y, S, thr):
    rows = []
    for s, t in zip(S.T, thr):
        fpr, tpr, _ = roc_curve(y, s)
        rows.append([roc_auc_score(y, s), average_precision_score(y, s), f1_score(y, s >= t, average="macro"),
                     fpr[np.searchsorted(tpr, .95)], tpr[fpr <= .01].max(), accuracy_score(y, s >= t), (s[y == 1] >= t).mean()])
    return dict(zip(CONFIG["METRICS"], np.mean(rows, 0)))

def auroc(y, S): return float(np.mean([roc_auc_score(y, s) for s in S.T]))

def ci(y, S, groups):
    r = np.random.default_rng(CONFIG["SEED"]); _, inv = np.unique(np.asarray(groups, str), return_inverse=True)
    idx = [np.where(inv == k)[0] for k in range(inv.max() + 1)]; vals = []
    for _ in range(CONFIG["N_BOOT"]):
        ix = np.concatenate([idx[k] for k in r.integers(0, len(idx), len(idx))])
        if 0 < y[ix].sum() < len(ix): vals.append(auroc(y[ix], S[ix]))
    return tuple(np.percentile(vals, [2.5, 97.5])) if vals else (np.nan, np.nan)

# %%
class ZeroShot:
    """Both statistics from one forward pass per model. Higher = more machine-like."""
    def __init__(self):
        kw = dict(torch_dtype=torch.float16 if DEV == "cuda" else torch.float32)
        self.d0, self.d1 = ("cuda:0", f"cuda:{torch.cuda.device_count()-1}") if DEV == "cuda" else ("cpu", "cpu")
        self.tok = AutoTokenizer.from_pretrained(CONFIG["OBSERVER"])
        self.obs = AutoModelForCausalLM.from_pretrained(CONFIG["OBSERVER"], **kw).to(self.d0).eval()
        self.per = AutoModelForCausalLM.from_pretrained(CONFIG["PERFORMER"], **kw).to(self.d1).eval()
        self.memo = {}
    @torch.no_grad()
    def one(self, text):
        if text not in self.memo:
            ids = self.tok(text, truncation=True, max_length=512, return_tensors="pt").input_ids
            if ids.shape[1] < 2: self.memo[text] = (0.0, 0.0)
            else:
                a = self.obs(ids.to(self.d0)).logits[0, :-1].float().to(self.d1)
                b = self.per(ids.to(self.d1)).logits[0, :-1].float()
                V = min(a.shape[-1], b.shape[-1]); lp = b[:, :V].log_softmax(-1); p = a[:, :V].log_softmax(-1).exp()
                ll = lp.gather(-1, ids[0, 1:].to(self.d1)[:, None]).squeeze(-1)
                mean = (p * lp).sum(-1); var = (p * lp ** 2).sum(-1) - mean ** 2
                binoc = -((-ll).mean() / (-mean).mean())
                fast = (ll.sum() - mean.sum()) / var.sum().clamp_min(1e-6).sqrt()
                self.memo[text] = (binoc.item(), fast.item())
        return self.memo[text]

class ZSView:
    def __init__(self, engine, j): self.engine, self.j, self.tag = engine, j, f"zs{j}{CONFIG['OBSERVER']}{CONFIG['PERFORMER']}"
    def score(self, texts): return [self.engine.one(t)[self.j] for t in texts]

DETECTORS = {"tfidf_lr": fit("tfidf_lr", TRAIN, VAL, "main"), "roberta": fit("roberta", TRAIN, VAL, "main")}
ZS = {}
if CONFIG["ZERO_SHOT"]:
    try:
        engine = ZeroShot()
        if E("VALIDATION_CSV"): gate_df = pd.read_csv(E("VALIDATION_CSV"))
        else:
            h = load_hc3(); h = h[~h.text.map(clean_text).isin(
                set() if "hc3" not in BENCH else set(pd.concat(BENCH["hc3"].values()).text))]
            gate_df = h.groupby("label", group_keys=False).sample(150, random_state=7)
        for j, name in enumerate(["binoculars", "fastdetect"]):
            view = ZSView(engine, j); a = roc_auc_score(gate_df.label, view.score(list(gate_df.text)))
            STATUS[name] = f"gate AUROC {a:.3f}: " + ("reported" if a >= CONFIG["GATE"] else "dropped")
            if a >= CONFIG["GATE"]: ZS[name] = [view]
    except Exception as ex:
        STATUS["zero_shot"] = f"SKIPPED: {type(ex).__name__}: {ex}"[:200]
DETECTORS.update(ZS)
VAL_S = {n: predict(m, VAL.text) for n, m in DETECTORS.items()}
THR = {n: thresholds(VAL.label.values, S) for n, S in VAL_S.items()}

# %%
def with_negatives(d, pos_mask=None):
    """use the file's own genuine rows if present, otherwise the benchmark's genuine TEST hotel reviews"""
    pos = d if pos_mask is None else d[pos_mask]
    neg = d[d.label == 0]
    if neg.empty: neg = GENUINE[GENUINE.domain == "hotels"]
    return pd.concat([pos[pos.label == 1], neg], ignore_index=True)

SETS = {("main", "full_test_paired"): TEST[TEST.role == "bench"]}
for g in GENERATORS:
    SETS[("per_generator", g)] = pd.concat([TEST[TEST.generator == g], GENUINE])
hd = TEST[(TEST.domain == "hotels") & TEST.stratum.isin(["human_deceptive", "human_genuine"])]
assert (hd.generator == "human").all()
SETS[("human_deception", "primary_hotels")] = hd
if EXT_DEC2 is not None: SETS[("human_deception", "second_source")] = EXT_DEC2
if EXT_COMM is not None:
    for g in sorted(EXT_COMM[EXT_COMM.label == 1].generator.unique()):
        SETS[("commercial", g)] = with_negatives(EXT_COMM, EXT_COMM.generator == g)
if EXT_EDIT is not None:
    for lvl in ["none", "light", "heavy"]:
        if ((EXT_EDIT.edit_level == lvl) & (EXT_EDIT.label == 1)).any():
            SETS[("human_edited", lvl)] = with_negatives(EXT_EDIT, EXT_EDIT.edit_level == lvl)

RESULTS, CURVES = [], {}
def evaluate(block, name, det, d, S, thr):
    y = d.label.values.astype(int)
    if len(set(y)) < 2: return
    row = dict(block=block, set=name, detector=det, n_pos=int(y.sum()), n_neg=int((1-y).sum()), **metrics(y, S, thr))
    row["AUROC_lo"], row["AUROC_hi"] = ci(y, S, d.group); RESULTS.append(row); CURVES[(block, name, det)] = (y, S.mean(1))

for (block, name), d in SETS.items():
    for det, models in DETECTORS.items():
        evaluate(block, name, det, d, predict(models, d.text), THR[det])

# %%
def drop_held(d, mask):
    pairs = set(d[mask].pair_id) - {""}
    return d[~(mask | (d.pair_id.isin(pairs) & (d.label == 0)))].reset_index(drop=True)

HELD = {g: (lambda d, g=g: d.generator == g) for g in GENERATORS}
HELD["human_deception"] = lambda d: d.stratum.isin(["human_deceptive", "paraphrase_of_deceptive"])
for name, rule in HELD.items():
    tr, va = drop_held(TRAIN, rule(TRAIN)), drop_held(VAL, rule(VAL))
    ev = SETS[("human_deception", "primary_hotels")] if name == "human_deception" else SETS[("per_generator", name)]
    for kind in ["tfidf_lr", "roberta"]:
        ms = fit(kind, tr, va, f"holdout_{name}")
        evaluate("leave_out", name, kind, ev, predict(ms, ev.text), thresholds(va.label.values, predict(ms, va.text)))
        for m in ms:
            if kind == "roberta": shutil.rmtree(m.dir, ignore_errors=True)   # scores are cached; save disk
RES = pd.DataFrame(RESULTS)

# %%
if CONFIG["INCLUDE_TRACE"]:
    d = SETS[("main", "full_test_paired")]
    try:
        t = json.load(open(CONFIG["TRACE_JSON"])); s = d.rid.map(t["scores_by_rid"])
        assert s.notna().all(), f"{int(s.isna().sum())} test rows have no TRACE score"
        evaluate("main", "full_test_paired", "TRACE", d, s.values[:, None].astype(float), [t.get("threshold", 0.5)])
        RES = pd.DataFrame(RESULTS); STATUS["TRACE"] = "included"
    except Exception as ex:
        STATUS["TRACE"] = f"EXCLUDED: {ex}"[:200]
else: STATUS["TRACE"] = "disabled"
RES = RES.drop_duplicates(["block", "set", "detector"], keep="last")
RES.to_csv(f"{OUT}/tables/all_results.csv", index=False)
print(RES[["block", "set", "detector", "AUROC", "TPR@1%FPR", "DetectionRate"]].round(3).to_string(index=False))

# %%
TOKEN = re.compile(r"[A-Za-z']+")
HOTEL = r"(?i)\b(hotels?|rooms?|staff|beds?|check[- ]?ins?|check[- ]?out|lobby|suites?|bathrooms?|showers?|concierge|front desk|breakfast|stay(?:ed|ing)?|nights?|chicago)\b"
STOP = set(ENGLISH_STOP_WORDS)
def n_words(t): return len(t.split())
INTERVENTIONS = {
    "style_neutral": lambda t: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", re.sub(r"\d+", "0", t.lower()))).strip() or "x",
    "function_words_only": lambda t: TOKEN.sub(lambda m: m.group(0) if m.group(0).lower() in STOP else "_", t),
    "hotel_masked": lambda t: re.sub(HOTEL, "_", t),
}

def matched(d):
    """1:1 matching on log length within domain (and rating when present)"""
    d = d.reset_index(drop=True); ll = np.log(d.text.map(n_words).values + 1); cal = .15 * ll.std()
    r = np.random.default_rng(CONFIG["SEED"]); key = (d.domain.astype(str) + "|" + d.rating.astype(str)).values; keep = []
    for k in np.unique(key):
        neg = list(np.where((key == k) & (d.label == 0))[0])
        for i in r.permutation(np.where((key == k) & (d.label == 1))[0]):
            if not neg: break
            j = min(neg, key=lambda j: abs(ll[i] - ll[j]))
            if abs(ll[i] - ll[j]) <= cal: keep += [i, j]; neg.remove(j)
    return d.iloc[sorted(keep)]

def log_odds(d, top=15):
    """n-grams with informative-Dirichlet log-odds z-scores, plus PMI with the positive class"""
    v = CountVectorizer(ngram_range=(1, 2), min_df=5, max_features=30000)
    X = v.fit_transform(d.text); y = d.label.values
    c1, c0 = np.asarray(X[y == 1].sum(0)).ravel(), np.asarray(X[y == 0].sum(0)).ravel()
    a = (c1 + c0) * 1000 / (c1 + c0).sum(); n1, n0, a0 = c1.sum(), c0.sum(), a.sum()
    z = (np.log((c1+a)/(n1+a0-c1-a)) - np.log((c0+a)/(n0+a0-c0-a))) / np.sqrt(1/(c1+a) + 1/(c0+a))
    pmi = np.log2(((c1+.5)/(n1+n0)) / (((c1+c0+1)/(n1+n0)) * (n1/(n1+n0))))
    f = v.get_feature_names_out(); o = np.argsort(z)
    return pd.DataFrame([(f[i], round(z[i], 2), round(pmi[i], 3), "positive" if z[i] > 0 else "genuine") for i in np.r_[o[-top:][::-1], o[:top]]],
                        columns=["ngram", "log_odds_z", "pmi_positive", "favours"])

def sentiment(texts):
    tok = AutoTokenizer.from_pretrained(CONFIG["SENTIMENT"])
    m = AutoModelForSequenceClassification.from_pretrained(CONFIG["SENTIMENT"]).to(DEV)
    s = Encoder._predict(m, tok, list(texts)); del m; free(); return s

SURFACE = {
    "words": n_words, "characters": len,
    "punct_density": lambda t: sum(c in ".,;:!?-()\"'" for c in t) / max(1, len(t)),
    "exclaim_per_word": lambda t: t.count("!") / max(1, n_words(t)),
    "uppercase_ratio": lambda t: sum(c.isupper() for c in t) / max(1, len(t)),
    "digit_ratio": lambda t: sum(c.isdigit() for c in t) / max(1, len(t)),
    "type_token_ratio": lambda t: len(set(t.lower().split())) / max(1, n_words(t)),
}

def surface_audit(name, parts):
    d = parts["test"]; y = d.label.values
    feats = {k: d.text.map(f).values.astype(float) for k, f in SURFACE.items()}
    try: feats["sentiment_positive"] = cached("sentiment" + CONFIG["SENTIMENT"], list(d.text), sentiment)
    except Exception as ex: STATUS["sentiment"] = f"SKIPPED: {ex}"[:200]
    rows = []
    for k, x in feats.items():
        a = roc_auc_score(y, x)
        rows.append(dict(benchmark=name, feature=k, genuine_mean=x[y == 0].mean(), positive_mean=x[y == 1].mean(),
                         AUROC_alone=max(a, 1-a), p_value=mannwhitneyu(x[y == 1], x[y == 0]).pvalue))
    log_odds(parts["train"]).to_csv(f"{OUT}/tables/logodds_{name}.csv", index=False)
    return rows

def probes(parts):
    tr, te = parts["train"], parts["test"]; out = {}
    for name, f, kw in [("probe_first12", lambda t: " ".join(t.split()[:12]), dict(analyzer="char_wb", ngram_range=(3, 5))),
                        ("probe_char_ngram", lambda t: t, dict(analyzer="char_wb", ngram_range=(3, 5)))]:
        v = TfidfVectorizer(min_df=3, max_features=100000, sublinear_tf=True, **kw)
        m = LogisticRegression(C=4, max_iter=3000).fit(v.fit_transform(tr.text.map(f)), tr.label)
        out[name] = m.predict_proba(v.transform(te.text.map(f)))[:, 1]
    A, B = [np.array([[fn(t) for fn in SURFACE.values()] for t in p.text]) for p in (tr, te)]
    mu, sd = A.mean(0), A.std(0) + 1e-9
    out["probe_surface"] = LogisticRegression(max_iter=3000).fit((A-mu)/sd, tr.label).predict_proba((B-mu)/sd)[:, 1]
    return out

AUDIT_MODELS, surface_rows, audit_rows = {}, [], []
for name, parts in BENCH.items():
    surface_rows += surface_audit(name, parts)
    te = parts["test"].reset_index(drop=True); y = te.label.values
    for p, s in probes(parts).items():
        audit_rows.append(dict(benchmark=name, detector="probe", measure=p, raw_AUROC=roc_auc_score(y, s), ablated_AUROC=np.nan, SRS=np.nan, n=len(te)))
    if name == "ours": AUDIT_MODELS[name] = {k: DETECTORS[k] for k in ["tfidf_lr", "roberta"]}
    else:
        saved, CONFIG["SEEDS"] = CONFIG["SEEDS"], CONFIG["SEEDS"][:1]     # one seed per external benchmark
        AUDIT_MODELS[name] = {k: fit(k, parts["train"], parts["val"], name) for k in ["tfidf_lr", "roberta"]}
        CONFIG["SEEDS"] = saved
    for det, models in AUDIT_MODELS[name].items():
        raw_S = predict(models, te.text)
        def add(measure, base_S, new_S, yy):
            a, b = auroc(y if base_S is raw_S else yy, base_S), auroc(yy, new_S)
            audit_rows.append(dict(benchmark=name, detector=det, measure=measure, raw_AUROC=a, ablated_AUROC=b, SRS=a-b, n=len(yy)))
        m = matched(te)
        if m.label.nunique() == 2: add("length_matched", raw_S, raw_S[m.index.values], m.label.values)
        for iv, f in INTERVENTIONS.items():
            sub = te
            if iv == "hotel_masked":
                is_hotel = te.domain.astype(str).str.lower().str.contains("hotel")
                if name == "ours" or is_hotel.any(): sub = te[is_hotel]
                else: continue
            if sub.label.nunique() < 2: continue
            ys = sub.label.values
            add(iv, raw_S[sub.index.values], predict(models, sub.text.map(f)), ys)
AUDIT = pd.DataFrame(audit_rows); SURF = pd.DataFrame(surface_rows)
AUDIT.to_csv(f"{OUT}/tables/shortcut_audit.csv", index=False); SURF.to_csv(f"{OUT}/tables/surface_audit.csv", index=False)
print(AUDIT.round(3).to_string(index=False))

# %%
# Account leakage, length-matched probes and identifier-only probes
acct = lookup.loc[bm.text_sha256, "account_id"].values
crossing = int(bm.assign(account=acct).dropna(subset=["account"]).groupby("account").split.nunique().gt(1).sum())
print("accounts crossing splits:", crossing)

te = TEST.reset_index(drop=True); mt = matched(te); checks = []
def report(name, s):
    checks.append(dict(measure=name, raw_AUROC=roc_auc_score(te.label, s),
                       matched_AUROC=roc_auc_score(mt.label, s[mt.index.values]),
                       n=len(te), n_matched=len(mt), accounts_crossing=crossing))
for name, s in probes({"train": TRAIN, "test": te}).items(): report(name, s)
for col in ["account_id", "product_id"]:     # a missing id becomes the string "none"
    ids = lambda d: lookup.loc[d.text_sha256, col].fillna("none").astype(str)
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    m = LogisticRegression(C=4, max_iter=3000).fit(v.fit_transform(ids(TRAIN)), TRAIN.label)
    report(f"probe_{col}_only", m.predict_proba(v.transform(ids(te)))[:, 1])
CHECKS = pd.DataFrame(checks); CHECKS.to_csv(f"{OUT}/tables/probe_checks.csv", index=False)
print(CHECKS.round(3).to_string(index=False))

# %%
transfer = []
for src, models in AUDIT_MODELS.items():
    for tgt, parts in BENCH.items():
        for det, ms in models.items():
            te = parts["test"]
            overlap = bool(set(pd.concat([BENCH[src]["train"], BENCH[src]["val"]]).text) & set(te.text))
            transfer.append(dict(train_on=src, test_on=tgt, detector=det, AUROC=auroc(te.label.values, predict(ms, te.text)),
                                 shares_rows_with_training=overlap and src != tgt))
TRANSFER = pd.DataFrame(transfer); TRANSFER.to_csv(f"{OUT}/tables/transfer_matrix.csv", index=False)
print(TRANSFER.round(3).to_string(index=False))

# %%
def esc(x):
    s = f"{x:.3f}" if isinstance(x, float) else str(x)
    return re.sub(r"([&%#_])", r"\\\1", s)

def export(df, name, caption):
    d = df.copy().fillna("--"); cols = list(d.columns)
    md = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n" + "".join(
        "| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |\n" for r in d.values)
    tex = ("\\begin{table}[t]\n\\centering\\small\n\\caption{" + esc(caption) + "}\\label{tab:" + name + "}\n"
           "\\resizebox{\\linewidth}{!}{%\n\\begin{tabular}{" + "l" * len(cols) + "}\n\\toprule\n"
           + " & ".join(map(esc, cols)) + " \\\\\n\\midrule\n" + "".join(" & ".join(map(esc, r)) + " \\\\\n" for r in d.values)
           + "\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
    open(f"{OUT}/tables/{name}.md", "w").write(f"**{caption}**\n\n{md}")
    open(f"{OUT}/tables/{name}.tex", "w").write(tex)

keep = ["set", "detector", "n_pos", "n_neg", "AUROC", "AUROC_lo", "AUROC_hi", "AUPRC", "MacroF1", "FPR@95TPR", "TPR@1%FPR", "DetectionRate"]
captions = {"main": "Main benchmark, paired test rows", "per_generator": "Per-generator evaluation",
            "human_deception": "Human-written deception against genuine reviews, no machine text", "leave_out": "Leave-one-source-out retraining",
            "commercial": "Commercial and newer generators", "human_edited": "Effect of human editing"}
for block, g in RES.groupby("block"): export(g[keep], f"results_{block}", captions[block])
export(AUDIT, "shortcut_audit", "Shortcut Reliance Score by benchmark and intervention")
export(SURF, "surface_audit", "Surface features alone (direction-free AUROC)")
export(TRANSFER, "transfer_matrix", "Cross-benchmark transfer AUROC")

def save_fig(name):
    plt.tight_layout()
    for ext in ["png", "pdf"]: plt.savefig(f"{OUT}/figures/{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close()

for block in ["per_generator", "human_deception", "commercial", "human_edited", "leave_out"]:
    for det in DETECTORS:
        items = [(k[1], v) for k, v in CURVES.items() if k[0] == block and k[2] == det]
        if not items: continue
        fig, ax = plt.subplots(1, 2, figsize=(9, 4))
        for name, (y, s) in items:          # curves use the mean score over seeds
            f, t, _ = roc_curve(y, s); p, r, _ = precision_recall_curve(y, s)
            ax[0].plot(f, t, label=name); ax[1].plot(r, p, label=f"{name} (prev. {y.mean():.2f})")
        ax[0].plot([0, 1], [0, 1], "k--", lw=.7); ax[0].set(xlabel="FPR", ylabel="TPR", title="ROC")
        ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall")
        for a in ax: a.legend(fontsize=7)
        fig.suptitle(f"{block}: {det}"); save_fig(f"curves_{block}_{det}")

heat = AUDIT.copy()
heat["column"] = np.where(heat.detector == "probe", heat.measure, "SRS " + heat.detector + " " + heat.measure)
heat["value"] = np.where(heat.detector == "probe", heat.raw_AUROC, heat.SRS)
for kind, sel, cmap, lim in [("probes", heat[heat.detector == "probe"], "viridis", (0.5, 1.0)),
                             ("srs", heat[heat.detector != "probe"], "RdBu_r", (-0.4, 0.4))]:
    M = sel.pivot(index="benchmark", columns="column", values="value")
    fig, ax = plt.subplots(figsize=(1 + .9 * M.shape[1], 1.5 + .5 * M.shape[0]))
    im = ax.imshow(M.values, cmap=cmap, vmin=lim[0], vmax=lim[1], aspect="auto")
    ax.set_xticks(range(M.shape[1]), M.columns, rotation=45, ha="right", fontsize=8); ax.set_yticks(range(M.shape[0]), M.index)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M.values[i, j]): ax.text(j, i, f"{M.values[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if kind == "probes" and M.values[i, j] < .75 else "black")
    fig.colorbar(im, ax=ax, label="probe AUROC" if kind == "probes" else "SRS (AUROC drop)"); save_fig(f"heatmap_{kind}")

# %%
def lic(name, spdx, url, redistribute, commercial, share_alike, note, verified=False):
    return dict(component=name, spdx=spdx, url=url, redistribute_text=redistribute, commercial_use=commercial,
                share_alike=share_alike, note=note, verified=verified)
MANIFEST = [
    lic("Amazon Reviews 2023", "NOASSERTION", "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/discussions/1", False, False, False,
        "Maintainers state they cannot assign a licence; release hashes only."),
    lic("OpSpam deceptive reviews", "CC-BY-NC-SA-3.0", "https://arxiv.org/pdf/2306.02827", True, False, True,
        "Reported; another repository lists CC0. Check the licence shipped with your copy."),
    lic("TripAdvisor truthful (OpSpam)", "CC-BY-NC-SA-3.0", "https://arxiv.org/pdf/2306.02827", False, False, True,
        "Third-party review text; release hashes only."),
    lic("Qwen generator", "Apache-2.0", "https://huggingface.co/Qwen", True, True, False, "Confirm exact checkpoint; some sizes differ."),
    lic("SmolLM generator", "Apache-2.0", "https://huggingface.co/HuggingFaceTB", True, True, False, "Confirm exact checkpoint."),
    lic("StableLM generator", "LicenseRef-StabilityAI-NC-Research", "https://huggingface.co/stabilityai/stablelm-2-zephyr-1_6b", False, False, False,
        "Zephyr 1.6B card lists a non-commercial research licence. Check output terms."),
    lic("TinyLlama generator", "Apache-2.0", "https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0", True, True, False, "Confirm exact checkpoint."),
]
M = pd.DataFrame(MANIFEST); assert len(M) == 7
conflicts = []
if (~M.commercial_use).any(): conflicts.append("Non-commercial components: CC-BY-4.0 would grant rights you do not hold.")
if M.share_alike.any(): conflicts.append("Share-alike components: adaptations of that text need a compatible SA licence.")
if (~M.redistribute_text).any(): conflicts.append("Some text must not be redistributed: hashes and labels only.")
DATA_LICENSE = "cc-by-nc-sa-4.0" if M.share_alike.any() else "cc-by-nc-4.0" if (~M.commercial_use).any() else "cc-by-4.0"
M.to_csv(f"{OUT}/release/LICENSE_AUDIT.csv", index=False); export(M.drop(columns=["url"]), "licences", "Component licences")
print("\n".join(conflicts), "\nRecommended data licence:", DATA_LICENSE, "| code: MIT")

# %%
rel = f"{OUT}/release"
bm[["rid", "split", "role", "pair_id", "domain", "stratum", "label", "rating", "text_sha256"]].to_csv(f"{rel}/benchmark.csv", index=False)
script = "import sys, re, html, hashlib, unicodedata\nimport pandas as pd\n\n" + "\n".join(inspect.getsource(f) for f in (normalise, trim, clean_text, sha)) + '''
# usage: python rebuild_text.py benchmark.csv licensed_source.csv out.csv
b = pd.read_csv(sys.argv[1]); s = pd.read_csv(sys.argv[2])
look = {sha(t): t for t in s.text.fillna("").map(clean_text)}
b["text"] = b.text_sha256.map(look); missing = int(b.text.isna().sum()); b.to_csv(sys.argv[3], index=False)
print("rows", len(b), "missing", missing); sys.exit(1 if missing else 0)
'''
open(f"{rel}/rebuild_text.py", "w").write(script)
if CONFIG["CODE_PATH"]: shutil.copy(CONFIG["CODE_PATH"], f"{rel}/audit_pipeline.py")
else: STATUS["code_in_release"] = "MISSING: attach final_experiments.py to include the audit script"
holder = "; ".join(a["name"] for a in CONFIG["AUTHORS"])
open(f"{rel}/LICENSE", "w").write(
    f"Data annotations, splits and hashes: {DATA_LICENSE.upper()} (https://creativecommons.org/licenses/{DATA_LICENSE[3:-4]}/4.0/)\n"
    "Source review text is not included and keeps its original terms.\n\nCode: MIT License\nCopyright (c) 2026 " + holder + "\n\n"
    "Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the \"Software\"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:\n\n"
    "The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.\n\n"
    "THE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.\n")
flagged = AUDIT[(AUDIT.benchmark == "ours") & (AUDIT.detector == "probe")]
open(f"{rel}/DATASET_CARD.md", "w").write(
    f"# Review authenticity benchmark v{CONFIG['VERSION']}\n\n{len(bm)} rows; domains: {bm.domain.value_counts().to_dict()}.\n\n"
    "**Contents:** random ids, frozen splits, strata, labels and SHA-256 of cleaned text. No review text.\n\n"
    "**Known shortcuts (probe AUROC):** " + ", ".join(f"{r.measure} {r.raw_AUROC:.3f}" for r in flagged.itertuples()) +
    "\n\n**Do not** use detector scores on this set as evidence of deception detection, or to judge individual people.\n")
open(f"{rel}/MODEL_CARD.md", "w").write(
    f"# Baselines\nEncoder: {CONFIG['ENCODER']}, max length {CONFIG['MAX_LEN']}, seeds {CONFIG['SEEDS']}. Weights are not released.\n"
    f"Zero-shot pair: {CONFIG['OBSERVER']} / {CONFIG['PERFORMER']}.\nStatus: {json.dumps(STATUS)}\nIntended for research only.\n")
json.dump(STATUS, open(f"{OUT}/tables/status.json", "w"), indent=2)
os.makedirs(f"{rel}/results", exist_ok=True)
for f in glob.glob(f"{OUT}/tables/*.csv"):
    if not os.path.basename(f).startswith("logodds"): shutil.copy(f, f"{rel}/results/")   # n-gram lists quote source text
ARCHIVE = f"{OUT}/benchmark_release_v{CONFIG['VERSION']}.zip"
with zipfile.ZipFile(ARCHIVE, "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(rel):
        for f in files: z.write(os.path.join(root, f), os.path.relpath(os.path.join(root, f), rel))
print(ARCHIVE)

# %%
def zenodo_release():
    prod = CONFIG["USE_PRODUCTION"]
    api = "https://zenodo.org/api" if prod else "https://sandbox.zenodo.org/api"
    token = os.environ.get("ZENODO_TOKEN")
    if not token:
        try:
            from kaggle_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret("ZENODO_TOKEN")
        except Exception: pass
    if not token: return "SKIPPED: ZENODO_TOKEN not set"
    if prod:
        if not M.verified.all(): return "BLOCKED: verify all seven licences first"
        if not all(a["affiliation"] for a in CONFIG["AUTHORS"]): return "BLOCKED: add author affiliations"
        if not CONFIG["CODE_PATH"]: return "BLOCKED: audit script missing from the release"
    H = {"Authorization": f"Bearer {token}"}
    state = f"{OUT}/zenodo_{'prod' if prod else 'sandbox'}.json"
    def call(method, url, **kw):
        r = requests.request(method, url, headers=H, timeout=300, **kw)
        if not r.ok: raise RuntimeError(f"{method} {url} -> {r.status_code}: {r.text[:300]}")
        return r.json()
    if os.path.exists(state): dep = call("GET", f"{api}/deposit/depositions/{json.load(open(state))['id']}")   # no duplicates
    else:
        dep = call("POST", f"{api}/deposit/depositions", json={}); json.dump({"id": dep["id"]}, open(state, "w"))
    if dep.get("submitted"): return f"Already published: {dep.get('doi')}"
    with open(ARCHIVE, "rb") as f: call("PUT", f"{dep['links']['bucket']}/{os.path.basename(ARCHIVE)}", data=f)
    creators = [{k: v for k, v in a.items() if v} for a in CONFIG["AUTHORS"]]
    meta = dict(title="A shortcut audit benchmark for review authenticity detection", upload_type="dataset", creators=creators,
                description="Frozen splits, labels and text hashes, audit code and results. See DATASET_CARD.md for limitations.",
                keywords=["shortcut learning", "AI-generated text detection", "deception detection", "benchmark audit"],
                license=DATA_LICENSE, version=CONFIG["VERSION"], access_right="open", prereserve_doi=True)
    dep = call("PUT", f"{api}/deposit/depositions/{dep['id']}", json={"metadata": meta})
    if not CONFIG["CONFIRM_PUBLISH"]:
        return f"DRAFT saved. Reserved DOI {dep['metadata']['prereserve_doi']['doi']}; review at {dep['links']['html']}"
    pub = call("POST", f"{api}/deposit/depositions/{dep['id']}/actions/publish")
    return f"PUBLISHED DOI: {pub['doi']}" + ("" if prod else " (sandbox test DOI, not citable)")

try: STATUS["zenodo"] = zenodo_release()
except Exception as ex: STATUS["zenodo"] = f"FAILED: {ex}"[:300]
json.dump(STATUS, open(f"{OUT}/tables/status.json", "w"), indent=2)
print(json.dumps(STATUS, indent=2))
shutil.make_archive(f"{OUT}_paper_assets", "zip", OUT, "tables"); 
with zipfile.ZipFile(f"{OUT}_paper_assets.zip", "a") as z:
    for f in glob.glob(f"{OUT}/figures/*"): z.write(f, "figures/" + os.path.basename(f))

# %%
# Zip the run output. Model weights (several GB) and the unpacked previous run are left out.
SKIP = {"models", "prev"}          # use {"prev"} to keep the weights too
root_dir = os.path.abspath(OUT)
FINAL_ZIP = os.path.join(os.path.dirname(root_dir), "final_outputs.zip")

with zipfile.ZipFile(FINAL_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    for root, dirs, files in os.walk(root_dir):
        if root == root_dir:
            dirs[:] = [d for d in dirs if d not in SKIP]
        for f in files:
            path = os.path.join(root, f)
            z.write(path, os.path.relpath(path, root_dir))

print(f"{FINAL_ZIP}  ({os.path.getsize(FINAL_ZIP) / 1e6:.1f} MB)")
