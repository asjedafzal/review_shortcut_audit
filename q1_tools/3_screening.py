import sys, re, glob
import pandas as pd
# python 3_screening.py merge     (CSV exports in a folder called exports/)
# python 3_screening.py compare   (after both reviewers filled the decision column with include/exclude)

def pick(d, *names):
    for n in names:
        for c in d.columns:
            if c.strip().lower() == n: return d[c]
    return pd.Series([""] * len(d), index=d.index)

def merge():
    parts = []
    for f in glob.glob("exports/*.csv"):
        d = pd.read_csv(f, encoding="utf-8-sig")
        parts.append(pd.DataFrame({"database": f.split("/")[-1][:-4], "title": pick(d, "title", "document title", "article title"),
            "year": pick(d, "year", "publication year"), "doi": pick(d, "doi"), "abstract": pick(d, "abstract", "abstract note")}))
    if not parts: sys.exit("Put your CSV exports in a folder called exports/")
    a = pd.concat(parts, ignore_index=True).fillna("")
    a = a[a.title.astype(str).str.strip() != ""]
    t = a.title.astype(str).str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
    doi = a.doi.astype(str).str.lower().str.strip()
    dup = t.duplicated() | (doi.duplicated() & (doi != ""))
    u = a[~dup].reset_index(drop=True); u.insert(0, "id", range(1, len(u) + 1))
    for r in ["A", "B"]: u.assign(decision="", reason="").to_csv(f"reviewer_{r}.csv", index=False, encoding="utf-8-sig")
    print(f"records {len(a)} | duplicates removed {int(dup.sum())} | to screen {len(u)}")
    print(a.database.value_counts().to_string())

def compare():
    A, B = [pd.read_csv(f"reviewer_{r}.csv", encoding="utf-8-sig") for r in "AB"]
    m = A[["id", "title", "decision"]].merge(B[["id", "decision"]], on="id", suffixes=("_A", "_B"))
    x, y = [m[c].fillna("").str.strip().str.lower() for c in ["decision_A", "decision_B"]]
    blank = ~x.isin(["include", "exclude"]) | ~y.isin(["include", "exclude"])
    if blank.any(): sys.exit(f"{int(blank.sum())} rows still need include or exclude from both reviewers")
    po = (x == y).mean()
    pe = sum((x == k).mean() * (y == k).mean() for k in ["include", "exclude"])
    print(f"screened {len(m)} | agreement {po:.1%} | Cohen's kappa {'undefined' if pe == 1 else round((po - pe) / (1 - pe), 2)}")
    print(f"both include {int(((x == 'include') & (y == 'include')).sum())} | disagreements {int((x != y).sum())}")
    m[x != y].assign(final="").to_csv("disagreements.csv", index=False, encoding="utf-8-sig")

{"merge": merge, "compare": compare}[sys.argv[1]]()
