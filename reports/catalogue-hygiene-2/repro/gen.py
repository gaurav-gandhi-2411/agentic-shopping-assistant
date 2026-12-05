"""Generate the PR evidence files under reports/catalogue-hygiene-2/ and print the census numbers.

Reads the served index (primary checkout, read-only). No network, no LLM, nothing from .env.
"""
import dataclasses
import re
import sys
from pathlib import Path

REPO = Path(r"C:\Users\gaura\ml-projects\agentic-shopping-assistant-wt-hygiene")
sys.path.insert(0, str(REPO))
import pandas as pd

from src.catalogue import cleaning
from src.catalogue import fashion_allowlist as fa
from src.catalogue.cleaning import has_gender_text_conflict, is_kids_item
from src.catalogue.hygiene import retype_dupatta
from src.config.store_registry import public_stores
from src.refresh.gender_hygiene import resolve_gender_frame

OUT = REPO / "reports" / "catalogue-hygiene-2"
OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_parquet(
    r"C:\Users\gaura\ml-projects\agentic-shopping-assistant\data\processed\unified\catalogue.parquet",
    columns=["article_id", "prod_name", "detail_desc", "store", "gender", "product_type_name"],
)
df["public"] = df.store.isin(public_stores())
names = df.prod_name.fillna("")


def md_table(rows: list[tuple], header: tuple) -> str:
    esc = lambda x: str(x).replace("|", "\\|")
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


# ---- 1. kids ---------------------------------------------------------------------------------
NEW = cleaning._KIDS_MARKER_RE
OLD = re.compile(r"\b(junior|juniors|girl|girls|boy|boys|kid|kids)\b", re.IGNORECASE)
descs = df.detail_desc.fillna("")
cleaning._KIDS_MARKER_RE = OLD
df["kids_old"] = [is_kids_item(n, d) for n, d in zip(names, descs)]
cleaning._KIDS_MARKER_RE = NEW
df["kids_new"] = [is_kids_item(n, d) for n, d in zip(names, descs)]
newly = df[df.kids_new & ~df.kids_old]
kids_tbl = (
    df.groupby("store")
    .agg(rows=("store", "size"), kids_before=("kids_old", "sum"), kids_after=("kids_new", "sum"))
    .query("kids_before > 0 or kids_after > 0")
    .sort_values("kids_after", ascending=False)
)
kids_tbl["public"] = [s in public_stores() for s in kids_tbl.index]
text = "# Kids marker: 'Child' / 'Children' (campusshoes)\n\n"
text += f"Local index, {len(df)} rows ({int(df.public.sum())} public). is_kids_item flagged rows per store:\n\n"
text += md_table(
    [(s, r.rows, int(r.kids_before), int(r.kids_after), r.public) for s, r in kids_tbl.iterrows()],
    ("store", "rows", "kids before", "kids after", "public"),
)
text += (
    f"\nTotal flagged: before {int(df.kids_old.sum())}, after {int(df.kids_new.sum())} "
    f"(public: before {int((df.kids_old & df.public).sum())}, after {int((df.kids_new & df.public).sum())}).\n"
)
text += f"\n## All {len(newly)} newly flagged names (every one read)\n\n"
text += md_table(
    sorted((r.store, r.prod_name, r.gender, r.product_type_name) for r in newly.itertuples()),
    ("store", "name", "gender label", "product_type"),
)
(OUT / "kids_child_marker.md").write_text(text, encoding="utf-8")
print("kids", int(df.kids_old.sum()), "->", int(df.kids_new.sum()),
      "public", int((df.kids_old & df.public).sum()), "->", int((df.kids_new & df.public).sum()))
print("newly per store", newly.groupby("store").size().to_dict(), "public", int(newly.public.sum()))

# ---- 2. dupatta retype -----------------------------------------------------------------------
d = df[df.product_type_name.str.lower() == "dupatta"].copy()
d["new"] = [retype_dupatta(p, n) for p, n in zip(d.product_type_name, d.prod_name)]
r = d[d.new.notna()]
k = d[d.new.isna()]
per = r.groupby("store").size().sort_values(ascending=False)
text = "# Dupatta-typed rows re-typed at index load (HYGIENE_RETYPE)\n\n"
text += f"product_type 'dupatta' rows: {len(d)}; re-typed: {len(r)}; kept as dupatta: {len(k)}.\n\n"
text += md_table(
    [(s, n, int((d.store == s).sum()), s in public_stores()) for s, n in per.items()],
    ("store", "re-typed", "dupatta-typed rows", "public"),
)
text += "\nNew types: " + str(r.new.value_counts().to_dict()) + "\n"
for s in per.head(3).index:
    sub = r[r.store == s].drop_duplicates("prod_name")
    ex = sub.sample(min(25, len(sub)), random_state=42)
    text += f"\n## {s}: 25 examples (seed 42, distinct titles of {len(sub)})\n\n"
    text += md_table([(x.prod_name, x.new) for x in ex.itertuples()], ("title", "new type"))
text += "\n## Examples for the other stores (all distinct titles up to 25 each)\n\n"
for s in per.index[3:]:
    sub = r[r.store == s].drop_duplicates("prod_name").head(25)
    text += f"\n### {s}\n\n" + md_table([(x.prod_name, x.new) for x in sub.itertuples()], ("title", "new type"))
ks = k.drop_duplicates("prod_name")
ks = ks[ks.store != "myntra"].sample(40, random_state=42)
text += "\n## 40 kept-dupatta titles (seed 42, non-myntra, distinct)\n\n"
text += md_table([(x.store, x.prod_name) for x in ks.itertuples()], ("store", "title"))
(OUT / "dupatta_retype.md").write_text(text, encoding="utf-8")
print("retype per store", per.to_dict(), "total", len(r), "public", int(r.public.sum()))

# ---- 3. gender fix ---------------------------------------------------------------------------
dec = resolve_gender_frame(df)
df["outcome"] = [x.outcome for x in dec]
df["after"] = [x.after for x in dec]
df["reason"] = [x.reason for x in dec]
ch = df[df.outcome == "corrected"].copy()
amb = df[df.outcome == "ambiguous"]
ch["dir"] = ch.gender + " -> " + ch.after
text = "# Gender fix at index load (HYGIENE_GENDER_FIX): rows changed and samples\n\n"
text += f"Rows changed: {len(ch)} (public {int(ch.public.sum())}). Ambiguous, left unchanged: {len(amb)}.\n\n"
text += md_table(
    [(s, dr, n) for (s, dr), n in ch.groupby(["store", "dir"]).size().items()],
    ("store", "direction", "rows"),
)
text += "\n## 30 random changed rows (seed 42)\n\n"
text += md_table(
    [(x.store, x.prod_name, x.gender, x.after, x.reason) for x in ch.sample(30, random_state=42).itertuples()],
    ("store", "title", "old label", "new label", "rule branch"),
)
text += "\n## 30 random rows the rule saw and left UNCHANGED as ambiguous (seed 42; all ambiguous rows if fewer)\n\n"
text += md_table(
    [(x.store, x.prod_name, x.gender, x.gender, x.reason) for x in amb.sample(min(30, len(amb)), random_state=42).itertuples()],
    ("store", "title", "old label", "new label", "rule branch"),
)
w = df[(df.gender == "women") & [has_gender_text_conflict(n, "women") for n in names]]
rest = w[w.outcome != "corrected"]
text += (
    f"\n## Name says men, label women, NOT changed by the rule ({len(rest)} rows; the rule reads only the "
    "LEADING word)\n\n30 random rows (seed 42):\n\n"
)
text += md_table(
    [(x.store, x.prod_name, x.gender, x.after, x.reason) for x in rest.sample(min(30, len(rest)), random_state=42).itertuples()],
    ("store", "title", "old label", "new label", "rule branch"),
)
(OUT / "gender_fix_samples.md").write_text(text, encoding="utf-8")
print("gender changed per store/dir", ch.groupby(["store", "dir"]).size().to_dict())
print("label=women & name-says-men:", len(w), w.groupby("store").size().to_dict(),
      "corrected", int((w.outcome == "corrected").sum()), "remaining", len(rest), rest.groupby("store").size().to_dict())
g = df[df.prod_name.fillna("").str.contains(r"^\W*girl", case=False, regex=True) & (df.gender == "men")]
print("label=men, name starts Girl:", len(g), g.groupby("store").size().to_dict(), g.outcome.value_counts().to_dict(),
      "kids-flagged", int(g.kids_new.sum()))
g2 = df[df.prod_name.fillna("").str.contains(r"\bgirl", case=False, regex=True) & (df.gender == "men")]
print("label=men, name contains girl (any position):", len(g2), g2.groupby("store").size().to_dict(), "kids-flagged", int(g2.kids_new.sum()))

# ---- 4. allowlist census / voylla veto --------------------------------------------------------
AL = fa.load_allowlist()
rows = list(zip(df.product_type_name, df.prod_name, df.store))


def verdicts(al):
    fa.load_allowlist = lambda: al
    fa._classify_cached.cache_clear()
    seen = {}
    out = []
    for p, n, s in rows:
        k_ = (fa._txt(p), fa._txt(n), (), fa._store_key(s))
        v = seen.get(k_)
        if v is None:
            v = seen[k_] = fa._classify(*k_)
        out.append(v.eligible)
    return out


old = verdicts(dataclasses.replace(AL, bundle_vetoes={}))
new = verdicts(AL)
df["elig_old"], df["elig_new"] = old, new
diff = df[df.elig_old != df.elig_new]
print("allowlist excluded before/after (all rows):", int((~df.elig_old).sum()), int((~df.elig_new).sum()),
      "public:", int((~df.elig_old & df.public).sum()), int((~df.elig_new & df.public).sum()))
print("newly INCLUDED:", int((diff.elig_new & ~diff.elig_old).sum()), "newly EXCLUDED:", int((~diff.elig_new & diff.elig_old).sum()))
ex = df.groupby("store").agg(before=("elig_old", lambda s: int((~s).sum())), after=("elig_new", lambda s: int((~s).sum())))
print("excluded per store changed:", ex[ex.before != ex.after].to_dict("index"))
vtext = "# voylla rakhi + mug/bottle bundles (allowlist Amendment 5)\n\n"
vtext += f"Rows newly excluded: {len(diff)}. All titles:\n\n"
vtext += md_table([(x.article_id, x.prod_name, x.product_type_name) for x in diff.itertuples()], ("article_id", "title", "product_type"))
rx = re.compile(r"\b(mugs?|bottles?|flasks?|tumblers?|cups?|sipper)\b", re.I)
v = df[(df.store == "voylla") & df.prod_name.str.contains("rakhi", case=False) & df.prod_name.map(lambda s: bool(rx.search(s)))]
vtext += f"\nvoylla rakhi + mug/bottle/flask/tumbler/cup/sipper titles in the index: {len(v)} (of which already excluded before: {int((~v.elig_old).sum())}).\n"
vtext += "Not vetoed (not rakhi bundles): 'Mosaic Heart Earrings With Travel Mug Combo', 'Camellia Drop Earrings With Travel Mug Combo' (voylla, type Others).\n"
(OUT / "voylla_rakhi_mug_veto.md").write_text(vtext, encoding="utf-8")
print("voylla rakhi+mug rows", len(v), "already excluded", int((~v.elig_old).sum()), "newly excluded", len(diff))
print(diff.prod_name.tolist())
