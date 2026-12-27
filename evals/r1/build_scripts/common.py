from __future__ import annotations

# Shared constants, prompts and taggers for the R1 query-set build scripts (see ../README.md).
import argparse
import json
import os
import re
import urllib.request
from pathlib import Path

BUILD_DIR = Path(__file__).resolve().parent
REPO_R1_DIR = BUILD_DIR.parent  # the frozen, pre-registered files
OLLAMA = "http://127.0.0.1:11434"  # second pass
OLLAMA_LOCALHOST = "http://localhost:11434"  # first pass
GENERATORS = ["llama3.1:8b", "qwen3:30b-a3b"]  # generation order: llama then qwen
TARGETS = {
    "single_function": 45,
    "multi_function": 40,
    "region_community": 40,
    "budget": 40,
    "body_fit": 30,
    "colour_theme": 30,
    "family_role": 35,
    "guest_type": 40,
}
RAW_PER_GEN = 250  # "about 250 raw candidates per generator"

STRATUM_DESC = {
    "single_function": "ONE occasion outfit for a single function (e.g. what to wear to one mehendi, one haldi, one sangeet, a reception, a cocktail night, an engagement, a puja, a Diwali party).",
    "multi_function": "a WHOLE wedding wardrobe: outfits for several functions of the same wedding (e.g. mehendi + sangeet + wedding + reception) in one request.",
    "region_community": "outfits for a specific regional/community wedding tradition and function (e.g. a Marwari sangeet, Bengali reception, Tamil Brahmin wedding, Punjabi mehendi, Gujarati garba night, Malayali wedding, Sindhi, Kashmiri Pandit, Bihari, Telugu, Maharashtrian, Muslim nikah). Name the community or region in each query.",
    "budget": "outfits where the shopper states an explicit INR budget (e.g. 'under 3k', 'Rs 8000 total', '₹5,000', 'budget 2 lakh for the whole wedding'). Every query must contain an explicit rupee amount.",
    "body_fit": "outfits where the shopper mentions body type, size or fit concerns (e.g. petite, plus size, pear shaped, apple shape, tall and thin, broad shoulders, post-pregnancy, size XL, wants a comfortable relaxed fit).",
    "colour_theme": "outfits where the shopper mentions a colour theme, a specific colour, or a dress code (e.g. pastel theme, 'no red please', all white, jewel tones, 'traditional only', 'indo-western').",
    "family_role": "outfits for a specific family role at the wedding (e.g. bride's sister, groom's father, mama ji, bride's mother, groom's best friend, bhabhi, cousin brother, flower girl, jija ji, dulhan herself, dulha).",
    "guest_type": "outfits from a first-time attendee at an Indian wedding, or an overseas/NRI/foreign guest who does not know what to wear or the dress etiquette (e.g. 'I am from US, first Indian wedding', 'what do I wear as a foreigner').",
}

FUNCTIONS = ["mehendi", "haldi", "sangeet", "wedding ceremony", "reception", "cocktail", "engagement", "puja / pooja", "Diwali party"]
LENGTHS = [
    "mostly very short (3-7 words)",
    "mostly medium (8-15 words)",
    "a mix, including a few long rambling ones of 2 sentences",
]

SYSTEM = (
    "You write realistic search/chat messages that real shoppers type into the chat box of an Indian "
    "wedding and occasion fashion assistant. Output ONLY a JSON array, no commentary."
)


def is_inside_frozen(path: Path) -> bool:
    """Return True if path is evals/r1/ or lies under it.

    Compares the path text, then filesystem identity (os.path.samefile) of the path and each of
    its parents, which catches other spellings such as extended-length or UNC admin-share forms.
    Not complete: an alias rooted below evals/r1/ (a network share or substituted drive that
    points into a subdirectory of it) has no parent equal to evals/r1/ and can go unnoticed, as
    can a filesystem that does not report stable file identities.
    """
    if path == REPO_R1_DIR or REPO_R1_DIR in path.parents:
        return True
    for candidate in (path, *path.parents):
        try:
            if os.path.samefile(candidate, REPO_R1_DIR):
                return True
        except OSError:  # does not exist yet; its parents are still checked
            continue
    return False


def parse_cli(description: str, argv: list[str] | None = None) -> tuple[Path, list[str]]:
    """Return (resolved work dir, positional args); refuse a work dir inside evals/r1/."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--work-dir", type=Path, required=True, help="directory for inputs and outputs")
    ap.add_argument("args", nargs="*", help="script-specific positional arguments")
    ns = ap.parse_intermixed_args(argv)
    work = ns.work_dir.resolve()
    if is_inside_frozen(work):
        ap.error("--work-dir must be outside evals/r1/ (those files are frozen)")
    return work, ns.args


def build_prompt(stratum: str, n: int, call_idx: int, budget_hint: bool) -> str:
    fn = FUNCTIONS[call_idx % len(FUNCTIONS)]
    ln = LENGTHS[call_idx % len(LENGTHS)]
    budget_line = (
        "Every query must include an explicit INR budget written in varied styles (3k, Rs 5000, ₹8,000, under 2 lakh, budget 4000)."
        if stratum == "budget"
        else (
            "About 4 of the 10 queries should mention an explicit INR budget in varied styles (3k, Rs 5000, ₹8,000, under 2k)."
            if budget_hint
            else "About 2 of the 10 queries may mention an explicit INR budget."
        )
    )
    return (
        f"Write {n} DIFFERENT realistic shopper messages of this type: {STRATUM_DESC[stratum]}\n\n"
        "Rules:\n"
        f"- Sound like real people typing quickly: casual, lowercase sometimes, occasional typos, no polished marketing language. Length: {ln}.\n"
        "- About 4 of the 10 should be Hinglish (Hindi written in Roman script mixed with English, e.g. 'mehendi ke liye kuch light chahiye, budget 2k').\n"
        "- Gender mix across the 10: about 4-5 are for a woman, 4 for a man, 1-2 for kids or a mixed group; some may leave gender unstated.\n"
        f"- Vary the function; lean on '{fn}' for a few but include other functions too (mehendi, haldi, sangeet, wedding, reception, cocktail, engagement, puja, Diwali).\n"
        f"- {budget_line}\n"
        "- No personal data, no real people's names, no brand names. Do not copy the example phrases above verbatim.\n"
        "- Each item must be a JSON object with keys: \"query\" (string), \"hinglish\" (true/false), "
        "\"gender\" (one of women, men, kids, mixed, unspecified), \"has_budget\" (true/false).\n"
        f"Return exactly a JSON array of {n} such objects."
    )


def post(path: str, body: dict, timeout: int = 900) -> dict:
    req = urllib.request.Request(
        OLLAMA + path, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - local ollama only
        return json.loads(r.read().decode("utf-8"))


def parse_array(text: str) -> list[dict]:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    a, b = text.find("["), text.rfind("]")
    if a < 0 or b < 0:
        raise ValueError("no array")
    arr = json.loads(text[a : b + 1])
    out = []
    for it in arr:
        if isinstance(it, dict) and isinstance(it.get("query"), str) and it["query"].strip():
            out.append(it)
        elif isinstance(it, str) and it.strip():
            out.append({"query": it})
    if not out:
        raise ValueError("empty")
    return out


def norm(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


STRONG_HI = {"chahiye", "chahie", "chahiyeh", "kuch", "mujhe", "mereko", "karna", "pehenna", "pehen", "pahenna", "dikhao", "batao", "bataiye", "kapde", "kapde", "shaadi", "shadi", "ke liye", "kisi", "nahi", "kaise", "kaun", "konsa", "kaunsa", "accha", "acha", "achha", "sasta", "bahut", "thoda", "lagna", "lagega", "lagegi", "hoga", "hogi", "dulhan ki", "meri", "mera", "mere", "hamare", "humare", "bhai ki", "wala", "wali", "waala", "waali", "chahta", "chahti", "suggest karo", "bata do", "dena", "dedo", "kya", "kyun", "sab", "bhi"}
WEAK_HI = {"hai", "hain", "ho", "ka", "ki", "ke", "se", "mein", "me", "par", "aur", "ya", "hum", "main", "tum", "aap", "toh", "to", "ko", "liye", "lye", "kal", "abhi"}
_STRONG_SINGLE = STRONG_HI - {"bhi", "sab", "kya", "ke liye", "to"}


def tag_hinglish(q: str) -> bool:
    toks = set(norm(q).split())
    nq = norm(q)
    strong = sum(1 for w in _STRONG_SINGLE if (w in toks if " " not in w else w in nq))
    if "ke liye" in nq:
        strong += 1
    # weak words like 'to', 'me', 'ho', 'par' are also English-ish, so require evidence beyond them
    unambiguous_weak = len(toks & {"hai", "hain", "ka", "ki", "ke", "mein", "aur", "hum", "aap", "toh", "ko", "liye", "lye"})
    return strong >= 1 or unambiguous_weak >= 1


_NUM = r"(\d{1,3}(?:,\d{2,3})+|\d+(?:\.\d+)?)"
BUDGET_PATTERNS = [
    re.compile(r"₹\s*" + _NUM + r"\s*(k|lakh|lac|l|thousand)?", re.I),
    re.compile(r"\b(?:rs|inr|rupees?)\.?\s*" + _NUM + r"\s*(k|lakh|lac|l|thousand)?", re.I),
    re.compile(_NUM + r"\s*(?:rs|inr|rupees?|rupaye|rupay)\b", re.I),
    re.compile(r"\b" + _NUM + r"\s*(k|lakh|lac|thousand)\b", re.I),
    re.compile(r"\b(?:budget|under|below|within|upto|up to|max|maximum|around|about|approx)\s*(?:is|of|:)?\s*(?:rs\.?|inr|₹)?\s*" + _NUM + r"\s*(k|lakh|lac|thousand)?\b", re.I),
]


def tag_budget(q: str) -> tuple[bool, int | None]:
    best: int | None = None
    hit = False
    for pat in BUDGET_PATTERNS:
        for m in pat.finditer(q):
            g = m.groups()
            numtxt = next((x for x in g if x and re.match(r"[\d.,]+$", x)), None)
            suf = next((x for x in g if x and re.match(r"[a-zA-Z]+$", x)), None)
            if numtxt is None:
                continue
            try:
                v = float(numtxt.replace(",", ""))
            except ValueError:
                continue
            if suf:
                s = suf.lower()
                v *= 1000 if s in ("k", "thousand") else 100000 if s in ("lakh", "lac", "l") else 1
            # reject years, ages, sizes: bare patterns need a plausible money amount
            if v < 300 or v > 5_000_000:
                continue
            # bare "under/budget N" with small N without unit is ambiguous (sizes): require >= 500
            hit = True
            iv = int(round(v))
            best = iv if best is None else max(best, iv)
    return hit, best


KIDS_W = {"kid", "kids", "child", "children", "toddler", "baby", "boy", "girl", "year old", "yr old", "yo", "bacha", "bachche", "bachcha", "beti", "flower girl", "ring bearer", "nephew", "niece", "teen", "teenager", "ladka", "ladki"}
WOMEN_W = {"bride", "dulhan", "sister", "mom", "mother", "mummy", "maa", "she", "her", "woman", "women", "lady", "ladies", "saree", "sari", "lehenga", "lehnga", "kurti", "anarkali", "gown", "bhabhi", "didi", "aunty", "aunt", "wife", "girlfriend", "bridesmaid", "sharara", "salwar", "dupatta", "choli", "blouse", "mami", "masi", "bua", "nani", "dadi", "daughter", "mehendi outfit", "jewellery", "heels", "gharara", "patiala", "palazzo", "dress", "sis", "female", "girl"}
MEN_W = {"groom", "dulha", "brother", "father", "dad", "papa", "he", "his", "man", "men", "gent", "gents", "sherwani", "bhai", "mama", "uncle", "husband", "boyfriend", "groomsman", "groomsmen", "jija", "jijaji", "nehru", "bandhgala", "jodhpuri", "dhoti", "kurta", "pyjama", "pajama", "blazer", "tuxedo", "suit", "tie", "male", "chacha", "tau", "fufa", "mausa", "nana", "dada", "father in law", "bro", "mens", "men's", "beta", "son"}
MIXED_W = {"family", "couple", "we", "us", "both", "group", "friends", "everyone", "parents", "husband and wife", "our", "all of us", "and i", "and me", "squad", "gang", "hum"}


def tag_gender(q: str) -> str:
    nq = norm(q)
    toks = set(nq.split())

    def has(ws: set[str]) -> bool:
        return any((w in toks) if " " not in w else (w in nq) for w in ws)

    k, w, m, x = has(KIDS_W), has(WOMEN_W), has(MEN_W), has(MIXED_W)
    if "girl" in toks and not ("flower girl" in nq or "year old" in nq):
        k = k or False
    if k and not (w and m and not (toks & {"boy", "girl", "kid", "kids", "child", "children", "toddler", "baby"})):
        # kids words dominate unless clearly adult-gendered; "daughter/son" alone are not kids words here
        return "kids"
    if (w and m) or x and (w or m):
        return "mixed"
    if w:
        return "women"
    if m:
        return "men"
    if x:
        return "mixed"
    return "unspecified"


SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "hinglish": {"type": "boolean"},
            "gender": {"type": "string", "enum": ["women", "men", "kids", "mixed", "unspecified"]},
            "has_budget": {"type": "boolean"},
        },
        "required": ["query", "hinglish", "gender", "has_budget"],
    },
}


if __name__ == "__main__":  # run_judges.sh calls this before it writes anything
    parse_cli("Exit non-zero if --work-dir is inside evals/r1/")
