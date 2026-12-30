"""
IntentParser (F3) — deterministic, zero-LLM query → structured intent.

parse_intent(raw_query) → IntentV1
merge_with_context(intent, session_context) → IntentV1

Imports only two project modules, both standard library only (wearer, suits), so it can be
tested and used in isolation without loading the catalogue, index, or LLM layers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.agents.wearer import for_kids_only, wearer_gender
from src.catalogue.suits import suit_in_message

# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class IntentV1:
    """Structured intent extracted from a single user turn."""

    garment_type: str | None  # "dress" | "kurti" | "shorts" | ... | None
    gender: str | None  # "women" | "men" | "unisex" | None
    colour: str | None  # canonical colour string | None
    occasion: str | None  # canonical occasion slug | None
    budget_max_inr: int | None  # upper budget bound in INR, or None
    store_filter: list[str] = field(default_factory=list)  # explicit store mentions
    raw_query: str = ""  # original text, NEVER modified
    is_product_query: bool = False  # True → product search path
    # P3 body-type-aware guidance (see src/agents/outfit/body_type.py for the
    # full registry). body_type is one of BASE_SHAPE_SLUGS there, or None.
    body_type: str | None = None
    body_modifiers: list[str] = field(default_factory=list)
    # True when the user asked a body-type QUESTION with no shape stated
    # ("what suits my body type") — routes to a deterministic clarify message
    # rather than product search (see graph.py's router_node short-circuit).
    wants_body_type_guidance: bool = False
    # Vague price adjective ("cheap lehenga", "expensive saree") that carries no
    # literal INR number — see _extract_budget's docstring for why this is a
    # separate field rather than a guessed threshold. A downstream consumer
    # (graph.py) resolves this against the retrieved candidate pool's own price
    # distribution rather than a hardcoded cutoff.
    price_qualifier: str | None = None  # "cheap" | "expensive" | None
    # Formality/embellishment softener ("not too flashy", "minimalist saree") —
    # signal for a downstream ranking consumer (graph.py, next wave) to penalize
    # heavily embellished items. Extraction only; no ranking wiring here.
    formality_softener: str | None = None  # "flashy" | "minimalist" | "comfortable" | None
    # Second garment type for a genuine two-garment "X and Y" / "X & Y" query
    # (e.g. "sports bra and leggings", "kurta and palazzo") — see
    # _extract_garment_types' docstring for the split/merge mechanism and the
    # distinct-type judgment call. None for every single-garment query
    # (the overwhelming majority) and for every existing caller that only
    # ever reads `garment_type` — this field is purely additive, never
    # changes garment_type's own type or meaning.
    garment_type_secondary: str | None = None
    # The clothes are for a child and nobody else; the catalogue's kids' items are never shown.
    for_kids: bool = False


# ---------------------------------------------------------------------------
# Compound garment terms  (longest first so "dress shirt" beats "shirt")
# ---------------------------------------------------------------------------

_COMPOUND_TERMS: dict[str, str] = {
    "dress shirt": "shirt",
    "co-ord set": "coord",
    "co ord set": "coord",
    "coord set": "coord",
    "co-ord": "coord",
    "dungaree dress": "dress",
    "shirt dress": "dress",
    "jacket dress": "dress",
    "skirt suit": "coord",
    # "palazzo pants" prevents "pants" (trousers rule) from overriding "palazzo" via
    # rightmost-match logic when both appear in the same two-word phrase.
    "palazzo pants": "palazzo",
    # 2026-07-13 fix: "kurta pajama"/"pyjama" queries were resolving to
    # garment_type="nightwear" — "pajama" is rightmost and wins the position
    # scan over "kurta" (see _GARMENT_RULES's nightwear rule). These are ethnic
    # kurta-pajama SETS, not nightwear. Deliberately narrow to the kurta-
    # combination phrases only — bare "pyjama set"/"pajama set" (no "kurta")
    # must still resolve to nightwear (genuine men's pyjama-only sets).
    # Mirrored in src/catalogue/normalizer.py's _COMPOUND_TERMS (same algorithm,
    # see this file's module docstring).
    "kurta and pyjama": "kurta",
    "kurta pyjama": "kurta",
    "kurta pajama": "kurta",
    "kurta and pajama": "kurta",
    # Wave 9 activewear vocabulary (2026-07-24, multi-garment "X and Y" fix
    # follow-up): mirrors src/catalogue/normalizer.py's identical compound
    # entries (same module-docstring "keep in sync" convention as the
    # kurta-pajama entries above). Must be compound-table entries, not
    # position-scan rules, because the bare noun they end in ("bra"/"pants")
    # is already claimed by an existing generic rule (innerwear's "\bbra\b",
    # trousers' "\bpants\b") that would otherwise win the rightmost-noun
    # scan. Ground-truth verified: the unified catalogue's product_type_name
    # column has 21 "sports_bra", 13 "cargo_pants", 4 "track_pants" rows
    # written by adapter.py's normalize_garment_type() at ingest time using
    # these exact canonical strings — this file must resolve queries to the
    # SAME strings for the product_type_name filter to actually match them.
    # Live-proven gap this closes: before this fix, "sports bra" resolved to
    # the generic "innerwear" garment_type here (not "sports_bra"), so a
    # "sports bra and leggings" query's single-valued garment_type extraction
    # never even had a chance to name the right facet, let alone a second one.
    "sports bra": "sports_bra",
    "track pants": "track_pants",
    "cargo pants": "cargo_pants",
}

_COMPOUND_SORTED: list[tuple[str, str]] = sorted(
    _COMPOUND_TERMS.items(), key=lambda kv: len(kv[0]), reverse=True
)

# ---------------------------------------------------------------------------
# Garment rules — order matters; first list order drives "last match wins"
# via position tracking (same algorithm as normalizer.py).
# ---------------------------------------------------------------------------

_GARMENT_RULES: list[tuple[str, str]] = [
    (r"\bshorts?\b", "shorts"),
    # Skort ("skirt" + "shorts" hybrid) is a distinct real catalogue noun —
    # does not share a substring with "shorts" above, no compound entry
    # needed. Mirrors src/catalogue/normalizer.py's identical rule.
    (r"\bskorts?\b", "skort"),
    (r"\bminiskirt\b|\bmini skirt\b", "skirt"),
    (r"\bskirts?\b", "skirt"),
    (r"\btrouser\b|\btrousers\b|\bpants\b|\bchino\b|\bchinos\b", "trousers"),
    (r"\bjean\b|\bjeans\b|\bdenim\b", "jeans"),
    # Wave 9 activewear vocabulary (2026-07-24, multi-garment "X and Y" fix
    # follow-up): "leggings"/"joggers" were entirely unrecognised — a query
    # naming either resolved garment_type=None, so it never had a chance to
    # hard-filter product_type_name at all. Ground-truth verified: catalogue
    # product_type_name has 76 "leggings" + 10 "joggers" rows (plus more
    # under Title-case store-label variants matched case-insensitively by
    # hybrid_search's product_type_name filter). "leggings" never collides
    # with the generic "\bpants\b" rule (distinct word), so it's a plain
    # position-scan rule, not a compound entry. "joggers"/"sweatpants" are
    # merged into one canonical value — mirrors normalizer.py's identical
    # merge (this catalogue's own silvertraq "TraqEase Sweatpants" listing is
    # grouped under product_type "Joggers" by the store itself, so this is
    # not inventing a distinction the data doesn't make).
    (r"\bleggings?\b", "leggings"),
    (r"\bjoggers?\b|\bsweatpants?\b", "joggers"),
    (r"\bsarees?\b|\bsari\b", "saree"),
    (r"\blehengas?\b", "lehenga"),
    (r"\banarkalis?\b", "anarkali"),
    (r"\bshararas?\b", "sharara"),
    (r"\bpalazzos?\b", "palazzo"),
    (r"\bkurtis?\b", "kurti"),
    (r"\bkurtas?\b", "kurta"),
    (r"\bdupattas?\b", "dupatta"),
    (r"\bsalwars?\b", "salwar"),
    # 2026-07-24 fix (multi-garment "X and Y" test coverage): "churidar" had
    # NO garment_type resolution at all — neither here nor in
    # src/catalogue/normalizer.py (verified: zero catalogue rows have
    # product_type_name=="churidar"; the 476 prod_name rows mentioning
    # "churidar" are almost all kurta-with-churidar SETS normalized to
    # garment_type="kurta", the dominant noun). Mapping it to the catalogue's
    # existing "salwar" facet (14 real rows) rather than inventing an unbacked
    # distinct value — churidar is a close, commonly-interchanged salwar
    # variant, and this file cannot normalize the catalogue's own
    # product_type_name column (that is normalizer.py's job, out of scope
    # here — see this fix's commit message). Thin inventory is a known,
    # separately-scoped catalogue-side gap, not something this query-side
    # rule can grow on its own.
    (r"\bchuridar\b", "salwar"),
    (r"\bmonokini\b|\bswimsuit\b|\bbikini\b|\bswimwear\b", "swimwear"),
    (r"\bjumpsuit\b|\bplaysuit\b", "jumpsuit"),
    (r"\bblazers?\b", "blazer"),
    (
        r"\bjackets?\b|\bcoats?\b|\bbomber\b|\bpuffer\b|\bwindcheater\b|\bparka\b|\banorak\b",
        "outerwear",
    ),
    (r"\bsweater\b|\bsweatshirt\b|\bhoodie\b|\bcardigan\b|\bknitwear\b", "knitwear"),
    (r"\bdress(?:es)?\b|\bgown\b", "dress"),
    # Negative lookbehind prevents matching the "shirt" fragment inside "t-shirt"/"tshirt".
    (r"(?<!t-)(?<!t)\bshirts?\b", "shirt"),
    (r"\bblouses?\b", "blouse"),
    (r"\btunics?\b", "tunic"),
    (r"\bt-?shirts?\b|\btees?\b", "top"),
    (r"\btops?\b", "top"),
    (r"\bvest\b|\btank\b", "vest"),
    (
        r"\bfootwear\b|\bshoe\b|\bshoes\b|\bsandal\b|\bsandals\b|\bsneaker\b|\bsneakers\b"
        r"|\bheels?\b|\bboot\b|\bboots\b|\bflats?\b|\bslipper\b|\bslippers\b"
        # 2026-07-19 fix: "juttis for a lehenga" was resolving garment_type=
        # "lehenga" instead of the actually-requested footwear item — jutti/
        # mojari/kolhapuri/chappal (ethnic footwear nouns, real inventory per
        # src/catalogue/normalizer.py's identical 2026-07-19 fix) were entirely
        # absent from this rule, so a query naming both a footwear noun and an
        # ethnic-wear noun ("lehenga") had only the ethnic noun as a candidate
        # match and it won by default. Mirrored from normalizer.py's
        # _GARMENT_RULES footwear rule (same terms, same reasoning) — these two
        # files' rule sets are meant to stay in sync (see module docstring).
        r"|\bjutti\b|\bjuttis\b|\bmojari\b|\bmojaris\b|\bkolhapuri\b|\bkolhapuris\b"
        r"|\bchappal\b|\bchappals\b",
        "footwear",
    ),
    (r"\bhandbag\b|\btote\b|\bcrossbody\b|\bpurse\b|\bclutch\b|\bbag\b", "bag"),
    # 2026-07-23 fix: "gold jewellery for a wedding" was resolving garment_type=
    # None (no jewellery noun recognised at all) so merge_with_context() silently
    # inherited the PRIOR turn's garment_type from session context instead —
    # live-proven: after "juttis for a lehenga" (garment_type="footwear"), the
    # very next turn "gold jewellery for a wedding" hard-filtered to
    # product_type_name="footwear" and returned juttis again. "necklace"/
    # "earrings"/"jhumka" use the exact garment_type strings that are also real,
    # distinct catalogue product_type_name facet values (see
    # src/catalogue/normalizer.py's identical jewellery-noun rule, which this
    # mirrors per this file's module docstring); "jewellery"/"jewelry" maps to
    # the catalogue's own generic "jewellery" bucket, matching the auto-facet
    # extractor's (graph.py search_node) independent literal-value match that
    # already resolves a FRESH "gold jewellery for a wedding" turn correctly.
    (r"\bnecklaces?\b", "necklace"),
    (r"\bearrings?\b", "earrings"),
    (r"\bjhumkas?\b", "jhumka"),
    (r"\bjewellery\b|\bjewelry\b", "jewellery"),
    (r"\bco-?ord\b", "coord"),
    (r"\bkaftans?\b", "kaftan"),
    (r"\bbodysuit\b|\blingerie\b|\bbra\b", "innerwear"),
    (r"\bnightgown\b|\bnight\s+gown\b|\bpyjama\b|\bpajama\b|\bnight\s?suits?\b", "nightwear"),
    # 2026-07-11 catalogue-gap follow-up: the catalogue's single sherwani was
    # given its own product_type_name facet (scripts/patch_thin_category_
    # facets.py) so a "sherwani for X" query can hard-filter to it instead of
    # relying on embedding similarity alone. "bandhgala" has zero current
    # inventory but costs nothing to recognise for when/if it's added.
    (r"\bsherwanis?\b", "sherwani"),
    (r"\bbandhgalas?\b", "bandhgala"),
]

_COMPILED_GARMENT_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(pattern, re.IGNORECASE), gtype) for pattern, gtype in _GARMENT_RULES
]

# Preposition barrier — stop garment search after "for/under/with/to"
_BARRIER_RE = re.compile(r"\b(for|under|with|to)\b", re.IGNORECASE)

# ---------------------------------------------------------------------------
# Gender rules — scan in order. EXPLICIT gender words/relations (either gender)
# always win over garment-implied heuristics: "kurta" is unisex in this
# catalogue (it stocks men's kurtas), so "kurta for men" must not fall through
# to a garment-based "women" guess before the explicit "men" word is checked.
# Garment-implied rules only fire as a fallback when no explicit word matched
# (2026-07-11: found live via a post-deploy proof — "printed kurta for men"
# was resolving to gender=women in production because the old ordering
# checked "kurta" as a women-marker before the explicit "men" rule).
# ---------------------------------------------------------------------------

# Said outright. "her"/"him" come last: in "for her husband" the husband is the wearer.
_STATED_GENDER: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bwomen\b|\bwoman\b|\bwomens\b|\bladies\b|\bfemale\b|\bgirl\b"), "women"),
    (re.compile(r"\bmen\b|\bman\b|\bmens\b|\bmale\b"), "men"),
]
_COMPILED_GENDER: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bher\b|\bshe\b"), "women"),
    (re.compile(r"\bhim\b|\bhe\b"), "men"),
    # Garment-implied fallback. "kurta" is deliberately excluded: this catalogue stocks men's kurtas too.
    (re.compile(r"\bsherwanis?\b|\bbandhgalas?\b"), "men"),
    (
        re.compile(
            r"\bsarees?\b|\bkurtis?\b|\blehengas?\b|\bdupattas?\b|\banarkalis?\b|\bshararas?\b|\bpalazzos?\b"
        ),
        "women",
    ),
]

# ---------------------------------------------------------------------------
# Colour map — sorted longest-first so "dark blue" beats "blue"
# ---------------------------------------------------------------------------

_COLOUR_MAP: dict[str, str] = {
    "black": "Black",
    "white": "White",
    "red": "Red",
    "blue": "Blue",
    "dark blue": "Dark Blue",
    "light blue": "Light Blue",
    "navy": "Navy Blue",
    "navy blue": "Navy Blue",
    "grey": "Grey",
    "gray": "Grey",
    "dark grey": "Dark Grey",
    "light grey": "Light Grey",
    "pink": "Pink",
    "light pink": "Light Pink",
    "green": "Green",
    "dark green": "Dark Green",
    "yellow": "Yellow",
    "orange": "Orange",
    "purple": "Purple",
    "beige": "Beige",
    "cream": "Cream",
    "off white": "Off White",
    "brown": "Brown",
    "khaki": "Khaki",
    "turquoise": "Turquoise",
    # Phase A colour-backfill extension (2026-07-06) — common catalogue colours that
    # were missing from the base map, added so query-side colour parsing and the
    # catalogue-side colour backfill (src/catalogue/cleaning.py) share one vocabulary.
    #
    # 2026-07-11 correction: these nine synonyms (mustard/burgundy/maroon/charcoal/
    # peach/olive/teal/cream/lavender) were originally collapsed onto an approximate
    # NEIGHBOURING catalogue value (e.g. mustard -> Yellow) instead of the catalogue's
    # own distinct value — live-proven: the catalogue has 58 distinct colour_group_name
    # values, and each of these nine has its OWN well-populated bucket (Navy Blue=770,
    # Mustard=295, Burgundy=136, Maroon=478, Charcoal=83, Peach=244, Olive=239, Teal=179,
    # Cream=131, Lavender=91 items) that a query naming that colour was silently never
    # matching. Now maps to the catalogue's own exact value; _COLOUR_FAMILY below
    # additionally widens the RETRIEVAL FILTER (not this display/scoring value) to the
    # near-synonym neighbours so genuinely mistagged items aren't newly excluded.
    "mustard": "Mustard",
    "burgundy": "Burgundy",
    "maroon": "Maroon",
    "wine": "Dark Red",  # no exact catalogue value for "wine" — Dark Red remains closest
    "lavender": "Lavender",
    "charcoal": "Charcoal",
    "peach": "Peach",
    "olive": "Olive",
    "teal": "Teal",
    "rust": "Rust",
    # 2026-07-13 fix: "pastel" is a family adjective, not a specific hue, so it
    # maps to its own synthetic canonical "Pastel" (deliberately NOT reusing an
    # existing catalogue value like "Light Pink" here — that would also widen
    # genuine "light pink" queries via the _COLOUR_FAMILY entry below). See
    # _COLOUR_FAMILY for the widened retrieval-filter tuple; all six member
    # colours verified present in the catalogue's colour_group_name column
    # (data/processed/unified/catalogue.parquet): Light Pink=418, Light Blue=425,
    # Lavender=128, Cream=243, Light Beige=16, White=2838 items.
    "pastel": "Pastel",
}

_COLOUR_SORTED: list[tuple[str, str]] = sorted(
    _COLOUR_MAP.items(), key=lambda kv: len(kv[0]), reverse=True
)

# Colour-family groups for RETRIEVAL FILTERING only (see 2026-07-11 correction above) —
# when a query's colour resolves to one of these keys, the filter widens to the whole
# tuple (isin match, see hybrid_search._facet_value_matches) instead of the single exact
# value, so "navy blue blazer" also catches items the catalogue tagged plain "Dark Blue".
# Deliberately NOT used for display/scoring (intent.colour, colour_score) — a rationale
# should still say "navy", not "navy or dark blue".
_COLOUR_FAMILY: dict[str, tuple[str, ...]] = {
    "Navy Blue": ("Navy Blue", "Dark Blue"),
    "Mustard": ("Mustard", "Yellow"),
    "Burgundy": ("Burgundy", "Dark Red", "Maroon"),
    "Maroon": ("Maroon", "Dark Red", "Burgundy"),
    "Dark Red": ("Dark Red", "Maroon", "Burgundy"),
    "Charcoal": ("Charcoal", "Dark Grey"),
    "Peach": ("Peach", "Light Pink"),
    "Olive": ("Olive", "Khaki"),
    "Teal": ("Teal", "Turquoise", "Turquoise Blue"),
    "Cream": ("Cream", "Light Beige"),
    "Lavender": ("Lavender", "Purple"),
    "Pastel": ("Light Pink", "Light Blue", "Lavender", "Cream", "Light Beige", "White"),
}


def colour_filter_values(colour: str | None) -> tuple[str, ...] | str | None:
    """Return the retrieval-filter value for a canonical colour: the family
    tuple if `colour` is a known-fragmented catalogue bucket (see
    _COLOUR_FAMILY), else the colour unchanged. None passes through as None.
    """
    if not colour:
        return colour
    return _COLOUR_FAMILY.get(colour, colour)

# ---------------------------------------------------------------------------
# Occasion map — sorted longest-first
# ---------------------------------------------------------------------------

_OCCASION_MAP: dict[str, str] = {
    "smart casual": "smart_casual",
    "date night": "party_evening",
    "ring ceremony": "engagement",
    "wedding": "wedding_guest",
    "shaadi": "wedding_guest",
    # Mapped to party_evening (EITHER register, same as "party"/"evening"/
    # "date night") rather than an ethnic-heavy slug: an anniversary
    # celebration is generically festive, not specifically ethnic. 515 rows,
    # mixed jewellery-gift framing plus genuine festive/party wear; the
    # jewellery-gift framing is not a merchandise-leak risk here since
    # jewellery is explicitly protected from the occasion-merchandise gate
    # (see cleaning.py's _OCCASION_MERCHANDISE_TYPES docstring).
    "anniversary": "party_evening",
    # Audited and deliberately NOT mapped -- too thin/ambiguous in the
    # catalogue to justify an occasion mapping (re-check catalogue support
    # before re-litigating): "mundan" (2 rows, neither clearly mundan-
    # specific), "griha pravesh" (4 rows, all sarees but very thin),
    # "housewarming" (5 rows, 3 of 5 are non-apparel religious idols).
    "sangeet": "sangeet",
    "haldi": "haldi",
    "mehendi": "mehendi",
    "mehndi": "mehendi",
    "reception": "reception",
    "cocktail": "party_evening",
    "engagement": "engagement",
    "roka": "engagement",
    "sagai": "engagement",
    "puja": "festive_puja",
    "festive": "festive_puja",
    # Wave 8 festival-occasion expansion — siblings of festive_puja/sangeet,
    # not replacements. "chaniya choli"/"rakhi" also appear as garment/product
    # nouns elsewhere in the catalogue, but this dict is occasion-only and
    # independent of _GARMENT_RULES/_COMPOUND_TERMS, so no collision.
    "deepavali": "diwali",
    "diwali": "diwali",
    "navratri": "navratri",
    "garba": "navratri",
    "dandiya": "navratri",
    "chaniya choli": "navratri",
    "karwa chauth": "karva_chauth",
    "karva chauth": "karva_chauth",
    "raksha bandhan": "raksha_bandhan",
    "rakhi": "raksha_bandhan",
    "eid": "eid",
    "ethnic": "traditional_ethnic",
    "traditional": "traditional_ethnic",
    "party": "party_evening",
    "evening": "party_evening",
    "office": "office",
    "work": "office",
    "casual": "casual",
    "formal": "office",
    "beach": "casual",
    "brunch": "casual",
    # Wave 9 (2026-07-23): activewear/gym expansion — checked against
    # _GARMENT_RULES/_COMPOUND_TERMS/_BODY_TYPE_MAP: none of these six
    # phrases collide (body_type's "athletic frame"/"athletic build" are
    # distinct longer phrases that never match on "athletic wear" alone;
    # occasion/body_type are independent IntentV1 fields regardless). "yoga"
    # deliberately resolves to the same "gym" slug rather than a dedicated
    # one — see occasions.py's "gym" entry docstring.
    "gym": "gym",
    "workout": "gym",
    "work out": "gym",
    "athleisure": "gym",
    "athletic wear": "gym",
    "yoga": "gym",
    # 2026-08-06: this whole cluster (bridal/groom/dulhan/baraat/nikah/bride)
    # is DELIBERATELY placed LAST in the dict, not alongside "wedding"/
    # "shaadi" above where it used to live. _extract_occasion() resolves
    # same-LENGTH ties by dict insertion order (Python's sort is stable, so
    # equal-length keys keep their relative input order) -- these are
    # generic wedding-PARTY-ROLE words, not ceremony names, so when a query
    # names both (a real, live-proven case: "haldi ceremony outfit for the
    # bride's friend" -- expected occasion "haldi", not "wedding_guest"),
    # the actual ceremony name must win. Moving this cluster to the end
    # means it can never win a same-length tie against any other occasion
    # term in this dict, only against each other or truly unmatched text.
    # Live-proven regression this fix closes (found via eval_gate's own
    # "intent all-exact" metric dropping 94.4% -> 93.9% when "bride" was
    # first added alongside "wedding"/"shaadi"/"groom" above): "bride" (5
    # chars) tied with "haldi" (5 chars) and, being inserted earlier, won
    # every time -- "haldi ceremony outfit for the bride's friend" resolved
    # occasion="wedding_guest" instead of the correct "haldi". Any future
    # gendered wedding-role term (another relation/role noun, not a new
    # ceremony) belongs in THIS block, not up with "wedding"/"shaadi".
    #
    # "bridal" was previously unmapped (flagged as a known gap in
    # eval/fixtures/strict_gold_labels.yaml's kids_leak_001 note), which left
    # EVERY occasion-gated protection -- the merchandise gate, loungewear
    # gate, ethnic/western coherence gates, footwear-required gate -- inert
    # for any "bridal ..." query (they all no-op when occasion_slug is None),
    # not just the merchandise-hamper leak that surfaced it (2026-07-30).
    # Mapped to the existing wedding_guest slug rather than a new occasion:
    # a bridal look is register-consistent with wedding_guest (ETHNIC_HEAVY,
    # formality 4), and the catalogue has no dedicated "bridal" Occasion entry.
    "bridal": "wedding_guest",
    # 2026-07-30 audit of remaining wedding-adjacent gaps (word-boundary regex
    # over prod_name + detail_desc in catalogue.parquet). Mapped to
    # wedding_guest, register-consistent with "wedding"/"shaadi"/"bridal":
    # "groom" (494 rows: groom jewellery, tuxedos, pagdi) is strong wedding-
    # formal-menswear signal; "baraat" (84 rows: sherwanis, bandhgalas,
    # Jodhpuri sets) is the groom's ceremonial procession; "nikah" (24 rows:
    # groom sherwanis, sadri sets) is the Muslim wedding ceremony, same
    # register; "dulhan" (only 8 rows but 100% genuinely bridal-specific --
    # Hindi for "bride") is low-volume but zero-noise, unlike the terms
    # rejected below.
    "groom": "wedding_guest",
    "dulhan": "wedding_guest",
    "baraat": "wedding_guest",
    "nikah": "wedding_guest",
    # 2026-08-06 (gender-inference-gap audit follow-up): "bride" -- the
    # English counterpart to the already-mapped "dulhan" -- was never
    # audited/added at the same time. 1,358 rows word-boundary matching
    # "bride" in prod_name/detail_desc (31 in prod_name alone: Necklace,
    # Earrings, Oddiyanam, Jewelry, Nath, Bangles -- 100% genuine bridal
    # jewellery/apparel), zero collision risk (word-boundary correctly
    # excludes "bridesmaid"/"bridge").
    "bride": "wedding_guest",
}

_OCCASION_SORTED: list[tuple[str, str]] = sorted(
    _OCCASION_MAP.items(), key=lambda kv: len(kv[0]), reverse=True
)

# ---------------------------------------------------------------------------
# P3: body-type map — sorted longest-first (same algorithm as colour/occasion).
#
# Kept as a LOCAL copy rather than importing src.agents.outfit.body_type.
# SYNONYMS, deliberately: this module's docstring states a zero-project-import
# invariant so IntentParser stays testable/usable without loading the
# catalogue/index/LLM layers. Keep this in sync with body_type.py's SYNONYMS
# dict when either changes (same established pattern as _OCCASION_MAP here
# duplicating occasions.py's OCCASIONS slugs).
# ---------------------------------------------------------------------------

_BODY_TYPE_MAP: dict[str, str] = {
    # pear
    "pear shaped": "pear",
    "pear-shaped": "pear",
    "pear shape": "pear",
    "pear": "pear",
    "triangle body": "pear",
    "curvy hips": "pear",
    "hip-forward": "pear",
    "hip forward": "pear",
    # apple
    "apple shaped": "apple",
    "apple-shaped": "apple",
    "apple shape": "apple",
    "apple": "apple",
    "round shape": "apple",
    "rounder middle": "apple",
    "midsection-forward": "apple",
    # hourglass
    "hourglass shaped": "hourglass",
    "hourglass-shaped": "hourglass",
    "hourglass shape": "hourglass",
    "hourglass": "hourglass",
    "balanced curves": "hourglass",
    # rectangle
    "rectangle shaped": "rectangle",
    "rectangle-shaped": "rectangle",
    "rectangle shape": "rectangle",
    "rectangle": "rectangle",
    "straight frame": "rectangle",
    "athletic frame": "rectangle",
    "athletic build": "rectangle",
    # inverted triangle (shared with men's broad-shoulder build — see
    # body_type.py's BASE_SHAPES["inverted_triangle"] men's garment rules)
    "inverted triangle": "inverted_triangle",
    "inverted-triangle": "inverted_triangle",
    "broad-shouldered": "inverted_triangle",
    "broad shouldered": "inverted_triangle",
    # men's broad-build phrasing (2026-07-25) — kept in sync with
    # body_type.py's SYNONYMS dict; see that dict's comment for why these are
    # deliberately multi-word (never a bare word that could misfire on an
    # ordinary garment-fit query).
    "muscular build": "inverted_triangle",
    "broad build": "inverted_triangle",
    "broad frame": "inverted_triangle",
    "heavy build": "inverted_triangle",
    "heavier build": "inverted_triangle",
    "stocky build": "inverted_triangle",
    # lean_build (men's-only, new slug — see body_type.py's module docstring)
    "slim build": "lean_build",
    "lean build": "lean_build",
    "slender build": "lean_build",
    "narrow frame": "lean_build",
    # modifiers
    "plus size": "plus_size",
    "plus-size": "plus_size",
    "curvy": "plus_size",
    "petite": "petite",
    "tall": "tall",
    # short_build (men's-only, new slug)
    "short height": "short_build",
    "shorter build": "short_build",
    "short build": "short_build",
    "short stature": "short_build",
}

_BASE_SHAPE_SLUGS: frozenset[str] = frozenset(
    {"pear", "apple", "hourglass", "rectangle", "inverted_triangle", "lean_build"}
)
_MODIFIER_SLUGS: frozenset[str] = frozenset({"petite", "tall", "plus_size", "short_build"})

_BODY_TYPE_SORTED: list[tuple[str, str]] = sorted(
    _BODY_TYPE_MAP.items(), key=lambda kv: len(kv[0]), reverse=True
)

# "What suits my body type" / "which styles suit me" / "what should I wear
# for my body type" — a body-type QUESTION with no shape stated.
_BODY_TYPE_QUESTION_RE = re.compile(
    r"\bwhat\s+suits\s+my\s+body(?:\s+type)?\b"
    r"|\bwhich\s+styles?\s+suit(?:s)?\s+me\b"
    r"|\bwhat\s+should\s+i\s+wear\s+for\s+my\s+body(?:\s+type)?\b"
    r"|\bwhat.?s\s+my\s+body\s+type\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Store names
# ---------------------------------------------------------------------------

_STORES: frozenset[str] = frozenset(
    {"myntra", "flipkart", "snitch", "fashor", "powerlook", "virgio",
     "berrylush", "globalrepublic", "libas"}
)

# ---------------------------------------------------------------------------
# Budget regex patterns
# ---------------------------------------------------------------------------

# "under ₹1000", "below 2000", "less than 1500", "up to 3000", "max 500", "within 800"
_BUDGET_EXACT_RE = re.compile(
    r"(?:under|below|less\s+than|up\s+to|max|within|upto)\s*[₹rs\.]*\s*(\d[\d,]*)",
    re.IGNORECASE,
)

# "around 1000", "about 1500", "approximately 800"
_BUDGET_APPROX_RE = re.compile(
    r"(?:around|about|approximately)\s*[₹rs\.]*\s*(\d[\d,]*)",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Price qualifier — vague adjectives with no literal INR number attached
# (see IntentV1.price_qualifier docstring). Checked independently of
# _BUDGET_EXACT_RE/_BUDGET_APPROX_RE — a query can carry both ("cheap lehenga
# under 3000" keeps its exact budget_max_inr AND price_qualifier="cheap").
# ---------------------------------------------------------------------------

_PRICE_QUALIFIER_CHEAP_RE = re.compile(
    r"\bcheap\b|\bbudget[\s-]friendly\b|\binexpensive\b|\baffordable\b",
    re.IGNORECASE,
)
_PRICE_QUALIFIER_EXPENSIVE_RE = re.compile(
    r"\bexpensive\b|\bpremium\b|\bhigh[\s-]end\b|\bluxury\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Formality softener — "not too flashy"/"minimalist" style phrases signalling
# the wearer wants low embellishment/heaviness (see IntentV1.formality_softener
# docstring). "not too X" phrases are checked before bare "flashy" so
# "not too flashy" resolves to "minimalist", not "flashy".
# ---------------------------------------------------------------------------

_FORMALITY_MINIMALIST_RE = re.compile(
    r"\bnot\s+too\s+flashy\b|\bminimalist\b|\bsimple\b|\bunderstated\b|\bsubtle\b",
    re.IGNORECASE,
)
_FORMALITY_COMFORTABLE_RE = re.compile(
    r"\bnot\s+too\s+heavy\b|\bcomfortable\b",
    re.IGNORECASE,
)
_FORMALITY_FLASHY_RE = re.compile(r"\bflashy\b", re.IGNORECASE)

# ---------------------------------------------------------------------------
# Product-query signals
# ---------------------------------------------------------------------------

_BUY_SIGNAL_RE = re.compile(
    # "need" and "want" are intentionally omitted here — they are too broad
    # ("I need advice", "I want to chat") would false-positive.  Garment-type
    # detection already handles "I need a jacket" / "I want a dress" via the
    # noun itself.  Explicit verbs below are unambiguously shopping-intent signals.
    r"\b(buy|shop|find|show|get|looking\s+for|search\s+for"
    r"|suggest|recommend|help\s+me\s+(?:buy|find|get|pick))\b",
    re.IGNORECASE,
)

_REFINEMENT_RE = re.compile(
    r"\b(in\s+(?:blue|red|black|white|green|yellow|pink|purple|grey|beige|orange|brown)"
    r"|cheaper|more\s+formal|more\s+casual|different\s+colo(?:u)?r"
    r"|change\s+colo(?:u)?r|similar|something\s+like\s+this|like\s+these)\b",
    re.IGNORECASE,
)

# Catch "show me more" as a product continuation
_MORE_RE = re.compile(r"\bshow\s+me\s+more\b", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


# In Indian English "traditional dress" means ethnic clothes; the catalogue's "dress" type is western dresses.
_ETHNIC_DRESS_RE = re.compile(
    r"\b(?:traditional|ethnic|desi|punjabi|rajasthani|gujarati|marathi|bengali|south\s+indian|indian)"
    r"\s+(?:(?:punjabi|rajasthani|gujarati|marathi|bengali|indian|wedding|ethnic)\s+)?dress(?:es)?$"
)


def asks_for_ethnic_dress(text: str) -> bool:
    """True for "traditional punjabi dress": clothes in general, not the western garment."""
    return any(_ETHNIC_DRESS_RE.search(text.lower()[: m.end()]) for m in re.finditer(r"dress(?:es)?\b", text.lower()))


def _extract_garment_type(text_lower: str) -> str | None:
    """Run compound-term lookup then position-aware garment rule scan.

    Mirrors the normalizer.py algorithm:
    1. Compound table (longest-first, first match wins).
    2. Full rule scan with position tracking.
    3. Preposition barrier — discard matches after the barrier.
    4. Rightmost (last) match wins.
    """
    # Step 1: compound table
    for phrase, gtype in _COMPOUND_SORTED:
        pattern = r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])"
        if re.search(pattern, text_lower, re.IGNORECASE):
            return gtype

    # Step 2: collect all positions
    matches: list[tuple[int, str]] = []
    for compiled_re, gtype in _COMPILED_GARMENT_RULES:
        for m in compiled_re.finditer(text_lower):
            if gtype == "dress" and _ETHNIC_DRESS_RE.search(text_lower[: m.end()]):
                continue
            matches.append((m.start(), gtype))
    suit = suit_in_message(text_lower)
    if suit is not None:
        matches.append(suit[:2])

    if not matches:
        return None

    # Step 3: preposition barrier
    earliest_pos = min(pos for pos, _ in matches)
    barrier_match = _BARRIER_RE.search(text_lower, earliest_pos)
    if barrier_match:
        barrier_pos = barrier_match.start()
        matches = [(pos, gt) for pos, gt in matches if pos < barrier_pos]

    if not matches:
        return None

    # Step 4: rightmost match
    _, winning_gtype = max(matches, key=lambda t: t[0])
    return winning_gtype


# ---------------------------------------------------------------------------
# Multi-garment "X and Y" / "X & Y" split (2026-07-24)
#
# _extract_garment_type above is architecturally single-valued: it always
# returns AT MOST one garment_type no matter how many garment nouns the query
# names — a compound-table hit (step 1) returns immediately, and even the
# step-2 full scan only ever keeps the rightmost match. Live-proven bug:
# "sports bra and leggings" only ever surfaced sports bra items — "leggings"
# never had a chance to be searched at all, despite 76+ real catalogue rows.
#
# Fix shape mirrors slots.split_accessory_query_by_family /
# composer._find_best_candidate's per-family retrieval-then-merge pattern
# (commit 1717265, same "one combined query starves out one of the item
# types" failure mode) — but at the QUERY-PARSING layer instead of the
# retrieval layer: detect a genuine two-garment conjunction, extract each
# side independently, and let the caller (graph.py's search_node) issue two
# retrieval calls and merge the pools.
# ---------------------------------------------------------------------------

_CONJUNCTION_RE = re.compile(r"\s+(?:and|&)\s+", re.IGNORECASE)

# Garment-type pairs that are near-synonyms in this catalogue/vocabulary
# rather than two functionally distinct pieces a shopper wants BOTH of —
# "kurta and kurti" almost certainly means "kurta-or-kurti style", the same
# way a shopper browsing says "top or blouse", not "I want one of each to
# build one outfit" (contrast with "sports bra and leggings" or "kurta and
# palazzo", which name two complementary pieces of ONE outfit). Kept
# deliberately small and explicit rather than an automatic similarity
# heuristic — add pairs here only when a real query surfaces the same
# false-split problem.
_SYNONYM_FAMILY_PAIRS: frozenset[frozenset[str]] = frozenset({
    frozenset({"kurta", "kurti"}),
})


def _find_conjunction_split(text_lower: str) -> tuple[int, int] | None:
    """Return the (start, end) span of a genuine garment-conjoining "and"/"&"
    in text_lower, or None if no valid split point exists.

    Skips any "and"/"&" that falls INSIDE a matched _COMPOUND_TERMS phrase
    span — e.g. "kurta and pyjama" is itself a compound-table entry (a fixed
    ethnic-wear SET idiom, see _COMPOUND_TERMS), so the "and" there must not
    be treated as joining two independently-searchable garments. Only the
    FIRST valid conjunction outside any compound-phrase span is returned —
    queries naming more than two garments are out of scope for this fix.
    """
    compound_spans: list[tuple[int, int]] = []
    for phrase, _ in _COMPOUND_SORTED:
        pattern = r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])"
        for m in re.finditer(pattern, text_lower, re.IGNORECASE):
            compound_spans.append((m.start(), m.end()))

    for m in _CONJUNCTION_RE.finditer(text_lower):
        conj_start, conj_end = m.start(), m.end()
        if any(s <= conj_start and conj_end <= e for s, e in compound_spans):
            continue
        return conj_start, conj_end
    return None


def _extract_garment_types(text_lower: str) -> tuple[str | None, str | None]:
    """Extract (primary, secondary) garment types, splitting on a genuine
    "X and Y" / "X & Y" conjunction when one exists.

    Runs _extract_garment_type independently on the text before and after
    the conjunction (each side keeps whatever text it has — colour/occasion/
    budget/gender extraction is unaffected, they always run on the FULL raw
    query in parse_intent, only garment-type detection is split here).

    secondary is populated ONLY when:
      - a valid conjunction split point exists (see _find_conjunction_split),
      - BOTH sides independently resolve to a real, non-None garment_type,
      - the two resolved types are DISTINCT and not a known synonym pair
        (see _SYNONYM_FAMILY_PAIRS — "kurta and kurti" stays single-type).

    Falls back to the unsplit whole-query extraction (today's existing
    single-garment behaviour, byte-for-byte unchanged) in every other case,
    including when a split point exists but one/both sides don't resolve to
    a real garment noun at all (no garment_type rule matches that side's
    text).
    """
    split = _find_conjunction_split(text_lower)
    if split is None:
        return _extract_garment_type(text_lower), None

    conj_start, conj_end = split
    left_type = _extract_garment_type(text_lower[:conj_start])
    right_type = _extract_garment_type(text_lower[conj_end:])

    if left_type is None or right_type is None:
        return _extract_garment_type(text_lower), None

    if left_type == right_type:
        return left_type, None

    if frozenset({left_type, right_type}) in _SYNONYM_FAMILY_PAIRS:
        return left_type, None

    return left_type, right_type


# Worn by one gender only: filtering these to the other one because a relative is named finds nothing.
_ONE_GENDER: dict[str, str] = {
    "saree": "women", "lehenga": "women", "kurti": "women", "sherwani": "men", "bandhgala": "men",
}


def _extract_gender(text_lower: str, garment_type: str | None = None) -> str | None:
    """An explicit "for men"/"ladies", then a one-gender garment, then the person named, then the rest."""
    for compiled_re, gender in _STATED_GENDER:
        if compiled_re.search(text_lower):
            return gender
    if garment_type in _ONE_GENDER:
        return _ONE_GENDER[garment_type]
    wearer = wearer_gender(text_lower)
    if wearer is not None:
        return wearer
    suit = suit_in_message(text_lower)
    if suit is not None and suit[2] is not None:
        return suit[2]
    for compiled_re, gender in _COMPILED_GENDER:
        if compiled_re.search(text_lower):
            return gender
    return "women" if asks_for_ethnic_dress(text_lower) else None


def _extract_colour(text_lower: str) -> str | None:
    """Return canonical colour for longest matching phrase."""
    for phrase, canonical in _COLOUR_SORTED:
        pattern = r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])"
        if re.search(pattern, text_lower):
            return canonical
    return None


def _extract_occasion(text_lower: str) -> str | None:
    """Return canonical occasion slug for longest matching phrase."""
    for phrase, slug in _OCCASION_SORTED:
        pattern = r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])"
        if re.search(pattern, text_lower):
            return slug
    return None


def _extract_body_type(text_lower: str) -> tuple[str | None, list[str]]:
    """Return (base_type, modifiers) via longest-first, non-overlapping matching.

    Mirrors _extract_colour/_extract_occasion's longest-phrase-first algorithm,
    but allows MULTIPLE non-overlapping matches (a message can carry both a
    base shape and a modifier, e.g. "petite pear") rather than a single
    winner. A longer phrase's matched span is never re-claimed by a shorter
    phrase nested inside it (e.g. "curvy hips" wins over standalone "curvy").
    """
    consumed: list[tuple[int, int]] = []
    ordered: list[tuple[int, str]] = []

    for phrase, slug in _BODY_TYPE_SORTED:
        pattern = r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])"
        for m in re.finditer(pattern, text_lower):
            span = (m.start(), m.end())
            if any(not (span[1] <= c[0] or span[0] >= c[1]) for c in consumed):
                continue
            consumed.append(span)
            ordered.append((span[0], slug))

    ordered.sort(key=lambda t: t[0])
    slugs_in_order = [slug for _, slug in ordered]

    base = next((s for s in slugs_in_order if s in _BASE_SHAPE_SLUGS), None)
    modifiers: list[str] = []
    for s in slugs_in_order:
        if s in _MODIFIER_SLUGS and s not in modifiers:
            modifiers.append(s)
    return base, modifiers


def _extract_budget(raw_query: str) -> int | None:
    """Extract upper budget bound in INR.

    Exact phrases (under/below/less than/up to/max/within) → exact value.
    Approximate phrases (around/about/approximately) → value × 1.3 (30% buffer).
    """
    m = _BUDGET_EXACT_RE.search(raw_query)
    if m:
        return int(m.group(1).replace(",", ""))
    m = _BUDGET_APPROX_RE.search(raw_query)
    if m:
        base = int(m.group(1).replace(",", ""))
        return int(base * 1.3)
    return None


def _extract_price_qualifier(text_lower: str) -> str | None:
    """Return "cheap"/"expensive" for vague price adjectives, else None.

    Unlike _extract_budget, this carries no INR number — see IntentV1.
    price_qualifier docstring for why a fixed threshold is not invented here.
    """
    if _PRICE_QUALIFIER_CHEAP_RE.search(text_lower):
        return "cheap"
    if _PRICE_QUALIFIER_EXPENSIVE_RE.search(text_lower):
        return "expensive"
    return None


def _extract_formality_softener(text_lower: str) -> str | None:
    """Return "minimalist"/"comfortable"/"flashy" for embellishment-related
    phrases, else None. "not too X" negations are checked first so "not too
    flashy" resolves to "minimalist" rather than "flashy".
    """
    if _FORMALITY_MINIMALIST_RE.search(text_lower):
        return "minimalist"
    if _FORMALITY_COMFORTABLE_RE.search(text_lower):
        return "comfortable"
    if _FORMALITY_FLASHY_RE.search(text_lower):
        return "flashy"
    return None


def _extract_stores(text_lower: str) -> list[str]:
    """Return list of store names mentioned in the query (whole-word match)."""
    found: list[str] = []
    for store in sorted(_STORES):  # deterministic order
        pattern = r"\b" + re.escape(store) + r"\b"
        if re.search(pattern, text_lower):
            found.append(store)
    return found


def _is_product_query(
    text_lower: str,
    garment_type: str | None,
    occasion: str | None,
    store_filter: list[str],
) -> bool:
    """Determine whether the query belongs on the product search path."""
    if garment_type is not None:
        return True
    if occasion is not None:
        return True
    if store_filter:
        return True
    if _BUY_SIGNAL_RE.search(text_lower):
        return True
    if _REFINEMENT_RE.search(text_lower):
        return True
    if _MORE_RE.search(text_lower):
        return True
    return False


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def parse_intent(raw_query: str) -> IntentV1:
    """Parse a raw user query into a structured IntentV1.

    Deterministic, zero LLM, stdlib only.

    Parameters
    ----------
    raw_query:
        The original user message exactly as received.

    Returns
    -------
    IntentV1
        All extracted fields; unmatched fields are None / empty list / False.
        raw_query is always preserved verbatim.
    """
    text_lower = raw_query.lower()

    garment_type, garment_type_secondary = _extract_garment_types(text_lower)
    gender = _extract_gender(text_lower, garment_type)
    if garment_type == "western_suit" and gender == "women":
        garment_type = "suit"  # no store has a women's tailored suit; only those would be no result
    colour = _extract_colour(text_lower)
    occasion = _extract_occasion(text_lower)
    budget_max_inr = _extract_budget(raw_query)
    store_filter = _extract_stores(text_lower)
    is_product = _is_product_query(text_lower, garment_type, occasion, store_filter)
    body_type, body_modifiers = _extract_body_type(text_lower)
    wants_body_type_guidance = bool(_BODY_TYPE_QUESTION_RE.search(text_lower))
    price_qualifier = _extract_price_qualifier(text_lower)
    formality_softener = _extract_formality_softener(text_lower)

    return IntentV1(
        garment_type=garment_type,
        gender=gender,
        colour=colour,
        occasion=occasion,
        budget_max_inr=budget_max_inr,
        store_filter=store_filter,
        raw_query=raw_query,
        is_product_query=is_product,
        body_type=body_type,
        body_modifiers=body_modifiers,
        wants_body_type_guidance=wants_body_type_guidance,
        price_qualifier=price_qualifier,
        formality_softener=formality_softener,
        garment_type_secondary=garment_type_secondary,
        for_kids=for_kids_only(text_lower),
    )


def merge_with_context(intent: IntentV1, session_context: dict) -> IntentV1:
    """Merge a new turn's intent with accumulated session context.

    Fields carried forward from session_context when the new intent does not
    specify them: garment_type, gender, colour, occasion, budget_max_inr,
    price_qualifier, formality_softener.

    Never overwrites a field already populated by the new intent.
    Always preserves raw_query from the new intent.

    Parameters
    ----------
    intent:
        The IntentV1 produced by parse_intent() for the current turn.
    session_context:
        Dict with keys "garment_type", "gender", "colour", "occasion",
        "budget_max_inr" (all str | None, budget_max_inr is int | None),
        "body_type" (str | None), "body_modifiers" (list[str] | None),
        "price_qualifier" (str | None), "formality_softener" (str | None)
        from the prior resolved intent.

    Returns
    -------
    IntentV1
        A new IntentV1 with context-inherited fields filled in where the
        current turn left them None.
    """
    return IntentV1(
        garment_type=intent.garment_type
        if intent.garment_type is not None
        else session_context.get("garment_type"),
        gender=intent.gender
        if intent.gender is not None
        else session_context.get("gender"),
        colour=intent.colour
        if intent.colour is not None
        else session_context.get("colour"),
        occasion=intent.occasion
        if intent.occasion is not None
        else session_context.get("occasion"),
        budget_max_inr=intent.budget_max_inr
        if intent.budget_max_inr is not None
        else session_context.get("budget_max_inr"),
        store_filter=intent.store_filter,
        raw_query=intent.raw_query,
        is_product_query=intent.is_product_query,
        body_type=intent.body_type
        if intent.body_type is not None
        else session_context.get("body_type"),
        body_modifiers=intent.body_modifiers
        if intent.body_modifiers
        else (session_context.get("body_modifiers") or []),
        wants_body_type_guidance=intent.wants_body_type_guidance,
        price_qualifier=intent.price_qualifier
        if intent.price_qualifier is not None
        else session_context.get("price_qualifier"),
        formality_softener=intent.formality_softener
        if intent.formality_softener is not None
        else session_context.get("formality_softener"),
        # Not inherited from session_context — like store_filter/
        # is_product_query/wants_body_type_guidance above, this is a
        # property of THIS turn's raw query shape ("X and Y"), not something
        # that should silently resurrect on a later, unrelated turn.
        garment_type_secondary=intent.garment_type_secondary,
        for_kids=intent.for_kids,
    )
