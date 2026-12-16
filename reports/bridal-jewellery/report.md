# Bridal jewellery in the accessory slot (2026-12-17, revised after verifier review)

Measured with `scripts/bridal_jewellery_hit_rate.py` on the local unified index (public view, no LLM,
`ENCODER_BACKEND=torch`), on the working tree on top of dc94410 (code in the follow-up commit). Raw rows: `hit_rate.json`.

"Bridal jewellery" is the composer's own narrow definition, `composer.bridal_jewellery_family`:
necklace / choker / haar / necklace set, earrings / jhumka / chandbali, maang tikka / matha patti / passa,
bangles / kada / chooda, nath / nose ring. Hair ornaments (jada, billa, hair accessory), belts, brooches,
cufflinks, key rings, anklets, and hamper / gift / kit / box / organiser listings never count and never get
the bonus. (The first draft counted a broad family and 6/30 picks were a "Jada Billa / Hair Accessory".)

## Result: n = 30 looks per occasion (same 30 public women's lehenga/saree/anarkali anchors, random_state=42)

| occasion | arm | slot filled | bridal jewellery | families | distinct pieces | top store |
|---|---|---|---|---|---|---|
| wedding_guest | before (bonus 0) | 30/30 | 0/30 | none | 8 | tjori 24/30 |
| wedding_guest | after (bonus 0.2) | 30/30 | 30/30 | necklace 29, earrings 1 | 4 | voylla 28/30 |
| sangeet | before | 30/30 | 0/30 | none | 8 | tjori 24/30 |
| sangeet | after | 30/30 | 30/30 | necklace 29, earrings 1 | 3 | voylla 28/30 |
| reception | before | 30/30 | 0/30 | none | 1 | voylla 30/30 |
| reception | after | 30/30 | 30/30 | necklace 30 | 1 | voylla 30/30 |

## Root cause

The retrieval pool was not the problem (the 2026-07-19 per-family split already works). Over the 30
wedding_guest accessory calls the pooled candidates held 390 jewellery rows of 2,610 (broad word match,
first draft), and 350 of those survived every gate. The slot score is `(0.5*rrf + 0.3*colour + 0.2) * ...`
with rrf of 0.01 to 0.03, so it is decided by `colour_score`; a colour-matched dupatta or clutch won all 30
looks (margin 0.003 to 0.04 in the first 6, inspected by hand; the other 24 not inspected). The fix is
`BRIDAL_JEWELLERY_BONUS` in `composer._score_candidates`.

## Known limit (recorded follow-up, not fixed here)

Variety is poor: 4, 3 and 1 distinct pieces across 30 looks, and voylla takes 28/30, 28/30 and 30/30. Large
public jewellery stores (theamethyststore, mortantra, sukkhi) do not win this slot. The pool is dominated by a
few voylla pieces and jewellery rows carry no colour to differentiate on. The bonus makes the slot jewellery
but not varied. On reception the pre-fix slot was also a single voylla item (non-jewellery) in 30/30 looks.

## Scope of the bonus

Women's looks only (`gender == "women"`), `ethnic_one_piece` anchors, occasions in `_FORMAL_ETHNIC_OCCASIONS`;
never for men's items or kids' items. Measured here: wedding_guest, sangeet, reception.
