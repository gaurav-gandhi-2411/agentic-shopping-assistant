# Bridal jewellery in the accessory slot (2026-12-17)

Measured with `scripts/bridal_jewellery_hit_rate.py` on the local unified index (public view,
no LLM, `ENCODER_BACKEND=torch`), commit 008e0b7 (code identical to the branch head). Raw rows:
`hit_rate.json`.

## Result (n = 30 looks, wedding_guest, public women's lehenga/saree/anarkali anchors, random_state=42)

| arm | accessory slot filled | real jewellery in the slot | distinct accessory items |
|---|---|---|---|
| before (`BRIDAL_JEWELLERY_BONUS = 0`) | 30/30 | 0/30 | 8 (dupattas 24, clutches 6) |
| after (`BRIDAL_JEWELLERY_BONUS = 0.2`) | 30/30 | 30/30 | 5 |

"Real jewellery" = a jewellery word in product type or title and not a non-garment ("Bangle Box").

## Root cause

The retrieval pool was not the problem (the 2026-07-19 per-family split already works). Over the 30
accessory calls the pooled candidates held 390 jewellery rows of 2,610, and 350 of those survived every
gate. The slot score is `(0.5*rrf + 0.3*colour + 0.2) * ...` with rrf of 0.01 to 0.03, so it is decided by
`colour_score`; a colour-matched dupatta or clutch beat the best jewellery piece (margin 0.003 to 0.04 in the first 6 looks, inspected
by hand; the remaining 24 were not inspected, but jewellery won none of the 30; jewellery often has no colour or a mismatched one). `src/agents/outfit/composer.py`
`_score_candidates` has the formula; the fix adds `BRIDAL_JEWELLERY_BONUS` there.

## Known limit

Only 5 distinct pieces win across the 30 looks (voylla 22, daivik 6, ishhaara 1, southtemplejewellery 1;
the pool is dominated by a few voylla/daivik pieces and jewellery rows carry no colour to differentiate on).
Public stores with large women's jewellery inventory (theamethyststore, mortantra, sukkhi) do not win this
slot. A diversity or colour-from-title step is a follow-up, not part of this PR.

## Scope of the bonus

Applies to jewellery in the accessory slot of an `ethnic_one_piece` anchor for any occasion in
`_FORMAL_ETHNIC_OCCASIONS` (sangeet, haldi, mehendi, wedding_guest, reception, engagement, ...), not only
wedding_guest. The measurement covers wedding_guest only.
