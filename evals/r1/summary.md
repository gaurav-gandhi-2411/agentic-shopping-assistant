# R1 v2 realistic shopper set (judge-consensus rebuild)

All local (Ollama, 127.0.0.1), $0, no network beyond localhost. Inputs read from r1/ (read-only); everything written to r1v2/.

## 1. The recorded miss (r1, before this rebuild)

r1/summary.md reported, on HEURISTIC tags, women 35.1% / men 46.0% / kids+mixed 18.8% among gender-specified (target 45/40/15) and marked it within a self-invented +/-10 pp tolerance; that was wrong (women -9.9 pp). The heuristic tagger agreed with the generator's own gender label on only 194/300 (e.g. 'girl' mapped to kids). Re-measured with the 3-judge consensus used here, the ORIGINAL 300 look like:

- original 300, judge consensus gender counts {'unspecified': 71, 'women': 114, 'men': 86, 'kids': 16, 'mixed': 9, 'no_consensus': 4}: women 50.7%, men 38.2%, kids+mixed 11.1% of 225 specified; validity {'valid_in_scope': 297, 'valid_oos': 3}; hinglish {'True': 106, 'False': 194}; has_budget {'True': 166, 'False': 134}

## 2. What was done

1. Top-up 2 (seed 44, women-targeted): same two generators, same system prompt, same options (temperature 0.9, num_predict 2000, qwen via JSON-schema format + think:false), batch 10, plus a WOMEN override mirroring the men override of r1/topup.py (verbatim in gen2.py / gen_config.json). Calls: 28 successful of 29 records (1 failed records: the first qwen3 call failed 3 times with HTTP 500 'CUDA error: shared object initialization failed' while the host's virtual memory was nearly exhausted by other processes; the job was stopped by PID and restarted, all failed calls were redone, nothing else changed). 280 raw candidates (140 per generator = 14 calls per generator: single_function 2, multi_function 2, region_community 2, budget 2, body_fit 1, colour_theme 1, family_role 2, guest_type 2; the ~240 target was rounded up to whole calls and body_fit/colour_theme got one call because of batch granularity). Calls log: gen_calls_topup2.jsonl.
2. Dedupe (exact on normalised text, then bge-m3 cosine >= 0.90 against the whole existing pool of 822 and within the new rows): exact dropped 2, semantic dropped 24 vs existing pool + 4 within the new rows; 250 new candidates kept; combined pool 1072. Log: dedupe_log_topup2.jsonl. new per stratum {'body_fit': 19, 'budget': 34, 'colour_theme': 18, 'family_role': 38, 'guest_type': 33, 'multi_function': 34, 'region_community': 38, 'single_function': 36}, per generator {'llama3.1:8b': 129, 'qwen3:30b-a3b': 121}.
3. Validity screen: blind 3-judge screen of 700 queries = the original 300 + all 250 new top-up-2 survivors + a seed-42 random reserve of 150 of the 522 remaining old-pool candidates (reduced scope: the first plan screened all 1072, but at 2-3 s/query/judge on the shared GPU that was ~4+ h, and the unscreened 372 old-pool leftovers are never eligible; llama3.1:8b had already judged 531 of the first 550 before the scope change, those verdicts are kept; screen_input700.jsonl) with qwen2.5:14b, gemma2:9b, llama3.1:8b (sequential, one model loaded at a time), temperature 0, seed 42, JSON-schema structured output. Prompt in judge_prompt.txt (sha256 b1c3808390480c002c10d9431232da59ffd3b537df893a608bb8ee3aa86ed719), unchanged after the first call. Judge call failures: {'qwen2.5:14b': 0, 'gemma2:9b': 0, 'llama3.1:8b': 0}. Consensus = 2 of 3 agree, else `no_consensus`.
4. Re-sample (seed 42) from the screened pool starting from the original 300 (stability): 0 consensus-incoherent items replaced (same stratum, seed-42 order) and 11 gender-quota swaps (out = over-represented gender group in seed-42 order, in = same stratum, under-represented group, seed-42 order). Swap loop stopped at women 45 +/- 1 pp, men 40 +/- 1.5 pp, kids+mixed 15 +/- 1.5 pp (tighter than the registered tolerance, so the verdict has margin). 289 of the 300 are original, 11 are new. 1 final items come from the top-up-2 pool.
5. Split: 120 dev / 180 held-out, see section 6.

## 3. Acceptance (measure of record = judge consensus)

| quota | measured | registered | verdict |
|---|---|---|---|
| women share of gender-specified | 45.8% (n=103/225) | 45% +/- 2 pp (43.0-47.0) | PASS |
| men share | 39.6% (n=89/225) | 40% +/- 3 pp (37.0-43.0) | PASS |
| kids+mixed share | 14.7% (n=33/225) | 15% +/- 3 pp (12.0-18.0) | PASS |
| 8 strata exactly on target | single_function=45/45, multi_function=40/40, region_community=40/40, budget=40/40, body_fit=30/30, colour_theme=30/30, family_role=35/35, guest_type=40/40 | exact | PASS |
| Hinglish (consensus) | 103/300 = 34.3% | >= 30% | PASS |
| explicit budget (consensus has_budget) | 163/300 = 54.3% | >= 25% | PASS |
| consensus-incoherent items in final 300 | 0 | 0 | PASS |

**Overall: ALL PASS**

## 4. Counts

### stratum x generator (final 300)

| stratum | target | final | llama3.1:8b | qwen3:30b-a3b |
|---|---|---|---|---|
| single_function | 45 | 45 | 22 | 23 |
| multi_function | 40 | 40 | 20 | 20 |
| region_community | 40 | 40 | 20 | 20 |
| budget | 40 | 40 | 20 | 20 |
| body_fit | 30 | 30 | 16 | 14 |
| colour_theme | 30 | 30 | 15 | 15 |
| family_role | 35 | 35 | 17 | 18 |
| guest_type | 40 | 40 | 20 | 20 |

### Gender (final 300; counts over all 300)

| label source | women | men | kids | mixed | unspecified | women/men/kids+mixed among specified |
|---|---|---|---|---|---|---|
| consensus | 103 | 89 | 20 | 13 | 71 | 45.8 / 39.6 / 14.7 (n=225) |
| heuristic | 66 | 96 | 24 | 18 | 96 | 32.4 / 47.1 / 20.6 (n=204) |
| generator | 116 | 120 | 24 | 18 | 22 | 41.7 / 43.2 / 15.1 (n=278) |

consensus gender `no_consensus` count: 4

### Hinglish / budget (final 300)

- Hinglish: consensus 103 (34.3%), heuristic 120 (40.0%), generator label 130 (43.3%)
- Explicit budget: consensus 163 (54.3%), heuristic 155 (51.7%), generator label 169 (56.3%)

### Validity (final 300, consensus): {'valid_in_scope': 296, 'valid_oos': 4}
### Validity (whole screened pool 700, consensus): {'valid_in_scope': 693, 'valid_oos': 7}
### Judge class vs intended stratum (final 300): consensus class equals intended stratum for 101/300 (33.7%); no_consensus 7

| intended stratum | single_function | multi_function | region_community | budget | body_fit | colour_theme | family_role | guest_type | no_consensus |
|---|---|---|---|---|---|---|---|---|---|
| single_function | 39 | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0 |
| multi_function | 25 | 12 | 0 | 3 | 0 | 0 | 0 | 0 | 0 |
| region_community | 24 | 0 | 13 | 2 | 0 | 0 | 0 | 0 | 1 |
| budget | 29 | 0 | 0 | 11 | 0 | 0 | 0 | 0 | 0 |
| body_fit | 15 | 1 | 0 | 0 | 11 | 1 | 0 | 0 | 2 |
| colour_theme | 19 | 0 | 0 | 2 | 0 | 7 | 0 | 0 | 2 |
| family_role | 28 | 0 | 0 | 3 | 0 | 0 | 2 | 0 | 2 |
| guest_type | 31 | 0 | 0 | 3 | 0 | 0 | 0 | 6 | 0 |

### Judge agreement (whole screened pool, 700 queries)

| field | n | agree qwen2.5:14b|gemma2:9b | agree qwen2.5:14b|llama3.1:8b | agree gemma2:9b|llama3.1:8b | all 3 agree | Fleiss kappa | no_consensus |
|---|---|---|---|---|---|---|---|
| validity | 700 | 98.7% | 98.1% | 98.6% | 97.7% | 0.2966 | 0 |
| class | 700 | 74.4% | 61.6% | 71.1% | 55.4% | 0.3308 | 26 |
| gender | 700 | 87.9% | 88.0% | 87.6% | 82.1% | 0.7974 | 6 |
| has_budget | 700 | 99.6% | 99.4% | 99.6% | 99.3% | 0.9904 | 0 |
| budget_inr | 700 | 99.7% | 99.6% | 99.9% | 99.6% | 0.9962 | 1 |
| hinglish | 700 | 83.7% | 91.6% | 85.9% | 80.6% | 0.6757 | 0 |

Same table restricted to the original 300 is in judge_stats.json (agreement_original_300).

## 5. Replacements and swaps

### Replacements of consensus-incoherent items (0)

| slot | out | in | stratum | out query | in query |
|---|---|---|---|---|---|

### Gender-quota swaps (11)

| slot | out | in | stratum | out (consensus gender) | in (consensus gender) | reason |
|---|---|---|---|---|---|---|
| r1-041 | c0034 | c0589 | single_function | kya aapke paas wedding mehedi ke liye set hai? (women) | party ke liye kuch cute aur stylish clothes de, kuch bachchon ke liye bhi (mixed) | gender quota: women over-represented, km under-represented |
| r1-266 | c0722 | c0274 | guest_type | sangeet ke liye main kya pehnau, mujhe kuch funky chahiye (women) | as a kid attending an Indian wedding, what should I wear to the cocktail party (kids) | gender quota: women over-represented, km under-represented |
| r1-270 | c0233 | w0257 | family_role | haldi function ka dress, something comfortable, ₹8,000 budget (women) | flower girl dress 1000 (kids) | gender quota: women over-represented, km under-represented |
| r1-027 | c0460 | c0164 | body_fit | petite girl looking for a sangeet dress under 3k (women) | hai need mehendi designs for kids (kids) | gender quota: women over-represented, km under-represented |
| r1-220 | c0170 | c0174 | body_fit | need lehenga for engagement, slim fit, under 2k (women) | diwali party dress for kids, bright colors, something easy to move around in (kids) | gender quota: women over-represented, km under-represented |
| r1-021 | c0587 | c0298 | single_function | reception ke liye kuch designer salwar kameez de, budget ₹8,000 (women) | haldi outfit men (men) | gender quota: women over-represented, men under-represented |
| r1-165 | c0047 | c0060 | multi_function | cocktail wear for me, something elegant (women) | need outfits for sangeet, wedding and reception for 2 people, budget 15k (mixed) | gender quota: women over-represented, km under-represented |
| r1-023 | c0687 | c0698 | colour_theme | haldi mehendi function ke liye, ladies ke liye, budget ₹8,000 (women) | need a light yellow kurta for groom, mehendi me dikhne hoga (men) | gender quota: women over-represented, men under-represented |
| r1-073 | c0354 | c0357 | multi_function | need outfits for mehendi, sangeet, wedding, reception. my budget is 8k for all. something not too heavy for summer (women) | my cousin's wedding is in a few weeks. need outfits for mehendi, sangeet, wedding, reception for 2 people. can you help? budget 10k total (mixed) | gender quota: women over-represented, km under-represented |
| r1-228 | c0302 | c0759 | single_function | mehendi ke liye kuch achi dress chahiye, budget 2k max (women) | sangeet ke liye sherwani, budget Rs 5000, need it by next month, something modern but still traditional (men) | gender quota: women over-represented, men under-represented |
| r1-167 | c0603 | c0066 | multi_function | sangeet ke liye kuch pehle wala outfit chahiye, something classic (women) | i need outfits for my family for haldi, sangeet and wedding (mixed) | gender quota: women over-represented, km under-represented |

## 6. Split (120 dev / 180 held-out)

seed 42; stratified split; cell = stratum x consensus gender group (women/men/kids+mixed/unspecified-or-no_consensus) x consensus Hinglish; per-stratum dev total fixed at 40% of the stratum target; within a stratum dev slots allocated to cells by largest remainder of 0.4*cell size (ties broken by seeded rng, capped at cell size); members of each cell drawn by random.Random(42) shuffle over cand_id-sorted cell lists, cells processed in sorted order.

id scheme: ids r1-001..r1-300: a retained original query keeps its original r1 id; a replacement/swapped-in query takes the id of the slot it replaced (see replacements_log.jsonl, swaps_log.jsonl).

| stratum | gender group | language | total | dev | held-out |
|---|---|---|---|---|---|
| body_fit | kids+mixed | english | 3 | 1 | 2 |
| body_fit | men | english | 6 | 2 | 4 |
| body_fit | men | hinglish | 2 | 1 | 1 |
| body_fit | unspecified/no_consensus | english | 5 | 2 | 3 |
| body_fit | unspecified/no_consensus | hinglish | 1 | 0 | 1 |
| body_fit | women | english | 9 | 4 | 5 |
| body_fit | women | hinglish | 4 | 2 | 2 |
| budget | kids+mixed | english | 2 | 1 | 1 |
| budget | kids+mixed | hinglish | 1 | 0 | 1 |
| budget | men | english | 9 | 4 | 5 |
| budget | men | hinglish | 3 | 1 | 2 |
| budget | unspecified/no_consensus | english | 7 | 3 | 4 |
| budget | unspecified/no_consensus | hinglish | 3 | 1 | 2 |
| budget | women | english | 9 | 4 | 5 |
| budget | women | hinglish | 6 | 2 | 4 |
| colour_theme | kids+mixed | hinglish | 1 | 0 | 1 |
| colour_theme | men | english | 7 | 3 | 4 |
| colour_theme | men | hinglish | 2 | 1 | 1 |
| colour_theme | unspecified/no_consensus | english | 4 | 2 | 2 |
| colour_theme | unspecified/no_consensus | hinglish | 1 | 0 | 1 |
| colour_theme | women | english | 5 | 2 | 3 |
| colour_theme | women | hinglish | 10 | 4 | 6 |
| family_role | kids+mixed | english | 5 | 2 | 3 |
| family_role | men | english | 9 | 4 | 5 |
| family_role | men | hinglish | 6 | 2 | 4 |
| family_role | unspecified/no_consensus | hinglish | 3 | 1 | 2 |
| family_role | women | english | 4 | 2 | 2 |
| family_role | women | hinglish | 8 | 3 | 5 |
| guest_type | kids+mixed | english | 3 | 1 | 2 |
| guest_type | kids+mixed | hinglish | 1 | 0 | 1 |
| guest_type | men | english | 10 | 4 | 6 |
| guest_type | unspecified/no_consensus | english | 12 | 5 | 7 |
| guest_type | unspecified/no_consensus | hinglish | 4 | 2 | 2 |
| guest_type | women | english | 5 | 2 | 3 |
| guest_type | women | hinglish | 5 | 2 | 3 |
| multi_function | kids+mixed | english | 7 | 3 | 4 |
| multi_function | kids+mixed | hinglish | 2 | 1 | 1 |
| multi_function | men | english | 6 | 2 | 4 |
| multi_function | men | hinglish | 5 | 2 | 3 |
| multi_function | unspecified/no_consensus | english | 6 | 2 | 4 |
| multi_function | unspecified/no_consensus | hinglish | 5 | 2 | 3 |
| multi_function | women | english | 4 | 2 | 2 |
| multi_function | women | hinglish | 5 | 2 | 3 |
| region_community | kids+mixed | english | 3 | 1 | 2 |
| region_community | kids+mixed | hinglish | 1 | 0 | 1 |
| region_community | men | english | 10 | 4 | 6 |
| region_community | men | hinglish | 2 | 1 | 1 |
| region_community | unspecified/no_consensus | english | 8 | 3 | 5 |
| region_community | unspecified/no_consensus | hinglish | 2 | 1 | 1 |
| region_community | women | english | 8 | 3 | 5 |
| region_community | women | hinglish | 6 | 3 | 3 |
| single_function | kids+mixed | english | 3 | 1 | 2 |
| single_function | kids+mixed | hinglish | 1 | 0 | 1 |
| single_function | men | english | 9 | 4 | 5 |
| single_function | men | hinglish | 3 | 1 | 2 |
| single_function | unspecified/no_consensus | english | 7 | 3 | 4 |
| single_function | unspecified/no_consensus | hinglish | 7 | 3 | 4 |
| single_function | women | english | 12 | 5 | 7 |
| single_function | women | hinglish | 3 | 1 | 2 |

| stratum | dev | held-out |
|---|---|---|
| single_function | 18 | 27 |
| multi_function | 16 | 24 |
| region_community | 16 | 24 |
| budget | 16 | 24 |
| body_fit | 12 | 18 |
| colour_theme | 12 | 18 |
| family_role | 14 | 21 |
| guest_type | 16 | 24 |
| total | 120 | 180 |

Files (sha256):

- `dev_120.jsonl` `0c26586695a554c7c186bce0ac6391aae9a8352b41597846223e03b6660c723b`
- `heldout_180.jsonl` `0ff5942d724020d21242f5f66a4437b1b375a1ece9bb7f6efc701e3ccf15d716`
- `final_300.jsonl` `81bfe57fb4c537c139e4708bd01a5837ea26b97da1dd772beeea638ccee9c1ad`
- `split_manifest.json` `66071d3405d3223fb0a3741521dc4f27497b969568e5a34304ca6ef8c78442c3`
- `judge_prompt.txt` `b1c3808390480c002c10d9431232da59ffd3b537df893a608bb8ee3aa86ed719`

## 7. 5 random examples per stratum: dev

### single_function
- `r1-183` (qwen3; men; english) cocktail night outfit, men looking for something cool
- `r1-081` (llama3.1; unspecified; english) diwali party ka dress
- `r1-205` (qwen3; women; english) looking for a light saree for mehendi, something not too heavy but still elegant under 3k
- `r1-299` (qwen3; kids; english) diwali party outfit for kids, bright colors, not too expensive, under 1500
- `r1-052` (llama3.1; unspecified; hinglish) sangeet function ke liye kuch light aur comfortable kapde de

### multi_function
- `r1-066` (llama3.1; kids; english) kids mehendi outfit ideas, something cute and traditional
- `r1-240` (qwen3; men; english) sangeet party wear for men
- `r1-152` (llama3.1; unspecified; english) need outfit for wedding, sangeet and cocktail, budget ₹8,000
- `r1-059` (llama3.1; unspecified; hinglish) engagement function ke liye kuch romantic kapde chahiye
- `r1-126` (llama3.1; women; english) mehendi dress for bride, ₹8,000

### region_community
- `r1-015` (llama3.1; unspecified; hinglish) sangeet ke liye kya pehra chun sakte hain? under 2k
- `r1-222` (llama3.1; women; hinglish) mehendi ke liye kuch traditional punjabi dress idia
- `r1-149` (llama3.1; men; english) groom needs a nice outfit for tamil brahmin wedding, mens kurtas & pyjamas, budget 3k
- `r1-032` (qwen3; men; english) sindhi wedding outfit, light weight, budget 4k, men
- `r1-014` (llama3.1; women; english) need cocktail dress for marathi engagement, kuch designer kuch not, budget ₹10,000

### budget
- `r1-050` (qwen3; unspecified; english) reception suit 8k
- `r1-138` (qwen3; unspecified; english) puja ka suit 3000 total, cotton fabric good
- `r1-279` (qwen3; men; english) haldi party outfit for my brother, budget 4000, need something cool for summer
- `r1-033` (qwen3; men; english) sangeet outfit for him budget 7k
- `r1-057` (qwen3; women; english) sangeet outfit under 5k, comfortable hai lekin style ka

### body_fit
- `r1-042` (qwen3; women; english) apple shape dress
- `r1-154` (qwen3; men; english) my brother is tall and thin (6'2") and needs a sherwani for sangeet, what sizes do you have? budget under 5k
- `r1-124` (llama3.1; women; hinglish) mehendi ke liye kuch light pink shade ki lehenga chahiye, budget 3k
- `r1-027` (llama3.1; kids; english) hai need mehendi designs for kids
- `r1-259` (llama3.1; women; english) mehendi outfit petite girl rs 3000

### colour_theme
- `r1-080` (llama3.1; unspecified; english) sangeet party me kya pehna jaata hai, something modern
- `r1-212` (qwen3; women; hinglish) wedding guest ke liye white dress, 1500 rs
- `r1-206` (llama3.1; men; hinglish) traditional wedding function ke liye, men ke liye, white kurti
- `r1-002` (llama3.1; women; hinglish) sangeet ke liye kuch indo-western dress pehle bata dena, budget ₹8,000
- `r1-148` (llama3.1; men; english) all white outfit for groom, looking for something elegant

### family_role
- `r1-055` (qwen3; men; english) for my cousin brother's wedding, looking for a formal kurta with jacket, budget under 2k
- `r1-088` (qwen3; men; hinglish) reception ke liye grooms best friend ka suit, 8k max
- `r1-296` (qwen3; men; hinglish) dulha ke liye sherwani for wedding, 10k max
- `r1-173` (llama3.1; mixed; english) costume for sangeet night men and women
- `r1-076` (llama3.1; women; english) puja function ka dress, simple but elegant

### guest_type
- `r1-234` (llama3.1; women; english) need suggestions for sangeet function for a girl's party
- `r1-102` (qwen3; men; english) for my son's wedding, what should i wear as the father? looking for something traditional but not too formal, budget under 2k for men's outfit.
- `r1-030` (qwen3; men; english) i'm a foreigner attending my first indian wedding, what should i wear as a groom's brother? i'm not sure about the etiquette.
- `r1-170` (llama3.1; mixed; english) what to wear for haldi ceremony, me and my husband are attending
- `r1-024` (qwen3; unspecified; english) haldi ka outfit budget 3k


## 7. 5 random examples per stratum: held-out

### single_function
- `r1-214` (llama3.1; unspecified; english) rs 5000 budget for cocktail night
- `r1-140` (llama3.1; men; english) need an outfit for a mens cocktail night, something that makes a statement
- `r1-213` (qwen3; unspecified; hinglish) haldi function ke liye kuch comfortable but stylish
- `r1-298` (qwen3; men; english) wedding reception for groom's side, looking for a formal suit but not too dressy, maybe a light color
- `r1-254` (qwen3; kids; english) diwali party outfit for kids, matching with mom, budget 1500

### multi_function
- `r1-078` (llama3.1; men; hinglish) for sangeet function, husband ko kuch funky looking jacket chahiye, can u help
- `r1-056` (llama3.1; men; english) looking for a nice pair of formal shoes for my husband, to go with his wedding sherwani, please help
- `r1-210` (qwen3; unspecified; english) need whole wedding wardrobe for mehendi, sangeet, wedding, reception all in one go under 3k plz
- `r1-249` (qwen3; women; english) wedding and reception outfit for me, budget 6k
- `r1-094` (qwen3; women; english) sangeet outfit for me and my sister, budget 3000

### region_community
- `r1-116` (qwen3; unspecified; english) marwari sangeet outfit
- `r1-019` (llama3.1; women; hinglish) ₹8,000 ka cocktail dress kya hai?
- `r1-200` (qwen3; women; english) bengali reception outfit for a woman, elegant but simple, budget 5k. looking for a saree that drapes well and isn't too loud. help!
- `r1-287` (qwen3; women; english) telugu engagement saree
- `r1-011` (qwen3; men; english) for my husband's tamil brahmin wedding sangeet, looking for a kurta pyjama set that's comfortable for dancing, budget 5k max

### budget
- `r1-219` (qwen3; men; english) for my friend's wedding, need a dhoti kurta set under 5k, can't spend more
- `r1-007` (llama3.1; women; english) puja ceremony clothes, something simple, Rs 8,000
- `r1-225` (qwen3; unspecified; hinglish) diwali party ke liye dress under 4k, bright colors
- `r1-075` (llama3.1; women; hinglish) kitchen se nikalne ke liye haldi ceremony ke liye dress chahiye, under 2 lakh budget
- `r1-169` (qwen3; men; english) haldi suit for men under 3k

### body_fit
- `r1-250` (qwen3; no_consensus; english) broad shoulders, need a kurta that doesn't add bulk, budget 3k
- `r1-223` (qwen3; men; english) my husband needs a wedding suit, tall guy 6'1 but thin, wants something with good drape so it doesn't look baggy. budget 10k?
- `r1-179` (qwen3; unspecified; english) tall and thin fit
- `r1-103` (qwen3; men; english) my husband's got a big chest and narrow waist, looking for a sherwani that fits well without being tight, any options?
- `r1-176` (llama3.1; women; english) need a comfortable outfit for my plus size friend, any recommendations for a sangeet look

### colour_theme
- `r1-242` (llama3.1; women; hinglish) pastel colors ka lehangaa mehendi ke liye, ladies ke liye
- `r1-177` (qwen3; men; english) engagement ceremony outfit for brother-in-law, traditional but modern, maybe a light grey sherwani with gold thread
- `r1-160` (llama3.1; women; english) mehendi designs for kudiyaan, light and easy, budget 2k
- `r1-045` (qwen3; women; english) pastel theme mehendi outfit
- `r1-203` (qwen3; women; hinglish) mehendi ke liye light kameez

### family_role
- `r1-120` (qwen3; men; hinglish) sangeet ke liye sherwani chahiye, under 5k
- `r1-127` (llama3.1; men; english) for groom's uncle, something simple for Diwali, under 2k
- `r1-062` (qwen3; men; english) groom's brother needs a traditional outfit for haldi, something light and not too bright
- `r1-161` (qwen3; women; english) bhabhi ka outfit for sangeet party, maybe a lehenga or saree? need it to be affordable
- `r1-232` (llama3.1; unspecified; hinglish) mehendi design ideas mehendi ke liye kuch naya

### guest_type
- `r1-235` (qwen3; unspecified; english) i'm a first-time attendee from the usa, what should i wear to an indian wedding? like, are saris okay or should i go for something else?
- `r1-153` (qwen3; men; english) i'm a guy from canada, attending my sister-in-law's wedding, what should i wear as the brother-in-law? do i need a sherwani?
- `r1-295` (llama3.1; men; english) haldi ceremony dress for husband
- `r1-233` (qwen3; women; hinglish) sangeet ke liye saree kya karein? 5000 rupay mein
- `r1-151` (llama3.1; unspecified; english) what to wear to a sangeet as a foreigner

## 8. Notes, deviations and caveats

- Cause of the recorded miss: the HEURISTIC tagger, not the sample. Under judge consensus the ORIGINAL 300 were already women 50.7% / men 38.2% / kids+mixed 11.1% (women +5.7 pp over, kids+mixed 3.9 pp under). The women-targeted top-up was therefore mostly not needed for the gender quota: only 1 top-up-2 item entered the final 300; the 11 swaps mostly moved women -> kids+mixed/men, drawing on the existing pool.
- Validity: 7/700 valid_oos and 0 incoherent by consensus, so the incoherent-replacement rule never fired. Fleiss kappa for validity (0.30) is low only because of class imbalance (kappa paradox; raw pairwise agreement 98-99%); do not read it as unreliable judging.
- Judge `class` is weak: all three judges over-assign single_function; consensus class equals the intended stratum for only 33.7% of the final 300 and Fleiss kappa is 0.33. Per the plan the intended (generation) stratum is the stratum of record and class is reported alongside; it must not be used to re-stratify.
- Gender (kappa 0.80), hinglish (0.68), has_budget (0.99), budget_inr (1.00) judge agreement is acceptable-to-high; hinglish is the noisiest quota field (consensus 34.3% vs generator label 43.3% vs heuristic 40.0%) - the >=30% quota passes by 4.3 pp on the stricter measure.
- Screen scope reduced from 1072 to 700 (see section 2 item 3); the 372 unscreened old-pool candidates were never eligible. Note the registered rule 'keep as many of the original 300 as possible' held: 289/300 retained.
- Infrastructure incidents (no effect on results): (a) first qwen3:30b-a3b calls of top-up 2 failed with HTTP 500 CUDA 'shared object initialization failed' while host virtual memory was exhausted; restarted, resumed, redone; (b) `localhost` resolved IPv6-first and added ~1.7 s per call; client switched to 127.0.0.1 mid-screen (same server, same requests otherwise; the judge prompt/options were unchanged, sha256 above); (c) llama3.1:8b judge job was stopped and resumed three times by PID (resumable, results appended per query).
- Judge verdicts are deterministic per (model, prompt, query) at temperature 0 / seed 42, but GPU kernels are not guaranteed bit-identical across runs; re-running may flip a handful of borderline items. The committed judge_*.jsonl files are the record.