# Agentic Shopping Assistant

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

> **Product:** [StyleMaitri](https://stylemaitri.vercel.app) — this repo predates the product rebrand. The deployed frontend (`stylemaitri` Vercel project) and Cloud Run backend (`asa-stylist-api`, project `stylemaitri-prod-260813`) are both built from this repo's `frontend/` and API code respectively.

White-label conversational shopping assistant for Indian D2C fashion brands. Point `BRAND=snitch`
at a catalogue, deploy one Docker container to Cloud Run, and shoppers get a natural-language
assistant that retrieves real products, quotes real INR prices, and links directly to the brand's
own product pages.

---

## What it does

Hybrid retrieval (FAISS dense + BM25 sparse, fused via Reciprocal Rank Fusion) backs a LangGraph
agent loop with six tools: **search**, **compare**, **filter**, **outfit-bundle**, **clarify**, and
**respond**. Responses are checked against the retrieved item data — a validator strips sentences
that reference a price, size, or fabric not present in it (a guard, not a guarantee). Each product card carries a **Buy** CTA that opens the
real PDP on the brand's own site.

- **INR pricing** — all prices in ₹; `price_min` / `price_max` filtering supported
- **Indian sizing** — `sizing_system: IN` in the brand config shows Indian size labels
- **Brand-isolated** — one `BRAND=` env var selects the config; all brands share a single Docker
  image and each gets its own Cloud Run service
- **Streaming** — FastAPI WebSocket backend streams tokens to a Next.js 15 frontend
- **Grounding guard** — `validate_response()` strips any sentence that references a price, size, or
  material not present in the retrieved items

---

## Demoable brands

| Brand | `BRAND=` | Source | Items | Price range | Demo query |
|---|---|---|---|---|---|
| **H&M** | `hm` | Kaggle dataset | local development only (not in the live product) | SEK | `Black slim fit jeans` |
| **Sample IN** | `sample_in` | Bundled sample | 200 | ₹299–₹4,999 | `Casual kurtas for office` |
| **Myntra** | `myntra` | Kaggle dataset | local development only (not in the live product) | n/a | `Black kurtas under ₹1500` |
| **Flipkart** | `flipkart` | Kaggle dataset | local development only (not in the live product) | n/a | `Winter jackets for men` |
| **Snitch** | `snitch` | Live Shopify | 7,040 | ₹279–₹5,699 | `Oversized streetwear shirts` |
| **Powerlook** | `powerlook` | Live Shopify | 963 | ₹399–₹2,499 | `Formal shirts for office` |
| **Fashor** | `fashor` | Live Shopify | 2,343 | ₹499–₹7,399 | `Ethnic kurta sets for wedding` |
| **Virgio** | `virgio` | Live Shopify | 1,615 | ₹359–₹4,999 | `Sustainable linen dresses` |

The live product searches 88,947 items from 38 indexed stores (89,407 indexed, 460 excluded as
non-fashion; as of 2026-12-05). The served index is the
legacy flat layout, so there is no build manifest or build id: the counts and the price ranges for
the Shopify rows come from the served `catalogue.parquet`, filtered to public stores, and match
the live `/readyz` total (`reports/served_index_2026-12-01.md`; the per-store counts above are
indexed counts as of 2026-12-01, the searchable total is in `reports/served_index_2026-12-05.md`). The live index also carries
stores that are not listed in this demo table; Myntra, Flipkart and H&M are not served.

See **[BRANDS.md](BRANDS.md)** for the full reference sheet including Buy-CTA URL verification and
instructions for adding any new Shopify brand.

---

## Quick Start

Runs the **Snitch** demo — no external credentials needed except a Groq API key (free tier).

### 1. Clone and install

```bash
git clone https://github.com/gaurav-gandhi-2411/agentic-shopping-assistant
cd agentic-shopping-assistant
pip install -r requirements.txt
```

### 2. Configure your Groq API key

```bash
cp .env.example .env
```

Open `.env` and make two changes:

```
GROQ_API_KEY=gsk_...       # your key from console.groq.com (free tier)
LLM_PROVIDER=groq          # uncomment this line to use Groq instead of Ollama
```

### 3. Download the Snitch catalogue and build the retrieval index

```bash
python scripts/download_shopify.py --domain snitch.co.in   # live public API
python scripts/01_build_retrieval.py --brand snitch --sample 0
```

### 4. Start the backend

```bash
JWT_VERIFICATION_DISABLED=true BRAND=snitch uvicorn api.main:app --reload
# → Uvicorn running on http://127.0.0.1:8080
```

### 5. Start the frontend (new terminal)

```bash
cd frontend
cp .env.local.example .env.local    # no edits needed for local dev
npm install
npm run dev
# → Ready on http://localhost:3000
```

### 6. Open and try it

Open **http://localhost:3000** and type one of the suggestion chips, or try:

> *"Oversized streetwear shirts under ₹1500"*

Every product card shows a real INR price and a **Buy** button that opens the live Snitch product
page. Multi-turn refinement, comparisons, and outfit bundling all work the same way.

**One-command shortcut** (after running `make install` once):

```bash
make demo BRAND=snitch
```

---

## Brand switching

To switch brands, change `BRAND=` and point to that brand's pre-built index:

```bash
BRAND=fashor uvicorn api.main:app --reload
```

Each brand is defined by a single file, `brands/{slug}.yaml`, which sets the display name,
theme colours, tagline, currency, sizing system, PDP URL template, and suggestion chips. The
Docker image ships all brand configs; only the `BRAND=` environment variable and `INDEX_STORE_URI`
differ between Cloud Run deployments.

**Adding a Shopify brand is config-driven (a YAML file plus the two scripts below):**

```bash
python scripts/download_shopify.py --domain yourbrand.com
cp brands/snitch.yaml brands/yourbrand.yaml   # edit display_name, colours, pdp_url_template
python scripts/01_build_retrieval.py --brand yourbrand --sample 0
BRAND=yourbrand uvicorn api.main:app --reload
```

Full guide — Shopify auto-ingestion, CSV-based ingestion, Cloud Run deploy:
**[CLIENT_ONBOARDING.md](CLIENT_ONBOARDING.md)**

---

## Architecture

```
Browser (Next.js 15)
    │  WebSocket /chat/stream  +  REST /conversations/*
    ▼
FastAPI (api/)  ── Supabase RS256 JWT auth ── PostgresSessionStore
    │
    ▼
LangGraph StateGraph
  router_node → search / compare / filter / outfit / clarify / respond
       │                                        │
       ▼                                        ▼
HybridRetriever                            Groq LLM
(FAISS IndexFlatIP + BM25Okapi / RRF)  (model set in config.yaml)
       │
ConversationMemory (6-turn rolling window, Postgres-backed)
```

The router uses a two-layer control flow: an LLM router classifies intent and a code-level guard
in `route_decision()` enforces deterministic transitions after search/compare nodes return results,
eliminating 6-iteration loops without relying on prompt instructions.

### Tech stack

| Layer | Choice |
|---|---|
| Agent framework | LangGraph StateGraph |
| Dense retrieval | FAISS `IndexFlatIP` + `sentence-transformers/all-MiniLM-L6-v2` (384-dim), served as fp32 ONNX on onnxruntime CPU (no torch at runtime) |
| Sparse retrieval | `rank_bm25` (BM25Okapi) |
| Fusion | Reciprocal Rank Fusion (k=60) |
| LLM | Groq; model set in `config.yaml` (currently `openai/gpt-oss-20b`, as of 2026-12-01), with fallback models; Ollama supported for local dev |
| API | FastAPI + uvicorn, streaming WebSocket |
| Frontend | Next.js 15, TanStack Query, Tailwind CSS |
| Auth | Supabase RS256 JWT (bypassable in dev via `JWT_VERIFICATION_DISABLED=true`) |
| Deployment | Google Cloud Run (API) + Vercel (frontend) |

**Detailed deploy:** [DEPLOY.md](DEPLOY.md)  
**Brand onboarding:** [CLIENT_ONBOARDING.md](CLIENT_ONBOARDING.md)

---

## Tests

```bash
pytest -m "not requires_ollama"
```

Tests that need pre-built index files skip automatically on a fresh checkout. Run
`python scripts/01_build_retrieval.py --brand snitch --sample 0` first to un-skip them.
The full test suite runs in CI on every PR.

**Reranker result (2026-11-26):** nDCG@5 0.890 for the production reranker vs 0.864 for the eval-C
variant (diff +0.026, paired bootstrap 95% CI [-0.007, +0.076], 10,000 resamples, seed 42). The
gate ran on 53 queries; 49 have a defined nDCG@5 and enter the paired analysis. Relevance labels
are LLM-consensus (three model families: gpt-oss-120b, qwen3.8-27b, claude), not human ground
truth. Source: [`reports/rerank_gate_2026-11-26/gate_live.md`](reports/rerank_gate_2026-11-26/gate_live.md).
Agreement among the three judges on the 961 stage-2 retrieval-eval items: Krippendorff's alpha
(ordinal metric, graded 0/1/2 labels) 0.866, bootstrap 95% CI [0.848, 0.884]; the nominal-metric
alpha on the same data is 0.700. Definition and reproduction:
[`docs/evals/stage2-labelling.md`](docs/evals/stage2-labelling.md).

**Reference eval harness:** the committed baseline is 32 queries, 31/32 pass (April 2026, Groq;
`reports/eval_baseline_groq.md`). Later quality gates live in `scripts/eval_gate.py` (see
`reports/final_scorecard_2026-07-12.txt`). Run the harness with:

```bash
python -m eval.run --provider groq
```

---

## Performance Budgets (StyleMaitri frontend)

Per-product numeric performance budgets (rule 15e) — measured baseline and artifact in
`reports/performance-baseline-2026-07-12.md` (Lighthouse 13.4.0, desktop preset, 2026-07-12).

| Budget | Value | Measured baseline |
|---|---|---|
| Initial JS bundle | ≤ 350 KB | 269.5 KB |
| LCP | ≤ 1500 ms | 812 ms |
| TBT | ≤ 200 ms | 2.5 ms |
| CLS | ≤ 0.05 | 0 |

"Feels fast" is not a measurement — these numbers are what perf claims about StyleMaitri get checked against going forward, per rule 65b.

---

## Known limitations

- **Static catalogue snapshot** — the index is a point-in-time snapshot of the catalogue.
  New products require a re-download, re-index, and container restart. There is no live stock
  feed or real-time price sync.
- **Link-out checkout, no cart** — the Buy CTA opens the brand's product page in a new tab.
  The assistant does not integrate with a cart, payment processor, or inventory system.
- **Single-session memory without a database** — conversation history resets on page refresh
  unless `DATABASE_URL` is set in `.env`. With Supabase configured, sessions persist across
  restarts.
- **Outfit suggestions are heuristic** — complement categories and colour matching are rule-based
  (see `src/agents/tools.py`), not trained from co-purchase data. Results are plausible but not
  fashion-expert quality.

---

## License

MIT. See [LICENSE](LICENSE).
