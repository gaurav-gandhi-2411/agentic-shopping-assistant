# Served index snapshot, 2026-12-01

Read-only measurement of what the live Cloud Run service serves. Nothing was written to the cloud.

## What is served

- Service `asa-stylist-api`, project `stylemaitri-prod-260813`, region `asia-south1`, 100 % of traffic on
  revision `asa-stylist-api-00060-gif` (created 2026-11-30T14:13:11Z, master 54fdd97).
- The revision is NOT pinned: its env has `DEMO_MODE`, `LLM_PROVIDER`, `CORS_ORIGINS` and
  `INDEX_STORE_URI=gs://asa-demo-indices-stylemaitri-prod/unified/`, and no `INDEX_BUILD_ID`.
  `gcloud storage ls gs://asa-demo-indices-stylemaitri-prod/builds/` matches no objects.
- The served index is therefore the legacy flat layout, which has NO `build_manifest.json`
  (`/readyz` reports `"layout":"legacy (no manifest)"`, `"build_id":"legacy"`). There is no manifest and
  no build id to cite. The objects under `unified/unified/` were uploaded 2026-08-13
  (`catalogue.parquet` 2026-08-13T15:55:04Z, md5 `4tf5Df+D9ilSV+jGfL01wQ==`).
- Live `GET /readyz` on 2026-12-01: `retriever ok (112,425 vectors)`, `catalogue ok (89,407 items)`,
  `items_served 89407`.

## How per-store counts were derived (instead of a manifest)

`catalogue.parquet` was downloaded read-only and every row's `store` was filtered with
`src.config.store_registry.is_public` (the same filter the service applies at load). Result: 112,425 rows
in the file; 89,407 public rows (equal to the live `/readyz` `items_served`), 38 public stores.
Rows not served: myntra 13,009, flipkart 9,081, bhasinbrothers 577, priyaasi 351 (non-public in the
registry). H&M is not in the file at all.

Commands (all read-only):

```
gcloud run revisions describe asa-stylist-api-00060-gif --region=asia-south1 --account=gaurav.gandhi1129@gmail.com --project=stylemaitri-prod-260813
gcloud storage ls -l gs://asa-demo-indices-stylemaitri-prod/unified/unified/
gcloud storage cp gs://asa-demo-indices-stylemaitri-prod/unified/unified/catalogue.parquet <scratch>
curl https://asa-stylist-api-ec3mwppesa-el.a.run.app/readyz
python -I -c "<read parquet; filter store.map(is_public); value_counts; price_inr min/max per store>"
```

## Per-store served items (public rows only)

| Store | Items |
|---|---|
| libas | 14,703 |
| theamethyststore | 10,085 |
| ishhaara | 8,742 |
| jadeblue | 8,023 |
| snitch | 7,040 |
| mortantra | 5,213 |
| globalrepublic | 3,740 |
| vastramay | 2,978 |
| voylla | 2,835 |
| jompers | 2,758 |
| tjori | 2,714 |
| kisah | 2,709 |
| fashor | 2,343 |
| campusshoes | 2,067 |
| mohanlalsons | 1,733 |
| virgio | 1,615 |
| 5-elements | 1,530 |
| rathore | 1,464 |
| daivik | 1,188 |
| sukkhi | 1,073 |
| powerlook | 963 |
| kalpraag | 637 |
| southtemplejewellery | 431 |
| houseofvian | 380 |
| kalapuri | 352 |
| fizzygoblet | 338 |
| silvertraq | 309 |
| coralhaze | 266 |
| irasoles | 254 |
| taurjuttis | 209 |
| blissclub | 178 |
| korakari | 129 |
| kraftojodhpur | 96 |
| thejewelbox | 95 |
| vhaan | 92 |
| chappers | 55 |
| juttichooindia | 38 |
| shopkop | 32 |
| **Total** | **89,407** (38 stores) |

## Price range (`price_inr`, served rows) for the four README Shopify rows

| Store | Min | Max |
|---|---|---|
| snitch | 279 | 5,699 |
| powerlook | 399 | 2,499 |
| fashor | 499 | 7,399 |
| virgio | 359 | 4,999 |

`data/samples/in_feed.csv` (Sample IN): 200 rows, price_inr 299 to 4,999.
