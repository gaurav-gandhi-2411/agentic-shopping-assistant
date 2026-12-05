# Served index, searchable (eligible) count, 2026-12-05

Read-only measurement of the live service; nothing was changed or re-run.

- Service `asa-stylist-api`, revision `asa-stylist-api-00095-gap` (100 % traffic), deployed from master 2cc9e6d (#159, allowlist hardening).
- Source: Cloud Run log line `nonfashion_index_scan` written by `src/retrieval/hybrid_search.py` at index load, timestamp 2026-12-05T03:14:49Z, project `stylemaitri-prod-260813`:
  `{"event": "nonfashion_index_scan", "rows": 89407, "count": 460, "excluded_by_source": {"type": 165, "title": 235, "veto": 26, "none": 34}}`
- Indexed rows: 89,407 (equals `/readyz` `items_served`). Excluded by the fashion allowlist at query time: 460 (0.51 %). Searchable (eligible): 89,407 - 460 = **88,947**.
- Stores: 38 indexed stores (`reports/served_index_2026-12-01.md:79`). The per-store eligible counts were NOT measured (the log carries totals only), so "38 stores" means indexed stores; the smallest indexed stores are shopkop (32), juttichooindia (38), chappers (55), vhaan (92), and a store would only drop out if all of its rows were excluded.
