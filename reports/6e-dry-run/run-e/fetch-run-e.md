# Run E fetch (49162114807, head 613dd67; libas, virgio)

{"mode": "delta_fetch", "requests_per_store": 80, "min_gap_s": 1.0, "stores_attempted": 2, "outcomes": {"partial": 2}, "requests_total": 156, "http_status_counts": {"200": 155, "429": 1}, "items_total": 109, "elapsed_seconds": 155.4}

| store | status | mode | pages | requests | items | new | changed | gone | baseline | sitemap_product_count | 429 | seconds | detail |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| libas | partial | delta | 0 | 81 | 37 | 513 | 0 | 2 | 25621 | 26134 | 0 | 80.1 | 476 new/changed products left for the next run |
| virgio | partial | delta | 0 | 75 | 72 | 77 | 0 | 1 | 3342 | 3419 | 1 | 75.3 | HTTP 429, Retry-After=None, after 0 retry; 0 items fetched before stopping [/products/mod-virena-cotton-ruffled-neck-with-tieup-top.json]; partial progress kept (72 products) |
