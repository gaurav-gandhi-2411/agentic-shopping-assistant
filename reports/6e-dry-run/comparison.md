# Dry run vs served catalogue (offline)

- served rows (public stores): 89407
- states (the `state` column says which one each store's rows came from; the latest COMPLETE state per store wins, else the latest one with rows):
  - #1: `C:\Users\gaura\AppData\Local\Temp\claude\agentic-shopping-assistant\20261207\dry38c\final\out\index-state.npz`
  - #2: `C:\Users\gaura\AppData\Local\Temp\claude\agentic-shopping-assistant\20261207\dry38e\final\out\index-state.npz`
  - #3: `C:\Users\gaura\AppData\Local\Temp\claude\agentic-shopping-assistant\20261207\dry38f\final\out\index-state.npz`
- join key: `article_id` (Shopify product id); cross-check: `pdp_handle`
- stores with a COMPLETE crawl: 37 of 38; totals below cover those only
- complete stores: served 74704, dry kept 73173, matched 50482, new 22691, gone 24222
- `gone_handle_still_listed`: served items missing from the dry run whose handle is still in the fetched feed; consistent with sold-out or filtered by the build (the handle map holds no availability, so this is NOT verified)
- price columns: the served prices are an older snapshot; differences mix real price changes with any adapter difference and cannot be separated offline
- a `partial` store's gone/new are artefacts of its unfinished crawl

| store | crawl | state | served | dry_kept | matched | match_of_served | new | gone | gone_handle_still_listed | price_changed | median_rel_change | median_abs_rel_change | feed_distinct_products |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5-elements | complete | #3 | 1530 | 1601 | 1391 | 0.909 | 210 | 139 | 90 | 7 | 0.6667 | 0.6667 | 1739 |
| blissclub | complete | #3 | 178 | 111 | 89 | 0.5 | 22 | 89 | 85 | 30 | 0.091 | 0.1349 | 253 |
| campusshoes | complete | #3 | 2067 | 2289 | 1775 | 0.859 | 514 | 292 | 148 | 1497 | 0.0834 | 0.1196 | 3762 |
| chappers | complete | #3 | 55 | 35 | 34 | 0.618 | 1 | 21 | 0 | 28 | 0.0244 | 0.0244 | 185 |
| coralhaze | complete | #3 | 266 | 170 | 140 | 0.526 | 30 | 126 | 94 | 101 | -0.412 | 0.412 | 319 |
| daivik | complete | #3 | 1188 | 1536 | 917 | 0.772 | 619 | 271 | 256 | 27 | 0.077 | 0.1333 | 2647 |
| fashor | complete | #3 | 2343 | 2032 | 1341 | 0.572 | 691 | 1002 | 1002 | 88 | -0.3017 | 0.3017 | 4530 |
| fizzygoblet | complete | #3 | 338 | 132 | 103 | 0.305 | 29 | 235 | 181 | 20 | 0.1324 | 0.1324 | 370 |
| globalrepublic | complete | #3 | 3740 | 1903 | 1295 | 0.346 | 608 | 2445 | 2441 | 1116 | -0.2859 | 0.286 | 4483 |
| houseofvian | complete | #3 | 380 | 270 | 242 | 0.637 | 28 | 138 | 115 | 128 | 0.25 | 0.25 | 392 |
| irasoles | complete | #3 | 254 | 131 | 126 | 0.496 | 5 | 128 | 110 | 0 |  |  | 246 |
| ishhaara | complete | #3 | 8742 | 8695 | 7618 | 0.871 | 1077 | 1124 | 638 | 201 | 0.4001 | 0.42 | 9556 |
| jadeblue | complete | #3 | 8023 | 4185 | 3446 | 0.43 | 739 | 4577 | 296 | 1903 | 0.4287 | 0.4287 | 4626 |
| jompers | complete | #3 | 2758 | 2130 | 1596 | 0.579 | 534 | 1162 | 1158 | 57 | -0.1073 | 0.1093 | 5137 |
| juttichooindia | complete | #3 | 38 | 38 | 38 | 1.0 | 0 | 0 | 0 | 0 |  |  | 62 |
| kalapuri | complete | #3 | 352 | 334 | 265 | 0.753 | 69 | 87 | 58 | 8 | 0.097 | 0.097 | 463 |
| kalpraag | complete | #3 | 637 | 419 | 316 | 0.496 | 103 | 321 | 79 | 301 | 0.0909 | 0.1066 | 542 |
| kisah | complete | #3 | 2709 | 2329 | 1781 | 0.657 | 548 | 928 | 313 | 1422 | -0.05 | 0.1452 | 3074 |
| korakari | complete | #3 | 129 | 115 | 102 | 0.791 | 13 | 27 | 27 | 1 | 0.3003 | 0.3003 | 151 |
| kraftojodhpur | complete | #3 | 96 | 96 | 94 | 0.979 | 2 | 2 | 2 | 0 |  |  | 110 |
| libas | sitemap | #3 | 14703 | 8942 | 3382 | 0.23 | 5560 | 11321 | 6158 | 3303 | -0.25 | 0.295 | 25658 |
| mohanlalsons | complete | #3 | 1733 | 80 | 10 | 0.006 | 70 | 1723 | 108 | 2 | -0.0002 | 0.0002 | 440 |
| mortantra | complete | #3 | 5213 | 4518 | 3653 | 0.701 | 865 | 1560 | 99 | 94 | 0.2 | 0.2 | 4716 |
| powerlook | complete | #3 | 963 | 1531 | 666 | 0.692 | 865 | 297 | 282 | 179 | -0.143 | 0.1668 | 2217 |
| rathore | complete | #3 | 1464 | 1397 | 1309 | 0.894 | 88 | 155 | 111 | 79 | 0.1316 | 0.1316 | 1518 |
| shopkop | complete | #3 | 32 | 33 | 32 | 1.0 | 1 | 0 | 0 | 1 | 0.2564 | 0.2564 | 33 |
| silvertraq | complete | #3 | 309 | 424 | 277 | 0.896 | 147 | 32 | 5 | 189 | -0.2779 | 0.2779 | 430 |
| snitch | complete | #3 | 7040 | 12461 | 6372 | 0.905 | 6089 | 668 | 324 | 3752 | 0.429 | 0.429 | 23742 |
| southtemplejewellery | complete | #3 | 431 | 425 | 336 | 0.78 | 89 | 95 | 85 | 190 | 0.0518 | 0.1157 | 586 |
| sukkhi | complete | #3 | 1073 | 894 | 873 | 0.814 | 21 | 200 | 200 | 739 | 0.058 | 0.0588 | 8963 |
| taurjuttis | complete | #3 | 209 | 218 | 205 | 0.981 | 13 | 4 | 1 | 0 |  |  | 247 |
| theamethyststore | complete | #3 | 10085 | 12229 | 6916 | 0.686 | 5313 | 3169 | 2799 | 6594 | 0.0001 | 0.0149 | 17548 |
| thejewelbox | complete | #3 | 95 | 274 | 59 | 0.621 | 215 | 36 | 17 | 59 | 0.5025 | 0.5025 | 343 |
| tjori | complete | #3 | 2714 | 2171 | 1883 | 0.694 | 288 | 831 | 89 | 61 | -0.1254 | 0.1454 | 2300 |
| vastramay | complete | #3 | 2978 | 3243 | 2020 | 0.678 | 1223 | 958 | 289 | 1928 | -0.123 | 0.1479 | 4505 |
| vhaan | complete | #3 | 92 | 83 | 82 | 0.891 | 1 | 10 | 1 | 0 |  |  | 112 |
| virgio | complete | #3 | 1615 | 2158 | 1369 | 0.848 | 789 | 246 | 237 | 799 | -0.2501 | 0.2503 | 3414 |
| voylla | complete | #3 | 2835 | 2483 | 1711 | 0.604 | 772 | 1124 | 1124 | 148 | -0.1608 | 0.167 | 12213 |

## Sample of gone (served, not in dry run): 30 of 24222 (seed 42, complete stores only)

| store | title | path |
|---|---|---|
| jompers | Embroidered Silk Blend Kurta Set for Men | /products/embroidered-silk-blend-kurta-set-for-men-65kp_p_5489brown |
| jompers | Silk Blend Kurta Pyjama Set with Golden Eagle Embroidery | /products/silk-blend-kurta-pyjama-set-with-golden-eagle-embroidery-jokp_p_5256brown |
| theamethyststore | Lakshmi Nagas Long Necklace | /products/nagas-long-necklace-37 |
| jadeblue | Red Printed Slim Fit Polo T-Shirt / JadeBlue | /products/red-printed-slim-fit-polo-t-shirt-jadeblue-s62a |
| theamethyststore | Sparkling Stone Pendant | /products/sparkling-stone-pendant |
| virgio | Esha/100% Cotton Relaxed Asymmetric Tunic Set With Wide-Leg Pants | /products/may26-ease-theory-smita-cotton-relaxed-asymmetric-tunic-set-with-wide-leg-pants |
| globalrepublic | White Loose Fit Top | /products/white-polyester-blend-loose-fit-blouse-for-women-grws24446wht |
| jadeblue | Raw Black Washed Straight Fit Jeans / Greenfibre | /products/raw-black-washed-straight-fit-jeans-greenfibre-z7mr |
| globalrepublic | Light Grey Oversized Hawk Print T-Shirt | /products/light-grey-oversized-hawk-print-t-shirt-grms26kg2603gry |
| globalrepublic | Women Oval Neck Loose Fit Top | /products/women-oval-neck-dust-pink-loose-fit-top |
| globalrepublic | Peach Cotton Regular Fit Kurta | /products/peach-cotton-regular-fit-kurta-for-women-gres23km0006pech |
| mortantra | Multicolor Gold-Plated Jadau Kundan Bracelet with Kundan Stone Setting - MBRAC74 | /products/multicolor-gold-plated-jadau-kundan-bracelet-1-piece-mbrac74 |
| snitch | Black Cotton Linen Shirt | /products/linen-blend-regular-fit-textured-shirt-4sfs013-10 |
| theamethyststore | Faiza Stone Studs | /products/faiza-stone-studs |
| vastramay | Boy's Yellow Cotton Kurta Dhoti Set | /products/vastramay-boys-yellow-cotton-kurta-dhoti-set-2025 |
| voylla | Flow Tide Brush Duo Statement Adjustable Ring Combo | /products/flow-tide-brush-duo-statement-adjustable-ring-combo-vmjai46384 |
| snitch | Toned Multi-strand Chain Bracelet | /products/modern-dark-brown-faux-leather-black-plaque-21cm-bracelet-4mac0080-01 |
| mohanlalsons | MLS EMBROIDERED JAWAHAR JACKET | /products/ggim-jjeb-mls-12811 |
| snitch | Light Weight Flannel Checks Shirt | /products/oversized-checks-shirt-4mss4554-02 |
| jadeblue | Cream Embroidered Kurta Pajama with Koti / TULA | /products/cream-embroidered-kurta-pajama-with-koti-tula-yi9o |
| voylla | Om Motif Divine Thread Rakhi For Brother / Voylla Rakhi | /products/om-motif-divine-thread-rakhi-for-brother-mdccu20027 |
| jadeblue | Navy Blue Solid Slim Fit Club Wear Trouser / JB Studio | /products/navy-blue-solid-slim-fit-club-wear-trouser-jb-studio-3ao6 |
| mortantra | Multicolor Gold-Plated Jadau Kundan Dangler Earrings with Orange Stone Setting - | /products/multicolor-gold-plated-jadau-kundan-earrings-me1542ma |
| globalrepublic | Green Striped Cotton Blend Shirt | /products/mens-green-collar-neck-printed-shirt-bd2311pr-green |
| mortantra | Multicolor Gold-Plated Mishr Statement Necklace Set with Jadau Kundan and Pearl  | /products/multicolor-gold-plated-mishr-necklace-set-mr-s817m |
| globalrepublic | Pink Muslin Embellished Suit Set | /products/soft-pink-muslin-regular-fit-suit-set-for-women-grew24jv6071sftpnk |
| mohanlalsons | MLS EMBROIDERED KURTA PAJAMA | /products/moha-kpem-mls01-3973 |
| kisah | Men's Beige Dhoti | /products/d130 |
| kalpraag | FOREST MAROON KURTA JACKET SET | /products/forest-maroon-kurta-jacket-set |
| theamethyststore | Stunning Stone Pendant | /products/stone-pendant-45 |

## Sample of new (in dry run, not served): 30 of 22691 (seed 42, complete stores only)

| store | title | path |
|---|---|---|
| vastramay | Men Mint Green Cotton Jacquard Embroidered Kurta with White Aligarh Pyjama Set | /products/men-mint-green-cotton-jacquard-embroidered-kurta-with-white-aligarh-pyjama-set-vasmk1209mgnmp890wh |
| mortantra | Multicolor Gold Plated Jadau Kundan Earrings - ME1306M | /products/multicolor-gold-plated-jadau-kundan-earrings-me1306m |
| theamethyststore | Miraya Pair Bangles | /products/pair-bangles-21 |
| snitch | Cotton Linen Checks Shirt | /products/linen-blend-checks-regular-fit-shirt-4sfs053-08 |
| globalrepublic | Black Studded Satin Party Top | /products/black-studded-satin-party-top-grww26jv2627blk |
| snitch | Tartan Matrix Sky Blue Checks Shirt | /products/tartan-matrix-sky-blue-checks-shirt |
| mortantra | Baby Pink Color Gold Plated Jadau Kundan Necklace Set - MS1398LP | /products/ms1398lp-jadau-kundan-necklace-set |
| snitch | Blue Slim Fit Corduroy Shirt | /products/blue-slim-fit-corduroy-shirt-4mss3457-04 |
| theamethyststore | Nikitha Nagas Chain | /products/nikitha-nagas-chain |
| theamethyststore | Beyond Ordinary Nagas Jhumkas | /products/beyond-ordinary-nagas-jhumkas-1 |
| globalrepublic | Cream Embellished Side-Tie Top | /products/cream-embellished-side-tie-top-grww266003crm |
| theamethyststore | Varnisha 3D Spl Pendant | /products/varnisha-3d-spl-pendant |
| theamethyststore | Dhanyasri Kundan Long Earrings | /products/dhanyasri-kundan-long-earrings |
| mortantra | Green Color Gold Plated Jadau Kundan Earrings - MJ-EAR48WGR | /products/green-color-gold-plated-jadau-kundan-earrings-mj-ear48wgr |
| ishhaara | Pink Kundan Collar Necklace | /products/cm-ug456337 |
| theamethyststore | Nimisha Nagas Necklace | /products/nimisha-nagas-necklace |
| campusshoes | Men's Black Self Design Polo Collar T-Shirt | /products/mens-black-self-design-polo-collar-t-shirt-18 |
| snitch | Placement Print Box Fit Shirt | /products/geometric-box-fit-shirt-4shs172-01 |
| theamethyststore | Impactful Stone Jhumkas | /products/impactful-stone-jhumkas |
| snitch | 100% Cotton Regular Fit Polo T-Shirt | /products/polo-textured-100-cotton-regular-fit-t-shirt-4mst2763-03 |
| silvertraq | Navy High Impact Action Bra & Aura Leggings | /products/navy-high-impact-action-bra-aura-leggings |
| virgio | Rovia/Cotton Side Tieup Detail Shirt | /products/mod-rovia-cotton-side-tieup-detail-shirt |
| virgio | Nolia/Cotton Denim Pleated Mini Skirt | /products/mod-nolia-cotton-denim-pleated-mini-skirt |
| snitch | Linen Blend Regular Fit Shorts | /products/linen-blend-regular-fit-shorts-4msh7051-04 |
| campusshoes | SL-491L-N Peach Women's Sliders | /products/sl-491l-n-peach-womens-sliders |
| fashor | Navy Blue Floral Cotton Kurta Set with Mirror Work, Palazzo & Printed Dupatta | /products/navy-blue-floral-cotton-kurta-set-with-mirror-work-palazzo-printed-dupatta |
| theamethyststore | Demands Attention Choker | /products/demands-attention-choker |
| snitch | Waggle Stripe Grey Shirt | /products/waggle-stripe-grey-shirt |
| theamethyststore | Admirable Avikam Chandhubaali | /products/admirable-avikam-chandhubaali |
| globalrepublic | Dark Grey Stretch Winter Leggings | /products/dark-grey-stretch-winter-leggings-grww26claiyagry |
