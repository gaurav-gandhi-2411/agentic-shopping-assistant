# Dry run vs served catalogue (offline)

- served rows (public stores): 89407
- states (the `state` column says which one each store's rows came from; the latest COMPLETE state per store wins, else the latest one with rows):
  - #1: `C:\Users\gaura\AppData\Local\Temp\claude\agentic-shopping-assistant\20261207\dry38b\final\out\index-state.npz`
  - #2: `C:\Users\gaura\AppData\Local\Temp\claude\agentic-shopping-assistant\20261207\dry38c\final\out\index-state.npz`
- join key: `article_id` (Shopify product id); cross-check: `pdp_handle`
- stores with a COMPLETE crawl: 37 of 38; totals below cover those only
- complete stores: served 74704, dry kept 74406, matched 51129, new 23277, gone 23575
- `gone_handle_still_listed`: served items missing from the dry run whose handle is still in the fetched feed; consistent with sold-out or filtered by the build (the handle map holds no availability, so this is NOT verified)
- price columns: the served prices are an older snapshot; differences mix real price changes with any adapter difference and cannot be separated offline
- a `partial` store's gone/new are artefacts of its unfinished crawl

| store | crawl | state | served | dry_kept | matched | match_of_served | new | gone | gone_handle_still_listed | price_changed | median_rel_change | median_abs_rel_change | feed_distinct_products |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5-elements | complete | #2 | 1530 | 1604 | 1394 | 0.911 | 210 | 136 | 90 | 7 | 0.6667 | 0.6667 | 1740 |
| blissclub | complete | #2 | 178 | 113 | 90 | 0.506 | 23 | 88 | 84 | 31 | 0.091 | 0.1334 | 247 |
| campusshoes | complete | #2 | 2067 | 2324 | 1804 | 0.873 | 520 | 263 | 180 | 1526 | 0.0839 | 0.1202 | 3916 |
| chappers | complete | #2 | 55 | 35 | 34 | 0.618 | 1 | 21 | 0 | 28 | 0.0244 | 0.0244 | 186 |
| coralhaze | complete | #2 | 266 | 170 | 140 | 0.526 | 30 | 126 | 94 | 101 | -0.412 | 0.412 | 319 |
| daivik | complete | #2 | 1188 | 1585 | 948 | 0.798 | 637 | 240 | 226 | 27 | 0.077 | 0.1333 | 2644 |
| fashor | complete | #2 | 2343 | 2032 | 1341 | 0.572 | 691 | 1002 | 1002 | 88 | -0.3017 | 0.3017 | 4520 |
| fizzygoblet | complete | #2 | 338 | 243 | 184 | 0.544 | 59 | 154 | 100 | 30 | 0.1324 | 0.1324 | 378 |
| globalrepublic | complete | #2 | 3740 | 1903 | 1295 | 0.346 | 608 | 2445 | 2442 | 1116 | -0.2859 | 0.286 | 4461 |
| houseofvian | complete | #2 | 380 | 270 | 242 | 0.637 | 28 | 138 | 115 | 128 | 0.25 | 0.25 | 392 |
| irasoles | complete | #2 | 254 | 134 | 126 | 0.496 | 8 | 128 | 111 | 0 |  |  | 250 |
| ishhaara | complete | #2 | 8742 | 8700 | 7621 | 0.872 | 1079 | 1121 | 638 | 201 | 0.4001 | 0.42 | 9500 |
| jadeblue | complete | #2 | 8023 | 4185 | 3446 | 0.43 | 739 | 4577 | 296 | 1903 | 0.4287 | 0.4287 | 4616 |
| jompers | complete | #2 | 2758 | 2138 | 1604 | 0.582 | 534 | 1154 | 1150 | 57 | -0.1073 | 0.1093 | 5064 |
| juttichooindia | complete | #2 | 38 | 38 | 38 | 1.0 | 0 | 0 | 0 | 0 |  |  | 62 |
| kalapuri | complete | #2 | 352 | 334 | 265 | 0.753 | 69 | 87 | 58 | 8 | 0.097 | 0.097 | 463 |
| kalpraag | complete | #2 | 637 | 535 | 391 | 0.614 | 144 | 246 | 0 | 370 | 0.0909 | 0.1066 | 538 |
| kisah | complete | #2 | 2709 | 2389 | 1827 | 0.674 | 562 | 882 | 296 | 1448 | -0.05 | 0.1452 | 3118 |
| korakari | complete | #2 | 129 | 149 | 129 | 1.0 | 20 | 0 | 0 | 1 | 0.3003 | 0.3003 | 151 |
| kraftojodhpur | complete | #2 | 96 | 96 | 94 | 0.979 | 2 | 2 | 2 | 0 |  |  | 110 |
| libas | sitemap | #2 | 14703 | 8795 | 3367 | 0.229 | 5428 | 11336 | 6173 | 3292 | -0.2501 | 0.3017 | 25000 |
| mohanlalsons | complete | #2 | 1733 | 80 | 10 | 0.006 | 70 | 1723 | 104 | 2 | -0.0002 | 0.0002 | 366 |
| mortantra | complete | #2 | 5213 | 4662 | 3770 | 0.723 | 892 | 1443 | 106 | 95 | 0.2 | 0.2 | 4810 |
| powerlook | complete | #2 | 963 | 1531 | 666 | 0.692 | 865 | 297 | 282 | 179 | -0.143 | 0.1668 | 2183 |
| rathore | complete | #2 | 1464 | 1398 | 1309 | 0.894 | 89 | 155 | 111 | 79 | 0.1316 | 0.1316 | 1519 |
| shopkop | complete | #2 | 32 | 33 | 32 | 1.0 | 1 | 0 | 0 | 1 | 0.2564 | 0.2564 | 33 |
| silvertraq | complete | #2 | 309 | 424 | 277 | 0.896 | 147 | 32 | 5 | 189 | -0.2779 | 0.2779 | 430 |
| snitch | complete | #2 | 7040 | 13022 | 6530 | 0.928 | 6492 | 510 | 335 | 3765 | 0.429 | 0.429 | 24272 |
| southtemplejewellery | complete | #2 | 431 | 434 | 345 | 0.8 | 89 | 86 | 76 | 196 | 0.0504 | 0.1157 | 586 |
| sukkhi | complete | #2 | 1073 | 895 | 874 | 0.815 | 21 | 199 | 199 | 739 | 0.058 | 0.0588 | 8963 |
| taurjuttis | complete | #2 | 209 | 218 | 205 | 0.981 | 13 | 4 | 1 | 0 |  |  | 247 |
| theamethyststore | complete | #2 | 10085 | 12279 | 6943 | 0.688 | 5336 | 3142 | 2803 | 6619 | 0.0001 | 0.015 | 17541 |
| thejewelbox | complete | #2 | 95 | 274 | 59 | 0.621 | 215 | 36 | 17 | 59 | 0.5025 | 0.5025 | 343 |
| tjori | complete | #2 | 2714 | 2180 | 1892 | 0.697 | 288 | 822 | 241 | 61 | -0.1254 | 0.1454 | 2458 |
| vastramay | complete | #2 | 2978 | 3249 | 2022 | 0.679 | 1227 | 956 | 268 | 1930 | -0.123 | 0.1479 | 4439 |
| vhaan | complete | #2 | 92 | 83 | 82 | 0.891 | 1 | 10 | 1 | 0 |  |  | 108 |
| virgio | complete | #2 | 1615 | 2159 | 1369 | 0.848 | 790 | 246 | 237 | 799 | -0.2501 | 0.2503 | 3343 |
| voylla | complete | #2 | 2835 | 2508 | 1731 | 0.611 | 777 | 1104 | 1104 | 148 | -0.1608 | 0.167 | 12213 |

## Sample of gone (served, not in dry run): 30 of 23575 (seed 42, complete stores only)

| store | title | path |
|---|---|---|
| vastramay | White Polka Dot Cotton Dress For Girl's | /products/vastramay-white-polka-dot-cotton-dress-for-girls |
| fashor | Floral Printed Mirror & zari Embroidered Kurta with Palazzo - Burgundy | /products/floral-printed-mirror-zari-embroidered-kurta-with-palazzo-burgundy |
| globalrepublic | Velveteen Check Jacket | /products/velveteen-check-jacket-grmw25by2518mlti |
| globalrepublic | Mustard Cotton Printed Loose Fit Nightsuit | /products/women-mustard-cotton-printed-loose-fit-night-suit-set |
| tjori | Golden Dome Cage Brass Juda Pin | /products/golden-dome-cage-brass-juda-pin |
| chappers | Rana - Brown | /products/rana |
| globalrepublic | Purple Sleeveless Hosiery Tube Top | /products/purple-sleeveless-hosiery-tube-top |
| daivik | AD Pendant Droplet Necklace with Earrings in 2 Colors (Price for Each) | /products/ad-pendant-droplet-necklace-with-earrings-in-2-colors-price-for-each |
| fashor | Ethnic Floral Printed & Mirror Work A-Line Co-ord Set - Off White | /products/ethnic-floral-printed-mirror-work-a-line-co-ord-set-off-white |
| jadeblue | Black Suit / JadeBlue | /products/black-suit-jadeblue-8r7y |
| tjori | Lavender Cotton Kurti | /products/lavender-cotton-kurti-mk324 |
| campusshoes | CD-111-KIDS Grey Kids Sneakers | /products/cd-111-kids-gry-blk-kids-sneakers |
| ishhaara | Flower Jadau Kundan Bugadi Earrings | /products/flower-jadau-kundan-bugadi-earrings |
| mohanlalsons | MLS EMBROIDERED KURTA PAJAMA | /products/moha-kpem-mls01-3158 |
| ishhaara | Jadau Tilak Teeka | /products/jadau-tilak-teeka |
| powerlook | Yellow Brushed Checks Shirt | /products/yellow-brushed-checks-shirt |
| kisah | Black Cotton Jacquard Pathani Kurta | /products/black-cotton-jacquard-pathani-kurta-ka-1274 |
| virgio | Linya/100% Cotton Checked Co-Ord Set | /products/ap26-linya-cotton-checked-co-ord-set |
| mohanlalsons | MLS COTTON KURTA ( MID LENGTH) | /products/moha-kuml-mls01-01792 |
| southtemplejewellery | Minimalist Temple Pendant Set – Gold-Plated Ruby Charm | /products/minimalist-temple-pendant-set-gold-plated-ruby-charm |
| fashor | Abstract Printed Asymmetric Kurta with Pyjama - Purple | /products/abstract-printed-asymmetric-kurta-with-pyjama-purple |
| sukkhi | Sukkhi Attractive Choker Gold Plated Necklace Set for Women | /products/copy-of-9999-sukkhi-modish-choker-gold-plated-necklace-set-for-women |
| globalrepublic | Black Cotton Regular Fit Top | /products/black-cotton-regular-fit-top |
| theamethyststore | Heritage Nagas Chain Set | /products/heritage-nagas-chain-set |
| fashor | Solid Embroidered Princess Cut Panelled Kurta with Palazzo - Black | /products/solid-embroidered-princess-cut-panelled-kurta-with-palazzo-black |
| fizzygoblet | Chill Pill : Wedge Heels | /products/chill-pill-wedge-heels |
| theamethyststore | Aadhikumaran 3D Spl Pendant | /products/aadhikumaran-3d-spl-pendant |
| kisah | Purple Silk Blend Jacquard Short Kurta | /products/purple-silk-blend-jacquard-short-kurta-ka-3088 |
| snitch | Slim Fit Stretch T-Shirt | /products/slim-fit-stretch-t-shirt-4rn005-06 |
| tjori | Triple Coin Oxidized Silver Statement Necklace Set | /products/triple-coin-oxidized-silver-statement-necklace-set |

## Sample of new (in dry run, not served): 30 of 23277 (seed 42, complete stores only)

| store | title | path |
|---|---|---|
| snitch | Submerged Stripe Black Seersucker Shirt | /products/submerged-stripe-black-seersucker-shirt |
| vastramay | Men's Navy Blue Suiting Ethnic Motifs Waist Length Nehru Jacket | /products/men-navy-blue-suiting-ethnic-motifs-waist-length-kurta-pant-set-with-vasmj1502nb |
| theamethyststore | Aadhika Kundan Choker Set | /products/aadhika-kundan-choker-set |
| snitch | Grey Self-Design Stretch Trousers | /products/grey-self-design-stretch-trousers-4msr5209-01 |
| snitch | EASE LITE Soft Elastic Stretch Trunks | /products/regular-fit-grey-underwear-4tru004-05 |
| vastramay | Men's Navy Blue Solid Sequin Zardozi Embroidery Indo-Western with Black Pant Sty | /products/men-navy-blue-solid-sequin-zardozi-embroidery-indo-western-with-black-pant-style-pyjama-set |
| jompers | Cotton Blend Ethnic Printed Kurta with Korean Pants | /products/cotton-blend-ethnic-printed-kurta-with-korean-pants-65kp_pj11b_5573beige |
| theamethyststore | Vikasaa Stone Ring | /products/stone-ring |
| theamethyststore | Most Lovely Diamond Design Pendant | /products/most-lovely-diamond-design-pendant |
| theamethyststore | Fit-For-Royal Avikam Long Necklace | /products/fit-for-royal-avikam-long-necklace |
| virgio | Maro/Cotton Vneck Maxi Shirt Dress | /products/mod-maro-cotton-vneck-maxi-shirt-dress |
| virgio | Agota/Stripes Cotton Viscose Full Sleeve Shirt | /products/mod-agota-stripes-cotton-viscose-full-sleeve-shirt |
| fashor | Blush Pink Floral Cotton Anarkali Set with Zari Embroidery, Palazzo & Dupatta | /products/blush-pink-floral-cotton-anarkali-set-with-zari-embroidery-palazzo-dupatta |
| snitch | Stygian White Linen Pant | /products/stygian-white-linen-pant |
| southtemplejewellery | Traditional Temple Jewellery Short Necklace Set with Ruby Stones k-1764 | /products/traditional-temple-jewellery-short-necklace-set-with-ruby-stones |
| theamethyststore | Effortlessly Wearable Avikam Mangalsutra Chain | /products/effortlessly-wearable-avikam-mangalsutra-chain |
| kisah | Wine Schiffli Kurta | /products/kisah-mens-kurta-ka-1325 |
| snitch | Verti-Zip Black T-Shirt | /products/verti-zip-black-t-shirt |
| snitch | Snap Button Regular Fit Polo T-Shirt | /products/cotton-blend-ribbed-regular-fit-polo-t-shirt-4mst2730-01 |
| fashor | Solid Ethnic Floral Thread Embroidered Straight Fit Co-ord Set - Green | /products/solid-ethnic-floral-thread-embroidered-straight-fit-co-ord-set-green-1 |
| snitch | White Vintage Print Embroidered Luxe Shirt | /products/white-vintage-print-embroidered-luxe-shirt-4mss3729-02 |
| theamethyststore | Beautiful Bracelet With Ring | /products/beautiful-bracelet-with-ring |
| theamethyststore | Tanuja Short Necklace Set | /products/tanuja-short-necklace-set |
| ishhaara | Pink Kundan Necklace Earring Set | /products/pink-kundan-necklace-earring-set |
| daivik | Diwali Sale Bangles D26515 (Openable Kada) | /products/diwali-sale-bangles-d26515 |
| snitch | Cropped Oversized Seersucker Shirt | /products/checks-100-cotton-oversized-shirt-4shs053-05 |
| powerlook | Black Twill Detail Barrel Track pants | /products/black-twill-detail-barrel-track-pants |
| ishhaara | Bridal Kada Bangle Set | /products/bridal-kada-bangle-set |
| ishhaara | Kundan Peacock Maang Tikka With Pearl And Green Bead Drops | /products/kundan-peacock-maang-tikka-with-pearl-and-green-bead-drops |
| snitch | 100% Linen Straight Fit Luxe Trousers | /products/textured-straight-fit-trousers-4ljo002-03 |
