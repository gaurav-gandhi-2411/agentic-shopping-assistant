# Dry run vs served catalogue (offline)

- served rows (public stores): 89407; states: C:\Users\gaura\AppData\Local\Temp\claude\agentic-shopping-assistant\20261207\dry38b\final\out\index-state.npz
- join key: `article_id` (Shopify product id); cross-check: `pdp_handle`
- stores with a COMPLETE crawl: 35 of 38; totals below cover those only
- complete stores: served 57579, dry kept 50576, matched 38769, new 11807, gone 18810
- `gone_handle_still_listed`: served items missing from the dry run whose handle is still in the fetched feed; consistent with sold-out or filtered by the build (the handle map holds no availability, so this is NOT verified)
- price columns: the served prices are an older snapshot; differences mix real price changes with any adapter difference and cannot be separated offline
- a `partial` store's gone/new are artefacts of its unfinished crawl

| store | crawl | served | dry_kept | matched | match_of_served | new | gone | gone_handle_still_listed | price_changed | median_rel_change | median_abs_rel_change | feed_distinct_products |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5-elements | complete | 1530 | 1697 | 1469 | 0.96 | 228 | 61 | 15 | 7 | 0.6667 | 0.6667 | 1740 |
| blissclub | complete | 178 | 212 | 165 | 0.927 | 47 | 13 | 12 | 61 | 0.1001 | 0.1334 | 247 |
| campusshoes | complete | 2067 | 2324 | 1804 | 0.873 | 520 | 263 | 180 | 1526 | 0.0839 | 0.1202 | 3916 |
| chappers | complete | 55 | 35 | 34 | 0.618 | 1 | 21 | 0 | 28 | 0.0244 | 0.0244 | 186 |
| coralhaze | complete | 266 | 267 | 227 | 0.853 | 40 | 39 | 8 | 164 | -0.412 | 0.412 | 320 |
| daivik | complete | 1188 | 1670 | 990 | 0.833 | 680 | 198 | 185 | 27 | 0.077 | 0.1333 | 2645 |
| fashor | complete | 2343 | 2089 | 1393 | 0.595 | 696 | 950 | 950 | 92 | -0.3024 | 0.3024 | 4520 |
| fizzygoblet | complete | 338 | 349 | 266 | 0.787 | 83 | 72 | 19 | 49 | 0.1632 | 0.1632 | 381 |
| globalrepublic | complete | 3740 | 1903 | 1295 | 0.346 | 608 | 2445 | 2442 | 1116 | -0.2859 | 0.286 | 4461 |
| houseofvian | complete | 380 | 381 | 346 | 0.911 | 35 | 34 | 11 | 183 | 0.25 | 0.25 | 392 |
| irasoles | complete | 254 | 250 | 237 | 0.933 | 13 | 17 | 0 | 0 |  |  | 250 |
| ishhaara | complete | 8742 | 8700 | 7621 | 0.872 | 1079 | 1121 | 638 | 201 | 0.4001 | 0.42 | 9500 |
| jadeblue | complete | 8023 | 4185 | 3446 | 0.43 | 739 | 4577 | 296 | 1903 | 0.4287 | 0.4287 | 4616 |
| jompers | complete | 2758 | 2214 | 1673 | 0.607 | 541 | 1085 | 1081 | 57 | -0.1073 | 0.1093 | 5113 |
| juttichooindia | complete | 38 | 38 | 38 | 1.0 | 0 | 0 | 0 | 0 |  |  | 62 |
| kalapuri | complete | 352 | 440 | 309 | 0.878 | 131 | 43 | 15 | 20 | 0.097 | 0.097 | 465 |
| kalpraag | complete | 637 | 537 | 393 | 0.617 | 144 | 244 | 0 | 372 | 0.0909 | 0.1066 | 539 |
| kisah | complete | 2709 | 2467 | 1903 | 0.702 | 564 | 806 | 220 | 1511 | -0.0421 | 0.1431 | 3118 |
| korakari | complete | 129 | 149 | 129 | 1.0 | 20 | 0 | 0 | 1 | 0.3003 | 0.3003 | 151 |
| kraftojodhpur | complete | 96 | 96 | 94 | 0.979 | 2 | 2 | 2 | 0 |  |  | 110 |
| libas | partial | 14703 | 5399 | 1182 | 0.08 | 4217 | 13521 | 1893 | 1169 | -0.4183 | 0.4548 | 15000 |
| mohanlalsons | complete | 1733 | 103 | 10 | 0.006 | 93 | 1723 | 104 | 2 | -0.0002 | 0.0002 | 366 |
| mortantra | complete | 5213 | 4774 | 3867 | 0.742 | 907 | 1346 | 18 | 103 | 0.1905 | 0.1905 | 4810 |
| powerlook | complete | 963 | 1531 | 666 | 0.692 | 865 | 297 | 282 | 179 | -0.143 | 0.1668 | 2183 |
| rathore | complete | 1464 | 1513 | 1420 | 0.97 | 93 | 44 | 0 | 83 | 0.1316 | 0.1316 | 1519 |
| shopkop | complete | 32 | 33 | 32 | 1.0 | 1 | 0 | 0 | 1 | 0.2564 | 0.2564 | 33 |
| silvertraq | complete | 309 | 424 | 277 | 0.896 | 147 | 32 | 5 | 189 | -0.2779 | 0.2779 | 430 |
| snitch | partial | 7040 | 11669 | 6377 | 0.906 | 5292 | 663 | 322 | 3670 | 0.429 | 0.429 | 15000 |
| southtemplejewellery | complete | 431 | 518 | 394 | 0.914 | 124 | 37 | 27 | 215 | 0.05 | 0.1112 | 586 |
| sukkhi | complete | 1073 | 901 | 880 | 0.82 | 21 | 193 | 193 | 741 | 0.058 | 0.0588 | 8963 |
| taurjuttis | complete | 209 | 218 | 205 | 0.981 | 13 | 4 | 1 | 0 |  |  | 247 |
| theamethyststore | partial | 10085 | 10438 | 5149 | 0.511 | 5289 | 4936 | 2319 | 4875 | 0.0003 | 0.0131 | 15000 |
| thejewelbox | complete | 95 | 274 | 59 | 0.621 | 215 | 36 | 17 | 59 | 0.5025 | 0.5025 | 343 |
| tjori | complete | 2714 | 2180 | 1892 | 0.697 | 288 | 822 | 240 | 61 | -0.1254 | 0.1454 | 2456 |
| vastramay | complete | 2978 | 3324 | 2028 | 0.681 | 1296 | 950 | 262 | 1935 | -0.1229 | 0.1479 | 4439 |
| vhaan | complete | 92 | 83 | 82 | 0.891 | 1 | 10 | 1 | 0 |  |  | 108 |
| virgio | complete | 1615 | 2159 | 1369 | 0.848 | 790 | 246 | 237 | 799 | -0.2501 | 0.2503 | 3343 |
| voylla | complete | 2835 | 2538 | 1756 | 0.619 | 782 | 1079 | 1079 | 148 | -0.1608 | 0.167 | 12213 |

## Sample of gone (served, not in dry run): 30 of 18810 (seed 42, complete stores only)

| store | title | path |
|---|---|---|
| mohanlalsons | MLS PRINTED KURTA PAJAMA | /products/chit-kppt-mls-13009 |
| virgio | Meher/100% Viscose Relaxed High-Low Tunic Set With Wide-Leg Pants | /products/may26-ease-theory-mumtaz-viscose-relaxed-high-low-tunic-set-with-wide-leg-pants |
| mohanlalsons | MLS KURTA JAWAHAR SET | /products/sway-kjst-mls-9578 |
| jadeblue | Olive Solid Uno Fit Casual Trouser / JadeBlue | /products/olive-solid-uno-fit-casual-trouser-jadeblue-e5sj |
| tjori | Champagne Square Drops Earrings | /products/champagne-square-drops-earrings-cm169-10 |
| mohanlalsons | MLS KIDS COTTON KURTA PAJAMA | /products/mls-kids-cotton-kurta-pajama |
| vastramay | Men's Black And White Rayon Cotton Kurta Patiala Set | /products/vastramay-mens-black-and-white-rayon-cotton-kurta-patiala-set |
| globalrepublic | Green Solid Cotton Blend Cargo Lower | /products/light-pista-solid-cotton-blend-relaxed-fit-lower-grww24ml2428ltpsta |
| vastramay | Men's Black Pure Cotton Chikankari Kurta Pant | /products/vastramay-mens-black-chickankari-kurta-and-white-cotton-pant-with-prayer-cap |
| jadeblue | Tinted Dark Blue Washed Slim Fit Jeans / Greenfibre | /products/tinted-dark-blue-washed-slim-fit-jeans-greenfibre-2rtj |
| mortantra | Dark Green Dual-Tone Gold- & Silver-Plated Tribal Dangler Earrings with Peacock  | /products/green-color-tribal-earrings-ek-sfear457wgr |
| jadeblue | White Checked Regular Fit Formal Shirt / JadeBlue | /products/white-checked-regular-fit-formal-shirt-jadeblue-qphl |
| powerlook | Beige Contrast Belt Linen Trouser | /products/beige-contrast-belt-linen-trouser |
| mohanlalsons | MLS MID LENGTH KURTA | /products/rpcs-kuml-mls-10663 |
| tjori | Anika Allover Kalamkari Kalidar Skirt | /products/anika-allover-kalamkari-kalidar-skirt-tjmk315 |
| mohanlalsons | MLS EMBROIDERED JAWAHAR JACKET | /products/moha-jjeb-mls01-3570 |
| mortantra | Basra Edit - Real Pearls Navratna Gold Plated Mishr Necklace Set with Moon Motif | /products/basra-edit-real-pearls-navratna-gold-plated-mishr-necklace-set-mr-s838n |
| ishhaara | Waterdrop Shaped Charm Earrings | /products/waterdrop-shaped-charm-earrings |
| jadeblue | Brown & Blue Checked Slim Fit Formal Shirt / Metal | /products/brown-blue-checked-slim-fit-formal-shirt-metal-gqol |
| mohanlalsons | MLS Embroidered Stole | /products/mls-embroidered-stole-sp-1101-wine |
| fashor | Ethnic Floral Printed & Embroidered A-Line Kurta - Black | /products/ethnic-floral-printed-embroidered-a-line-kurta-black-2 |
| voylla | Apsara Bliss Jhumka Earrings With Chain | /products/apsara-bliss-jhumka-earrings-with-chain-vmjai44204 |
| jadeblue | Moroccan Blue Printed Slim Fit Casual Shirt / Greenfibre | /products/moroccan-blue-printed-slim-fit-casual-shirt-greenfibre-q7nh |
| jompers | Embroidered Staight Kurtas For Men | /products/embroidered-staight-kurtas-for-men-ko_5130pista |
| jadeblue | Off White Sherwani / TULA | /products/off-white-sherwani-tula-hutq |
| globalrepublic | Multicolor Cotton Printed Kurta | /products/multicolor-cotton-regular-fit-kurta-for-women-gres23jv4004mltclr |
| globalrepublic | Olive Woolen Embroidered Kurta | /products/olive-woolen-thread-embroidered-notch-neck-kurta-grew24mg2036olv |
| tjori | Black Cotton Ajrakh Printed Full Sleeve Blouse | /products/black-cotton-ajrakh-printed-full-sleeve-blouse-mk335-2 |
| mohanlalsons | MLS PARTY SHIRT | /products/kmbc-shre-mls-12210 |
| 5-elements | Parthenios Lumba Rakhi | /products/parthenios-lumba-rakhi-5elmt-kt-073 |

## Sample of new (in dry run, not served): 30 of 11807 (seed 42, complete stores only)

| store | title | path |
|---|---|---|
| silvertraq | TraqRun Half-Zip Tee White | /products/traqrun-half-zip-tee-white |
| vastramay | Girl's Cream Georgette Digital Print Lehenga Choli Set | /products/girls-cream-georgette-digital-print-lehenga-choli-set |
| fashor | Yellow Floral Printed Cotton Anarkali Kurta Set with Embroidery, Pant & Printed  | /products/yellow-floral-printed-cotton-anarkali-kurta-set-with-embroidery-pant-printed-cotton-dupatta |
| voylla | Fractals In Nature Astral Symmetry Earrings | /products/fractals-in-nature-astral-symmetry-earrings-vmjai46552 |
| mortantra | Multicolor Gold Plated Jadau Kundan Juda - MJ58MB | /products/multicolor-gold-plated-jadau-kundan-juda-mj58mb |
| virgio | Nuvia/Cotton Fitted Shirt Dress | /products/mod-nuvia-cotton-fitted-shirt-dress |
| voylla | Gwalior Dome Jhumka Drop Earrings | /products/gwalior-dome-jhumka-drop-earrings |
| globalrepublic | Multicolor Striped Colorblock Pullover | /products/multicolor-striped-colorblock-pullover-grww26x265mlti |
| ishhaara | Pearl Fushion Choker Necklace | /products/pearl-fushion-choker-necklace |
| daivik | Pastel Strawberry Beads Mala | /products/untitled-apr18_12-17 |
| jadeblue | Green Solid Regular Fit Formal Shirt / JadeBlue | /products/green-solid-regular-fit-formal-shirt-jadeblue-9p9q |
| virgio | Ainsley/Brown Pinstripe Viscose Belted Shirt Midi Dress | /products/mod-ainsley-brown-pinstripe-viscose-belted-shirt-midi-dress |
| ishhaara | Kundan Pearl Tassel Anklet Pair | /products/kundan-pearl-tassel-anklet-pair |
| ishhaara | Heritage Sparkle Ad Necklace Set | /products/heritage-sparkle-ad-necklace-set |
| jompers | Japanese Fabric Beads Embellished Indo-Western Set | /products/japanese-fabric-beads-embellished-indo-western-set-50jind_238black |
| jompers | Men's Imported Japanese Fabric Indo-Western Set | /products/mens-imported-japanese-fabric-indo-western-set-50jind_186maroon |
| vastramay | Boy's Navy Blue Cotton Printed Knee Length Kurta and Pyjama Set | /products/boy-navy-blue-cotton-printed-knee-length-with-pyjama-vasbk1410nbnp1410wh |
| campusshoes | REMI CS-K Off White Kids Sneakers | /products/remi-cs-k-off-white-olive-kids-sneakers |
| kalpraag | Humsafar Royal Blue Indo - Western Set with Pants | /products/humsafar-royal-blue-indo-western-set |
| virgio | Miro/Relaxed Fit Coord Set | /products/mod-miro-relaxed-fit-coord-set |
| vastramay | Men's Navy Blue Indo Western Set | /products/vm-by-vastramay-mens-navy-blue-indo-western-set |
| daivik | AD Leaf Jhumkas in 2 Colors | /products/ad-leaf-jhumkas-in-2-colors |
| 5-elements | Shuktika (Jutti) | /products/shuktika-jutti |
| vastramay | Girls Maroon Cotton Embroidered Thigh Length Kurta And Dhoti Set | /products/girls-maroon-cotton-embroidered-thigh-length-with-dhoti-pant-vshisgdk275ma |
| fashor | Black & White Floral Print Cotton Kurta Set with Palazzo & Dupatta | /products/black-white-floral-print-cotton-kurta-set-with-palazzo-dupatta |
| ishhaara | Antique Jadau Kundan Jhumkas | /products/antique-jadau-kundan-jhumkas |
| globalrepublic | Off-White Crochet Lace Embellished Pullover | /products/off-white-crochet-lace-embellished-pullover-grww2617036wht |
| vastramay | Men's Red Cotton Jacquard Woven Design Round Neck Straight Kurta with White Soli | /products/mens-red-cotton-jacquard-woven-design-round-neck-straight-kurta-with-white-solid-pyjama-set-vasmk1536rdnpant003wh |
| vastramay | Men's Aqua Blue Silk Blend Kurta And Gold Dhoti Set | /products/mens-aqua-blue-and-gold-silk-blend-kurta-and-dhoti-set-1 |
| mortantra | White Color Gold Plated Jadau Kundan Earrings - TK-EAR54 | /products/white-color-gold-plated-jadau-kundan-earrings-tk-ear54 |
