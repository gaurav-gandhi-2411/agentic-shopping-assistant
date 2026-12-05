# Self-hosted fonts

Both families are licensed under the SIL Open Font License 1.1 (full texts alongside:
`OFL-Inter.txt`, `OFL-Fraunces.txt`), which permits bundling and redistribution.

| File | Family | Source | Subset |
|---|---|---|---|
| `inter-latin-wght-normal.woff2` | Inter (variable, wght 100-900) | `@fontsource-variable/inter` 5.3.0 | latin |
| `fraunces-latin-wght-normal.woff2` | Fraunces (variable, wght 100-900) | `@fontsource-variable/fraunces` 5.3.0 | latin |
| `og/Fraunces-400.ttf`, `og/Fraunces-600.ttf` | Fraunces, static wght 400 / 600 | derived from the woff2 above | Basic Latin (U+0020-007E) |

The two `og/` files exist only for the OG image routes (`lib/ogBrandFonts.ts`): Satori (next/og)
cannot read woff2 or variable fonts, so static TTF instances were cut from the committed variable
font with fontTools (`instancer` at wght=400/600, then `subset`). The OFL permits modified
versions; the Fraunces copyright line declares no Reserved Font Name.

Loaded in `app/layout.tsx` with `next/font/local`. To refresh: `npm install` the two packages in a
throwaway directory (not this project) and copy the matching `*-latin-wght-normal.woff2` files and
`LICENSE` files over these. No Devanagari or italic files are shipped because the UI renders
neither (italic was already synthesised by the browser before this change).
