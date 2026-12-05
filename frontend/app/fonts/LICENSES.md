# Self-hosted fonts

Both families are licensed under the SIL Open Font License 1.1 (full texts alongside:
`OFL-Inter.txt`, `OFL-Fraunces.txt`), which permits bundling and redistribution.

| File | Family | Source | Subset |
|---|---|---|---|
| `inter-latin-wght-normal.woff2` | Inter (variable, wght 100-900) | `@fontsource-variable/inter` 5.3.0 | latin |
| `fraunces-latin-wght-normal.woff2` | Fraunces (variable, wght 100-900) | `@fontsource-variable/fraunces` 5.3.0 | latin |

Loaded in `app/layout.tsx` with `next/font/local`. To refresh: `npm install` the two packages in a
throwaway directory (not this project) and copy the matching `*-latin-wght-normal.woff2` files and
`LICENSE` files over these. No Devanagari or italic files are shipped because the UI renders
neither (italic was already synthesised by the browser before this change).
