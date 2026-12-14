/**
 * Self-hosted Fraunces for the Satori/next-og render trees (OG cards). Satori reads neither
 * woff2 nor variable fonts, so app/fonts/og/ holds static TTF instances (wght 400 and 600,
 * Basic Latin) derived from the committed variable woff2 with fontTools (OFL permits
 * modification; see app/fonts/LICENSES.md). Bundled via `new URL(..., import.meta.url)`, so
 * there is no network fetch at request time.
 */
export interface OgFont {
  name: string
  data: ArrayBuffer
  weight: 400 | 600
  style: "normal"
}

export interface NotoOgFont {
  name: "Noto Sans"
  data: ArrayBuffer
  weight: 400 | 600
  style: "normal"
}

/** Noto Sans file URLs, bundled via `new URL(..., import.meta.url)` (no request-time network). */
export const NOTO_OG_FONT_URLS: ReadonlyArray<readonly [400 | 600, URL]> = [
  [400, new URL("../app/fonts/og/NotoSans-Regular.ttf", import.meta.url)],
  [600, new URL("../app/fonts/og/NotoSans-SemiBold.ttf", import.meta.url)],
]

/**
 * Self-hosted Noto Sans (latin subset + the rupee sign, U+20B9) for product names and prices on
 * the /look/[id] card. Never throws: if a file cannot be read, the faces that did load are
 * returned (possibly none) and the route falls back to Satori's built-in sans-serif, so the
 * card still renders (the rupee sign then shows as a missing glyph, as it did before this font).
 * `sources` exists so a test can force the failure path.
 */
export async function loadNotoOgFonts(
  sources: ReadonlyArray<readonly [400 | 600, URL]> = NOTO_OG_FONT_URLS,
): Promise<NotoOgFont[]> {
  const faces: NotoOgFont[] = []
  for (const [weight, url] of sources) {
    try {
      const res = await fetch(url)
      if (!res.ok) continue
      faces.push({ name: "Noto Sans", data: await res.arrayBuffer(), weight, style: "normal" })
    } catch {
      // Missing/unreadable font file: degrade to the built-in font rather than fail the route.
    }
  }
  return faces
}

export async function loadFrauncesOgFonts(): Promise<OgFont[]> {
  const [regular, semibold] = await Promise.all([
    fetch(new URL("../app/fonts/og/Fraunces-400.ttf", import.meta.url)).then((r) => r.arrayBuffer()),
    fetch(new URL("../app/fonts/og/Fraunces-600.ttf", import.meta.url)).then((r) => r.arrayBuffer()),
  ])
  return [
    { name: "Fraunces", data: regular, weight: 400, style: "normal" },
    { name: "Fraunces", data: semibold, weight: 600, style: "normal" },
  ]
}
