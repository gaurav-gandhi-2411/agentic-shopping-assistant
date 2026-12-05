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
