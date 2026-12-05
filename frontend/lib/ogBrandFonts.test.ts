import { readFileSync } from "node:fs"
import path from "node:path"
import { pathToFileURL } from "node:url"
import { describe, expect, it } from "vitest"
import { loadNotoOgFonts } from "./ogBrandFonts"

const OG_DIR = path.resolve(__dirname, "../app/fonts/og")

describe("self-hosted Noto Sans for the /look/[id] OG card", () => {
  it("ships static TrueType files (Satori cannot read woff2 or variable fonts), latin-subset sized", () => {
    for (const f of ["NotoSans-Regular.ttf", "NotoSans-SemiBold.ttf"]) {
      const buf = readFileSync(path.join(OG_DIR, f))
      expect(buf.readUInt32BE(0)).toBe(0x00010000) // sfnt version 1.0 = TrueType outlines
      expect(buf.length).toBeLessThan(40_000)
      // The static instance has no `fvar` table (a variable font would).
      expect(buf.includes(Buffer.from("fvar"))).toBe(false)
    }
  })

  it("degrades gracefully: unreadable font files yield no faces and never throw", async () => {
    const missing = pathToFileURL(path.join(OG_DIR, "does-not-exist.ttf"))
    await expect(loadNotoOgFonts([[400, missing], [600, missing]])).resolves.toEqual([])
  })

  it("the route no longer fetches fonts from Google", () => {
    const route = readFileSync(path.resolve(__dirname, "../app/look/[id]/opengraph-image.tsx"), "utf8")
    expect(route).not.toMatch(/fonts\.(googleapis|gstatic)\.com/)
  })
})
