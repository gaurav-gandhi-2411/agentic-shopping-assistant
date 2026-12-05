import { execFileSync } from "node:child_process"
import { readFileSync, readdirSync, statSync } from "node:fs"
import path from "node:path"
import { describe, expect, it } from "vitest"
import tokens from "./brand-tokens.json"
import { NEED, PAIRS, evaluate, ratio, resolve } from "../scripts/contrast.mjs"

const ROOT = path.resolve(__dirname, "..")

describe("brand tokens: WCAG AA", () => {
  it("every declared pair passes in light and dark", () => {
    const rows = evaluate(tokens)
    expect(rows).toHaveLength(PAIRS.length * 2)
    const failing = rows.filter((r) => !r.pass).map((r) => `${r.mode} ${r.fg}/${r.bg} ${r.ratio.toFixed(2)}`)
    expect(failing).toEqual([])
  })

  it("matches the approved Direction A values", () => {
    expect(tokens.light["gold-mark"]).toBe("#8F6F2E")
    expect(tokens.light["gold-text"]).toBe("#7A5C1E")
    expect(tokens.light["muted-foreground"]).toBe("#665955")
    expect(tokens.light.border).toBe("#857870")
    expect(tokens.light.input).toBe("#857870")
    expect(tokens.light["owned-foreground"]).toBe(tokens.light.foreground) // ink text on Owned badge
  })

  it("detects a deliberately failing pair (negative test)", () => {
    const bad = { light: { a: "#B99A5F", b: "#FAF6F1" }, dark: { a: "#B99A5F", b: "#FAF6F1" } }
    const rows = evaluate(bad, [["text", "a", "b", "old champagne on cream"]])
    expect(rows.every((r) => !r.pass)).toBe(true)
    expect(rows[0].ratio).toBeCloseTo(2.49, 1) // the known pre-Direction-A failure
    expect(rows[0].need).toBe(NEED.text)
  })

  it("rejects a pair naming an undeclared token instead of silently passing", () => {
    expect(() => evaluate(tokens, [["text", "nope", "background", "typo"]])).toThrow(/undeclared/)
  })

  it("ratio is symmetric and 21:1 for black on white", () => {
    expect(ratio("#000000", "#FFFFFF")).toBeCloseTo(21, 5)
    expect(ratio("#FFFFFF", "#000000")).toBeCloseTo(21, 5)
  })

  it("hairline stays out of the checked set: decorative only", () => {
    expect(PAIRS.some(([, fg, bg]) => fg === "hairline" || bg === "hairline")).toBe(false)
  })
})

describe("brand tokens: single source", () => {
  it("generated CSS and SVG assets are up to date (npm run gen:brand)", () => {
    execFileSync(process.execPath, [path.join(ROOT, "scripts/brand-gen.mjs"), "--check"], {
      stdio: "pipe",
    })
  })

  it("no token hex is hand-typed in app/, components/ or lib/ source", () => {
    const hexes = new Set(
      [...Object.values(tokens.light), ...Object.values(tokens.dark)]
        .filter((v) => /^#[0-9A-F]{6}$/.test(v))
        .map((v) => v.toLowerCase()),
    )
    const skip = new Set(["node_modules", ".next", "fonts"])
    const offenders: string[] = []
    const walk = (dir: string): void => {
      for (const name of readdirSync(dir)) {
        if (skip.has(name)) continue
        const full = path.join(dir, name)
        if (statSync(full).isDirectory()) walk(full)
        else if (/\.(tsx?|css)$/.test(name) && !name.endsWith(".test.ts") && !name.endsWith(".generated.css")) {
          const text = readFileSync(full, "utf8").toLowerCase()
          for (const h of hexes) if (text.includes(h)) offenders.push(`${path.relative(ROOT, full)} has ${h}`)
        }
      }
    }
    for (const d of ["app", "components", "lib"]) walk(path.join(ROOT, d))
    expect(offenders).toEqual([])
  })

  it("light only at launch: no prefers-color-scheme block, :root carries the light tokens", () => {
    const css = readFileSync(path.join(ROOT, "app/tokens.generated.css"), "utf8")
    expect(css).not.toMatch(/prefers-color-scheme/)
    const rootBlock = /:root\s*\{([^}]*)\}/.exec(css)?.[1] ?? ""
    expect(rootBlock).toContain("color-scheme: light")
    expect(rootBlock).toContain(`/* ${tokens.light.background} */`)
    expect(rootBlock).not.toContain(`/* ${tokens.dark.background} */`)
    // dark exists, but only behind an explicit .dark ancestor
    const darkBlock = /\.dark\s*\{([^}]*)\}/.exec(css)?.[1] ?? ""
    expect(darkBlock).toContain(`/* ${tokens.dark.background} */`)
  })

  it("composites alpha washes the way Tailwind renders them", () => {
    expect(resolve({ a: "#000000", b: "#FFFFFF" }, "a/50@b")).toBe("#808080")
    expect(resolve({ a: "#000000" }, "a/50@missing")).toBeUndefined()
  })

  it("fonts are self-hosted: no next/font/google import", () => {
    const layout = readFileSync(path.join(ROOT, "app/layout.tsx"), "utf8")
    expect(layout).not.toMatch(/from "next\/font\/google"/)
    expect(layout).toMatch(/from "next\/font\/local"/)
  })
})
