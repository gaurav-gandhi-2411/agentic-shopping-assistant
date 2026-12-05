// WCAG 2.x contrast for the brand tokens. Pure functions; the CLI is check-contrast.mjs and
// the vitest suite (lib/brandTokens.test.ts) imports this too, including a negative test.

/** Thresholds: AA normal text and AA non-text (UI components, graphics). */
export const NEED = { text: 4.5, ui: 3.0 }

/**
 * Every declared foreground/background pair. [kind, foreground token, background token, where].
 * kind "text" -> 4.5:1; kind "ui" -> 3:1 (control borders, focus ring, icons, the gold mark).
 * `hairline` is deliberately absent: it is decorative-only and exempt (WCAG 1.4.11 does not
 * apply to purely decorative dividers); it must never be used to identify a control.
 */
export const PAIRS = [
  ["text", "foreground", "background", "body text"],
  ["text", "foreground", "card", "text on card"],
  ["text", "foreground", "muted", "assistant bubble"],
  ["text", "foreground", "secondary", "secondary chrome"],
  ["text", "foreground", "accent", "hover wash"],
  ["text", "muted-foreground", "background", "secondary text"],
  ["text", "muted-foreground", "card", "secondary text on card"],
  ["text", "muted-foreground", "muted", "secondary text in bubble"],
  ["text", "muted-foreground", "secondary", "secondary text on secondary"],
  ["text", "primary", "background", "link / primary text"],
  ["text", "primary", "muted", "primary text on wash"],
  ["text", "primary-foreground", "primary", "button label"],
  ["text", "primary-foreground", "primary-hover", "button label (hover)"],
  ["text", "gold-text", "background", "gold text (wordmark, link)"],
  ["text", "gold-text", "card", "gold text on card"],
  ["text", "gold-text", "muted", "gold text on wash"],
  ["text", "owned-foreground", "owned", "Owned badge (ink on fill)"],
  ["text", "destructive", "background", "error text"],
  ["text", "destructive", "destructive-wash", "error text on wash"],
  ["text", "destructive-foreground", "destructive", "destructive button label"],
  ["ui", "gold-mark", "background", "logo mark / owned-card border"],
  ["ui", "gold-mark", "card", "gold mark on card"],
  ["ui", "border", "background", "control / chip border"],
  ["ui", "border", "card", "border on card"],
  ["ui", "input", "background", "input border"],
  ["ui", "ring", "background", "focus ring"],
  ["ui", "primary", "background", "primary graphic"],
  // Design-review additions (PR #160): every surface a control or accent can sit on.
  ["ui", "border", "muted", "border on bubble wash"],
  ["ui", "border", "secondary", "border on secondary chrome"],
  ["ui", "input", "card", "input border on card"],
  ["ui", "ring", "card", "focus ring on card"],
  ["ui", "ring", "muted", "focus ring on wash"],
  ["ui", "gold-mark", "muted", "gold mark on wash"],
  ["ui", "gold-mark", "gold-mark/15@background", "owned-card border on its own wash"],
  ["text", "gold-text", "gold-mark/15@background", "Partner-look badge on cream"],
  ["text", "gold-text", "gold-mark/15@card", "Partner-look badge on card"],
  ["text", "gold-text", "gold-mark/10@card", "owned link hover wash"],
  // Slot label chip (bg-background/90) now sits on the photo itself: worst case is a near-black
  // photo under the 90% wash (ink stands in for black).
  ["text", "foreground", "background/90@foreground", "slot label chip over a dark photo"],
  ["text", "destructive", "card", "error text on white card"],
  ["text", "destructive", "muted", "error text on wash"],
  ["text", "destructive", "destructive/10@background", "error text on embed notice"],
]

/** "#RRGGBB" -> relative luminance (WCAG 2.x). */
export function luminance(hex) {
  const [r, g, b] = [1, 3, 5].map((i) => {
    const c = parseInt(hex.slice(i, i + 2), 16) / 255
    return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4
  })
  return 0.2126 * r + 0.7152 * g + 0.0722 * b
}

/** Contrast ratio (>= 1) between two hex colours. */
export function ratio(fg, bg) {
  const [hi, lo] = [luminance(fg), luminance(bg)].sort((a, b) => b - a)
  return (hi + 0.05) / (lo + 0.05)
}

/**
 * Resolve a spec to hex. "token" -> its hex; "token/15@base" -> `token` at 15% alpha composited
 * over `base` (how bg-gold-mark/15 or bg-destructive/10 actually render). Undeclared -> undefined.
 */
export function resolve(palette, spec) {
  const m = /^([\w-]+)\/(\d+)@([\w-]+)$/.exec(spec)
  if (!m) return palette[spec]
  const [, top, pct, base] = m
  if (!palette[top] || !palette[base]) return undefined
  const a = Number(pct) / 100
  const ch = (hex, i) => parseInt(hex.slice(i, i + 2), 16)
  const mix = [1, 3, 5].map((i) => Math.round(ch(palette[top], i) * a + ch(palette[base], i) * (1 - a)))
  return `#${mix.map((v) => v.toString(16).padStart(2, "0")).join("").toUpperCase()}`
}

/**
 * Evaluate PAIRS for each mode of `tokens` ({light, dark}). Returns one row per pair per mode:
 * {mode, kind, fg, bg, fgHex, bgHex, where, ratio, need, pass}. Throws if a pair names an
 * undeclared token (a typo must not silently pass).
 */
export function evaluate(tokens, pairs = PAIRS) {
  const rows = []
  for (const mode of ["light", "dark"]) {
    for (const [kind, fg, bg, where] of pairs) {
      const fgHex = resolve(tokens[mode], fg)
      const bgHex = resolve(tokens[mode], bg)
      if (!fgHex || !bgHex) throw new Error(`undeclared token in pair ${fg} on ${bg} (${mode})`)
      const r = ratio(fgHex, bgHex)
      const need = NEED[kind]
      rows.push({ mode, kind, fg, bg, fgHex, bgHex, where, ratio: r, need, pass: r >= need })
    }
  }
  return rows
}

/** Fixed-width table of rows, failures flagged. */
export function formatTable(rows) {
  const pad = (s, n) => String(s).padEnd(n)
  const out = [
    `${pad("mode", 6)}${pad("need", 5)}${pad("ratio", 8)}${pad("result", 7)}${pad("fg on bg", 62)}where`,
  ]
  for (const r of rows) {
    out.push(
      `${pad(r.mode, 6)}${pad(r.need, 5)}${pad(r.ratio.toFixed(2), 8)}${pad(r.pass ? "PASS" : "FAIL", 7)}` +
        `${pad(`${r.fg} ${r.fgHex} on ${r.bg} ${r.bgHex}`, 62)}${r.where}`,
    )
  }
  return out.join("\n")
}
