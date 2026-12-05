// CI gate: WCAG AA for every declared token pair, light and dark. Prints the full table and
// exits 1 on any violation.  Run: node scripts/check-contrast.mjs  (also part of `npm test`).
import { readFileSync } from "node:fs"
import path from "node:path"
import { fileURLToPath } from "node:url"
import { evaluate, formatTable } from "./contrast.mjs"

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..")
const tokens = JSON.parse(readFileSync(path.join(root, "lib/brand-tokens.json"), "utf8"))
const rows = evaluate(tokens)
console.log(formatTable(rows))
const failed = rows.filter((r) => !r.pass)
const worst = (kind) =>
  Math.min(...rows.filter((r) => r.kind === kind).map((r) => r.ratio)).toFixed(2)
console.log(
  `\n${rows.length} pairs, ${failed.length} failing. Worst text ratio ${worst("text")} (need 4.5), ` +
    `worst UI/graphic ratio ${worst("ui")} (need 3.0).`,
)
if (failed.length) {
  console.error(`FAIL: ${failed.length} pair(s) below WCAG AA`)
  process.exit(1)
}
