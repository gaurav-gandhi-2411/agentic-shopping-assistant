// Capture PR screenshots (landing, chat with product cards, pdp-demo) at 390 and 1280 px,
// light and dark, against an already-running production build. Backend fully stubbed
// (same approach as e2e/landing.spec.ts): no API, LLM or production call.
//
//   node scripts/capture-screenshots.mjs <baseUrl> <outDir> <label>
import { mkdirSync } from "node:fs"
import path from "node:path"
import { chromium } from "@playwright/test"

const [baseUrl, outDir, label] = process.argv.slice(2)
if (!baseUrl || !outDir || !label) throw new Error("usage: <baseUrl> <outDir> <label>")
mkdirSync(outDir, { recursive: true })

const API = "http://127.0.0.1:8099"
const CORS = {
  "access-control-allow-origin": "*",
  "access-control-allow-headers": "*",
  "access-control-allow-methods": "GET,POST,OPTIONS",
}
const ANSWER = "For a daytime haldi, this yellow kurta set stays breathable and photographs well."
const mkItem = (i, name, price) => ({
  article_id: `shot-${i}`,
  prod_name: name,
  display_name: name,
  colour: "Yellow",
  product_type: "Kurta Set",
  department: "Ethnic",
  image_url: null,
  detail_desc: null,
  score: 0.9,
  price_inr: price,
  store: "teststore",
  store_display: "Test Store",
  pdp_url: "https://example.test/p/1",
  gender: "women",
})
const ITEMS = [
  mkItem(1, "Mustard chikankari kurta set", 4299),
  mkItem(2, "Marigold silk anarkali", 6499),
  mkItem(3, "Ivory gota-patti kurta set", 3799),
]

async function stub(page) {
  await page.route(`${API}/**`, async (route) => {
    const req = route.request()
    const p = new URL(req.url()).pathname
    if (req.method() === "OPTIONS") return route.fulfill({ status: 204, headers: CORS })
    const json = (b) =>
      route.fulfill({
        status: 200,
        headers: { ...CORS, "content-type": "application/json" },
        body: JSON.stringify(b),
      })
    if (p === "/demo/session")
      return json({ session_token: "t", ws_ticket: "w", expires_in: 3600, brand: "unified" })
    if (p === "/auth/ws-ticket") return json({ ticket: "w" })
    return route.fulfill({ status: 404, headers: CORS, body: "{}" })
  })
  await page.routeWebSocket(/\/chat\/stream/, (ws) => {
    ws.onMessage((raw) => {
      const f = JSON.parse(String(raw))
      if (f.type !== "user_message") return
      ws.send(JSON.stringify({ type: "session", conversation_id: "c-shot" }))
      ws.send(JSON.stringify({ type: "items", items: ITEMS }))
      ws.send(JSON.stringify({ type: "token", text: ANSWER }))
      ws.send(
        JSON.stringify({
          type: "done",
          message_id: null,
          final_state: {
            filters: {},
            out_of_catalogue: false,
            new_items_this_turn: true,
            response: ANSWER,
          },
        }),
      )
    })
  })
}

const browser = await chromium.launch()
for (const scheme of ["light", "dark"]) {
  for (const [vp, width, height] of [
    ["390", 390, 844],
    ["1280", 1280, 800],
  ]) {
    const ctx = await browser.newContext({
      viewport: { width, height },
      deviceScaleFactor: 1,
      colorScheme: scheme,
      reducedMotion: "reduce",
    })
    const page = await ctx.newPage()
    await stub(page)
    const name = (s) => path.join(outDir, `${label}-${s}-${vp}-${scheme}.png`)
    await page.goto(`${baseUrl}/`, { waitUntil: "networkidle" })
    await page.screenshot({ path: name("landing") })
    await page.getByRole("button", { name: "Haldi kurta set" }).click()
    await page.getByText("Mustard chikankari kurta set").first().waitFor()
    await page.waitForTimeout(500)
    await page.screenshot({ path: name("chat") })
    await page.goto(`${baseUrl}/pdp-demo`, { waitUntil: "networkidle" })
    await page.screenshot({ path: name("pdp-demo") })
    await ctx.close()
  }
}
await browser.close()
console.log("done")
