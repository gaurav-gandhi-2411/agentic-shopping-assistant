// Real-photo check: screenshots of a frontend (deployed or local production build) fed REAL
// catalogue rows and REAL merchant photos, with the whole backend mocked. No LLM, no production
// API call: every cross-origin request is answered locally and the chat WebSocket is mocked.
//
//   node scripts/capture-real-photos.mjs <baseUrl> <outDir> <scenes.json> <imageCacheDir> <label>
//
// scenes.json = { grid, look, options, owned }: ItemSummary-shaped rows read READ-ONLY from the
// local catalogue.parquet (selection script lives outside the repo, in session scratch).
// Photo budget: each distinct image URL is downloaded exactly once into <imageCacheDir>, at most
// 1 request per second per host (sequential, 1.1 s apart); repeats are served from that cache.
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs"
import { createHash } from "node:crypto"
import path from "node:path"
import { chromium } from "@playwright/test"

const [baseUrl, outDir, scenesPath, cacheDir, label] = process.argv.slice(2)
if (!baseUrl || !outDir || !scenesPath || !cacheDir || !label)
  throw new Error("usage: <baseUrl> <outDir> <scenes.json> <imageCacheDir> <label>")
mkdirSync(outDir, { recursive: true })
mkdirSync(cacheDir, { recursive: true })
const scenes = JSON.parse(readFileSync(scenesPath, "utf8"))
const CORS = {
  "access-control-allow-origin": "*",
  "access-control-allow-headers": "*",
  "access-control-allow-methods": "GET,POST,OPTIONS",
}
const log = []

// ---- photo cache: one download per URL, 1 req/s per host ----
const allItems = [...scenes.grid, ...scenes.look, ...scenes.options, ...scenes.owned]
const urls = [...new Set(allItems.map((i) => i.image_url).filter(Boolean))]
const cacheFile = (u) => path.join(cacheDir, createHash("sha1").update(u).digest("hex") + ".bin")
const lastHit = new Map()
let downloads = 0
for (const u of urls) {
  const f = cacheFile(u)
  if (existsSync(f)) continue
  const host = new URL(u).host
  const wait = (lastHit.get(host) ?? 0) + 1100 - Date.now()
  if (wait > 0) await new Promise((r) => setTimeout(r, wait))
  lastHit.set(host, Date.now())
  const res = await fetch(u, { headers: { "user-agent": "Mozilla/5.0 (screenshot check)" } })
  downloads++
  if (!res.ok) throw new Error(`photo ${res.status}: ${u}`)
  const buf = Buffer.from(await res.arrayBuffer())
  writeFileSync(f, buf)
  writeFileSync(f + ".type", res.headers.get("content-type") ?? "image/jpeg")
}
log.push(`photos: ${urls.length} distinct URLs, ${downloads} downloaded this run`)

const photoOf = new Map(urls.map((u) => [u, u]))
const ANSWER = "Here is a look built around your pick, with a few options to compare."

async function mock(page) {
  let imgServed = 0
  await page.context().route("**/*", async (route) => {
    const req = route.request()
    const u = req.url()
    if (photoOf.has(u)) {
      imgServed++
      const f = cacheFile(u)
      return route.fulfill({
        status: 200,
        headers: { "access-control-allow-origin": "*", "content-type": readFileSync(f + ".type", "utf8") },
        body: readFileSync(f),
      })
    }
    const url = new URL(u)
    if (url.origin === new URL(baseUrl).origin || u.startsWith("data:") || u.startsWith("blob:")) return route.continue()
    // Everything else is a backend / third-party call: answer locally, never forward.
    if (req.method() === "OPTIONS") return route.fulfill({ status: 204, headers: CORS })
    const j = (b) => route.fulfill({ status: 200, headers: { ...CORS, "content-type": "application/json" }, body: JSON.stringify(b) })
    if (url.pathname === "/demo/session") return j({ session_token: "t", ws_ticket: "w", expires_in: 3600, brand: "unified" })
    if (url.pathname === "/auth/ws-ticket") return j({ ticket: "w" })
    if (url.pathname.startsWith("/brand")) return j({})
    log.push(`blocked ${req.method()} ${url.origin}${url.pathname}`)
    return route.fulfill({ status: 404, headers: CORS, body: "{}" })
  })
  await page.routeWebSocket(/\/chat\/stream/, (ws) => {
    ws.onMessage((raw) => {
      const f = JSON.parse(String(raw))
      if (f.type !== "user_message") return
      const send = (o) => ws.send(JSON.stringify(o))
      send({ type: "session", conversation_id: "c-real" })
      page.__reply(send)
    })
  })
  return () => imgServed
}

const done = (extra = {}) => ({
  type: "done",
  message_id: null,
  final_state: { filters: {}, out_of_catalogue: false, new_items_this_turn: true, response: ANSWER, ...extra },
})
const frames = (items, extra) => (send) => {
  send({ type: "items", items })
  send({ type: "token", text: ANSWER })
  send(done(extra))
}
const LOOK_EXTRA = (more) => ({
  look_id: "look-real",
  occasion: "sangeet",
  look_gender: "women",
  budget_total_inr: 3000,
  outfit_rationale: "Cotton anarkali with a crushed dupatta and tan loafers.",
  ...(more ? { more_options: scenes.options, more_options_budget_inr: 3000 } : {}),
})

const VPS = [
  ["390", { width: 390, height: 2100 }, 2],
  ["1280", { width: 1280, height: 1500 }, 1],
]
const browser = await chromium.launch()

async function scene(name, vpKey, vp, dsf, fn) {
  const ctx = await browser.newContext({ viewport: vp, deviceScaleFactor: dsf, colorScheme: "light", reducedMotion: "reduce", bypassCSP: true })
  const page = await ctx.newPage()
  const served = await mock(page)
  const file = path.join(outDir, `${label}-${name}-${vpKey}.png`)
  try {
    await fn(page, file)
    log.push(`ok   ${name} ${vpKey} (photo responses served from cache so far: ${served()})`)
  } catch (e) {
    log.push(`FAIL ${name} ${vpKey}: ${String(e).split("\n")[0]}`)
  }
  await ctx.close()
}
const ask = async (page, chip, reply) => {
  page.__reply = reply
  await page.goto(`${baseUrl}/`, { waitUntil: "networkidle" })
  await page.getByRole("button", { name: chip }).click()
}
const settle = async (page) => {
  await page.waitForLoadState("networkidle")
  await page.waitForTimeout(1200)
}

for (const [vpKey, vp, dsf] of VPS) {
  await scene("landing", vpKey, { ...vp, height: vpKey === "390" ? 844 : 800 }, dsf, async (page, file) => {
    page.__reply = () => {}
    await page.goto(`${baseUrl}/`, { waitUntil: "networkidle" })
    await page.screenshot({ path: file })
  })
  await scene("search-grid", vpKey, vp, dsf, async (page, file) => {
    await ask(page, "Haldi kurta set", frames(scenes.grid))
    await page.getByText(scenes.grid[0].prod_name).first().waitFor()
    await settle(page)
    await page.screenshot({ path: file })
    const card = page.locator('[data-gender]').first()
    await card.scrollIntoViewIfNeeded()
    await card.screenshot({ path: file.replace(".png", "-card.png") })
    const ctl = await page.evaluate(() =>
      [...document.querySelectorAll("button, a")]
        .filter((e) => /Style this|More like this|Buy at/.test(e.textContent ?? ""))
        .slice(0, 3)
        .map((e) => `${(e.textContent ?? "").trim()}: border ${getComputedStyle(e).borderTopColor} ${getComputedStyle(e).borderTopWidth}`),
    )
    log.push(`info controls ${vpKey}: ${ctl.join(" | ")}`)
  })
  await scene("look-more-options", vpKey, vp, dsf, async (page, file) => {
    await ask(page, "Sangeet outfit under ₹3,000", frames(scenes.look, LOOK_EXTRA(true)))
    await page.getByTestId("more-options-row").waitFor()
    await settle(page)
    await page.screenshot({ path: file })
  })
  await scene("owned-card", vpKey, vp, dsf, async (page, file) => {
    await ask(page, "Haldi kurta set", frames(scenes.owned, LOOK_EXTRA(false)))
    await page.getByText("Your kurta").first().waitFor()
    await settle(page)
    await page.screenshot({ path: file })
  })
}

// Iframe seam (task 6): the real /embed/snitch route inside a partner-style host page.
for (const [vpKey, vp, dsf] of VPS) {
  await scene("embed-iframe", vpKey, { ...vp, height: vpKey === "390" ? 900 : 820 }, dsf, async (page, file) => {
    page.__reply = frames(scenes.grid.slice(0, 2))
    await page.route(`${baseUrl}/host-page`, (route) =>
      route.fulfill({
        contentType: "text/html",
        body: `<html><body style="margin:0;background:#f5f5f5;font-family:sans-serif"><h2 style="padding:16px">Partner product page (host)</h2><p style="padding:0 16px;margin:0 0 8px;color:#555">The box below is an iframe loading ${baseUrl}/embed/snitch</p><iframe src="${baseUrl}/embed/snitch" style="width:${Math.min(vp.width - 16, 420)}px;height:700px;border:2px dashed #888;margin:0 8px"></iframe></body></html>`,
      }),
    )
    await page.goto(`${baseUrl}/host-page`, { waitUntil: "networkidle" })
    const fr = page.frameLocator("iframe")
    await fr.locator("textarea").waitFor()
    await fr.getByRole("button").filter({ hasText: /./ }).first().waitFor()
    // ask something via the iframe's own suggestion chip if present, else type
    await fr.locator("textarea").fill("Haldi kurta set")
    await fr.locator("textarea").press("Enter")
    await fr.getByText(scenes.grid[0].prod_name).first().waitFor({ timeout: 15000 })
    await settle(page)
    await page.screenshot({ path: file })
  })
}

await browser.close()
console.log(log.join("\n"))
