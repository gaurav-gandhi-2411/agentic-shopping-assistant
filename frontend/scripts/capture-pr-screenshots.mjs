// Full LIGHT-mode screenshot set for the brand PR (390 and 1280 px), against a running
// production build whose NEXT_PUBLIC_BACKEND_URL is http://127.0.0.1:8099 and
// NEXT_PUBLIC_SUPABASE_URL is http://127.0.0.1:54321 (the CI/e2e stub origins).
//
// Offline and hermetic: this script starts its own stub servers on those two ports (no real
// API, LLM, Supabase or network), mocks the chat WebSocket like e2e/*.spec.ts, and serves
// SYNTHETIC garment illustrations as product photos (no licensed catalogue imagery is used).
//
//   node scripts/capture-pr-screenshots.mjs <baseUrl> <outDir> <label>
import { createServer } from "node:http"
import { mkdirSync, writeFileSync } from "node:fs"
import path from "node:path"
import { chromium } from "@playwright/test"

const [baseUrl, outDir, label] = process.argv.slice(2)
if (!baseUrl || !outDir || !label) throw new Error("usage: <baseUrl> <outDir> <label>")
mkdirSync(outDir, { recursive: true })

const API = "http://127.0.0.1:8099"
const SUPA = "http://127.0.0.1:54321"
const CORS = {
  "access-control-allow-origin": "*",
  "access-control-allow-headers": "*",
  "access-control-allow-methods": "GET,POST,OPTIONS",
}

// ---------- synthetic product photos (SVG kurta on a studio backdrop, rendered once) ----------
const GARMENTS = [
  ["mustard", "#D9A93A", "#F3E6C4"],
  ["marigold", "#E8892B", "#F6E2C8"],
  ["ivory", "#EFE6D2", "#DAD0BB"],
  ["plum", "#7A4A63", "#E7DAE0"],
  ["sage", "#7C9082", "#DCE5DD"],
  ["rose", "#C97B84", "#F3DDDF"],
]
const garmentSvg = (fill, bg) => `<svg xmlns="http://www.w3.org/2000/svg" width="400" height="500" viewBox="0 0 400 500">
<defs><linearGradient id="g" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${bg}"/><stop offset="1" stop-color="#ffffff"/></linearGradient>
<pattern id="p" width="14" height="14" patternUnits="userSpaceOnUse"><circle cx="7" cy="7" r="1.6" fill="#ffffff" fill-opacity=".35"/></pattern></defs>
<rect width="400" height="500" fill="url(#g)"/>
<path d="M150 70 L120 90 L70 190 L105 210 L135 160 L132 440 L268 440 L265 160 L295 210 L330 190 L280 90 L250 70 Q200 120 150 70 Z" fill="${fill}"/>
<path d="M150 70 L120 90 L70 190 L105 210 L135 160 L132 440 L268 440 L265 160 L295 210 L330 190 L280 90 L250 70 Q200 120 150 70 Z" fill="url(#p)"/>
<path d="M150 70 Q200 120 250 70" fill="none" stroke="#00000030" stroke-width="3"/>
<line x1="200" y1="112" x2="200" y2="250" stroke="#00000022" stroke-width="2"/>
<rect x="132" y="430" width="136" height="10" fill="#00000018"/></svg>`

async function makeImages(browser) {
  const page = await browser.newPage({ viewport: { width: 400, height: 500 } })
  const out = {}
  for (const [name, fill, bg] of GARMENTS) {
    await page.setContent(`<body style="margin:0">${garmentSvg(fill, bg)}</body>`)
    out[name] = await page.screenshot({ type: "jpeg", quality: 85 })
  }
  await page.close()
  return out
}

// ---------- stub servers ----------
function startStubs(images, userJson) {
  const look = {
    id: "demo-look",
    occasion: "haldi",
    snapshot: {
      occasion: "haldi",
      items: [
        { ...item("m1", "Mustard chikankari kurta set", 4299, "mustard"), slot_role: "seed" },
        item("m2", "Ivory gota-patti dupatta", 1299, "ivory"),
      ],
    },
  }
  const api = createServer((req, res) => {
    const url = new URL(req.url, API)
    const send = (code, body, type = "application/json") => {
      res.writeHead(code, { ...CORS, "content-type": type })
      res.end(typeof body === "string" || Buffer.isBuffer(body) ? body : JSON.stringify(body))
    }
    if (req.method === "OPTIONS") return send(204, "")
    if (url.pathname.startsWith("/img/")) {
      const buf = images[url.pathname.slice(5).replace(".jpg", "")]
      return buf ? send(200, buf, "image/jpeg") : send(404, "{}")
    }
    if (url.pathname === "/demo/session")
      return send(200, { session_token: "t", ws_ticket: "w", expires_in: 3600, brand: "unified" })
    if (url.pathname === "/auth/ws-ticket") return send(200, { ticket: "w" })
    if (url.pathname === "/looks/demo-look") return send(200, look)
    if (url.pathname === "/dashboard")
      return send(200, {
        looks_shown: 128,
        add_the_look_rate: 0.42,
        add_single_rate: 0.18,
        basket_size: { look_avg_inr: 5230, single_avg_inr: 2890, delta_inr: 2340, caveat: "Demo data" },
        top_pairings: [
          { anchor_category: "kurta", fill_category: "dupatta", occasion: "haldi", add_the_look: 31, total_signals: 52 },
          { anchor_category: "kurta", fill_category: "footwear", occasion: "sangeet", add_the_look: 24, total_signals: 47 },
        ],
        by_occasion: [{ occasion: "haldi", looks_shown: 60, add_the_look_rate: 0.45, basket_delta_inr: 2100 }],
        by_brand: [{ brand: "unified", looks_shown: 128, add_the_look_rate: 0.42, basket_delta_inr: 2340 }],
      })
    return send(404, "{}")
  })
  const supa = createServer((req, res) => {
    const url = new URL(req.url, SUPA)
    res.writeHead(200, { ...CORS, "content-type": "application/json" })
    res.end(url.pathname === "/auth/v1/user" ? JSON.stringify(userJson) : "{}")
  })
  return new Promise((resolve) => api.listen(8099, "127.0.0.1", () => supa.listen(54321, "127.0.0.1", () => resolve([api, supa]))))
}

const imgUrl = (n) => `${API}/img/${n}.jpg`
function item(id, name, price, img, extra = {}) {
  return {
    article_id: id,
    prod_name: name,
    display_name: name,
    colour: "Yellow",
    product_type: "Kurta Set",
    department: "Ethnic",
    image_url: imgUrl(img),
    detail_desc: null,
    score: 0.9,
    price_inr: price,
    store: "teststore",
    store_display: "Test Store",
    pdp_url: "https://example.test/p/1",
    gender: "women",
    ...extra,
  }
}

const ANSWER = "For a daytime haldi, this yellow kurta set stays breathable and photographs well."
const GRID = [
  item("g1", "Mustard chikankari kurta set", 4299, "mustard"),
  item("g2", "Marigold silk anarkali", 6499, "marigold"),
  item("g3", "Ivory gota-patti kurta set", 3799, "ivory"),
  item("g4", "Plum velvet sharara set", 7999, "plum"),
  item("g5", "Sage cotton straight kurta", 2199, "sage"),
  item("g6", "Rose organza lehenga set", 11999, "rose"),
]
const OWNED_LOOK = [
  item("o1", "Your mustard kurta", 0, "mustard", { slot_role: "seed", is_owned: true, price_inr: null }),
  item("o2", "Ivory gota-patti dupatta", 1299, "ivory", { slot_role: "complement", outfit_slot: "dupatta" }),
  item("o3", "Zari jutti (gold)", 1300, "marigold", { slot_role: "complement", outfit_slot: "footwear" }),
]
const PARTNER_LOOK = [
  item("p1", "Ivory sherwani set", 8999, "ivory", { gender: "men", slot_role: "seed" }),
  item("p2", "Mustard stole", 1499, "mustard", { gender: "men", slot_role: "complement", outfit_slot: "stole" }),
  item("p3", "Tan leather mojari", 2199, "marigold", { gender: "men", slot_role: "complement", outfit_slot: "footwear" }),
]

/** Mock the chat WebSocket. `reply(send)` writes the frames for one user turn. */
async function stubChat(page, reply) {
  await page.routeWebSocket(/\/chat\/stream/, (ws) => {
    ws.onMessage((raw) => {
      const f = JSON.parse(String(raw))
      if (f.type !== "user_message") return
      const send = (o) => ws.send(JSON.stringify(o))
      send({ type: "session", conversation_id: "c-shot" })
      reply(send)
    })
  })
}
const done = (extra = {}) => ({
  type: "done",
  message_id: null,
  final_state: { filters: {}, out_of_catalogue: false, new_items_this_turn: true, response: ANSWER, ...extra },
})
const answerFrames = (items, extra) => (send) => {
  send({ type: "items", items })
  send({ type: "token", text: ANSWER })
  send(done(extra))
}

const VPS = [
  ["390", { width: 390, height: 844 }],
  ["1280", { width: 1280, height: 800 }],
]

const browser = await chromium.launch()
const images = await makeImages(browser)
const user = { id: "u1", aud: "authenticated", role: "authenticated", email: "stylist@example.test" }
const servers = await startStubs(images, user)
const log = []

async function scene(name, vpKey, vp, fn, ctxOpts = {}) {
  if (process.env.ONLY && !process.env.ONLY.split(",").includes(name)) return
  const ctx = await browser.newContext({
    viewport: vp,
    deviceScaleFactor: 1,
    colorScheme: "light",
    reducedMotion: "reduce",
    ...ctxOpts,
  })
  const page = await ctx.newPage()
  const file = path.join(outDir, `${label}-${name}-${vpKey}.png`)
  try {
    await fn(page, file)
    log.push(`ok   ${name} ${vpKey}`)
  } catch (e) {
    log.push(`FAIL ${name} ${vpKey}: ${String(e).split("\n")[0]}`)
  }
  await ctx.close()
}
const askChip = async (page, name = "Haldi kurta set") => {
  await page.goto(`${baseUrl}/`, { waitUntil: "networkidle" })
  await page.getByRole("button", { name }).click()
}

for (const [vpKey, vp] of VPS) {
  await scene("landing", vpKey, vp, async (page, file) => {
    await page.goto(`${baseUrl}/`, { waitUntil: "networkidle" })
    await page.screenshot({ path: file })
  })
  await scene("landing-dark-os", vpKey, vp, async (page, file) => {
    await page.goto(`${baseUrl}/`, { waitUntil: "networkidle" })
    const bg = await page.evaluate(() => getComputedStyle(document.body).backgroundColor)
    log.push(`info landing under emulated dark OS: body bg ${bg}`)
    await page.screenshot({ path: file })
  }, { colorScheme: "dark", bypassCSP: true })
  await scene("embed-dark-os", vpKey, vp, async (page, file) => {
    await page.route(`${baseUrl}/host-page`, (route) =>
      route.fulfill({
        contentType: "text/html",
        body: `<html><body style="margin:0;background:#f5f5f5;font-family:sans-serif"><h2 style="padding:16px">Partner product page</h2><iframe src="${baseUrl}/embed/snitch" style="width:${Math.min(vp.width - 16, 420)}px;height:640px;border:1px solid #ccc;margin:0 8px"></iframe></body></html>`,
      }),
    )
    await stubChat(page, answerFrames(GRID.slice(0, 2)))
    await page.goto(`${baseUrl}/host-page`, { waitUntil: "networkidle" })
    await page.waitForTimeout(800)
    await page.screenshot({ path: file })
  }, { colorScheme: "dark", bypassCSP: true })
  await scene("embed", vpKey, vp, async (page, file) => {
    await page.route(`${baseUrl}/host-page`, (route) =>
      route.fulfill({
        contentType: "text/html",
        body: `<html><body style="margin:0;background:#f5f5f5;font-family:sans-serif"><h2 style="padding:16px">Partner product page</h2><iframe src="${baseUrl}/embed/snitch" style="width:${Math.min(vp.width - 16, 420)}px;height:640px;border:1px solid #ccc;margin:0 8px"></iframe></body></html>`,
      }),
    )
    await page.goto(`${baseUrl}/host-page`, { waitUntil: "networkidle" })
    await page.waitForTimeout(800)
    await page.screenshot({ path: file })
  }, { bypassCSP: true })
  await scene("waking-skeleton", vpKey, vp, async (page, file) => {
    await page.route(`${API}/demo/session`, async (route) => {
      await new Promise((r) => setTimeout(r, 9000))
      await route.fulfill({
        status: 200,
        headers: { ...CORS, "content-type": "application/json" },
        body: JSON.stringify({ session_token: "t", ws_ticket: "w", expires_in: 3600, brand: "unified" }),
      })
    })
    await askChip(page)
    await page.getByTestId("waking-skeleton").waitFor({ timeout: 8000 })
    await page.screenshot({ path: file })
  })
  await scene("notice-rate-limited", vpKey, vp, async (page, file) => {
    await stubChat(page, (send) =>
      send({ type: "error", code: "rate_limited", message: "Rate limit exceeded. Retry in 720s" }),
    )
    await askChip(page)
    await page.locator('[role="alert"][data-notice="rate_limited"]').waitFor()
    await page.screenshot({ path: file })
  })
  await scene("notice-busy", vpKey, vp, async (page, file) => {
    await stubChat(page, (send) => {
      send({ type: "token", text: "I'm getting a lot of requests right now. Please try again in a moment." })
      send(done({ response: "I'm getting a lot of requests right now. Please try again in a moment." }))
    })
    await askChip(page)
    await page.locator('[role="alert"][data-notice="busy"]').waitFor()
    await page.screenshot({ path: file })
  })
  await scene("notice-session-error", vpKey, vp, async (page, file) => {
    await page.route(`${API}/demo/session`, (route) =>
      route.fulfill({ status: 500, headers: CORS, body: "{}" }),
    )
    await page.goto(`${baseUrl}/`, { waitUntil: "networkidle" })
    await page.locator('[role="alert"][data-notice="session_error"]').waitFor({ timeout: 15000 })
    await page.screenshot({ path: file })
  })
  await scene("chat-grid-photos", vpKey, vp, async (page, file) => {
    await stubChat(page, answerFrames(GRID))
    await askChip(page)
    await page.getByText("Mustard chikankari kurta set").first().waitFor()
    await page.waitForTimeout(800)
    await page.screenshot({ path: file })
  })
  await scene("outfit-owned-seed", vpKey, vp, async (page, file) => {
    await stubChat(
      page,
      answerFrames(OWNED_LOOK, {
        look_id: "look-1",
        occasion: "haldi",
        look_gender: "women",
        budget_total_inr: 2599,
        outfit_rationale: "Your mustard kurta with an ivory dupatta and gold juttis.",
      }),
    )
    await askChip(page)
    await page.getByText("Your mustard kurta").first().waitFor()
    await page.locator('.border-gold-mark, [class*="border-[#E8A33D]"]').first().scrollIntoViewIfNeeded()
    await page.waitForTimeout(800)
    await page.screenshot({ path: file, fullPage: false })
  })
  await scene("outfit-partner-look", vpKey, vp, async (page, file) => {
    await stubChat(
      page,
      answerFrames(PARTNER_LOOK, {
        look_id: "look-2",
        occasion: "sangeet",
        look_gender: "men",
        look_role: "partner",
        look_title: "Your partner's look",
        coordinated_with: "Ivory and mustard to match the lehenga.",
        outfit_rationale: "Ivory sherwani with a mustard stole.",
      }),
    )
    await askChip(page)
    await page.getByText("Partner look").first().waitFor()
    await page.getByText("Partner look").first().scrollIntoViewIfNeeded()
    await page.waitForTimeout(800)
    await page.screenshot({ path: file })
  })
  await scene("saved-looks-empty", vpKey, vp, async (page, file) => {
    await page.goto(`${baseUrl}/saved-looks`, { waitUntil: "networkidle" })
    await page.screenshot({ path: file })
  })
  await scene("saved-looks-populated", vpKey, vp, async (page, file) => {
    const entries = [
      ["a1", "haldi", 3, "mustard"],
      ["a2", "sangeet", 4, "plum"],
      ["a3", "mehendi", 2, "sage"],
      ["a4", "wedding_guest", 5, "rose"],
    ].map(([id, occasion, itemCount, img]) => ({
      id,
      url: `${baseUrl}/look/${id}`,
      savedAt: "2026-12-01T10:00:00Z",
      occasion,
      itemCount,
      thumbnailUrl: imgUrl(img),
    }))
    await page.addInitScript((v) => localStorage.setItem("asa_saved_looks", v), JSON.stringify(entries))
    await page.goto(`${baseUrl}/saved-looks`, { waitUntil: "networkidle" })
    await page.waitForTimeout(800)
    await page.screenshot({ path: file })
  })
  await scene("login-idle", vpKey, vp, async (page, file) => {
    await page.goto(`${baseUrl}/login`, { waitUntil: "networkidle" })
    await page.screenshot({ path: file })
  })
  await scene("login-error", vpKey, vp, async (page, file) => {
    await page.goto(`${baseUrl}/login?error=auth_error`, { waitUntil: "networkidle" })
    await page.screenshot({ path: file })
  })
  await scene("look-page", vpKey, vp, async (page, file) => {
    await page.goto(`${baseUrl}/look/demo-look`, { waitUntil: "networkidle" })
    await page.waitForTimeout(500)
    await page.screenshot({ path: file })
  })
  await scene("pdp-demo", vpKey, vp, async (page, file) => {
    await page.goto(`${baseUrl}/pdp-demo`, { waitUntil: "networkidle" })
    await page.screenshot({ path: file })
  })
  await scene("dashboard", vpKey, vp, async (page, file) => {
    // Middleware calls the stub Supabase /auth/v1/user server-side; the cookie carries a fake
    // (unsigned, never validated client-side) session so the user resolves as signed in.
    const session = {
      access_token: "e2e.fake.jwt",
      refresh_token: "r",
      token_type: "bearer",
      expires_in: 3600,
      expires_at: Math.floor(Date.now() / 1000) + 3600,
      user,
    }
    await page.context().addCookies([
      { name: "sb-127-auth-token", value: JSON.stringify(session), url: baseUrl },
    ])
    await page.goto(`${baseUrl}/dashboard`, { waitUntil: "networkidle" })
    if (!page.url().includes("/dashboard")) throw new Error(`redirected to ${page.url()}`)
    await page.waitForTimeout(800)
    await page.screenshot({ path: file })
  })
  // keyboard focus rings: Tab until the wanted control is focused (real :focus-visible)
  // Clipped close-up of the focused control (padding shows the ring and its offset).
  const focusZoom = async (page, file) => {
    const r = await page.evaluate(() => {
      const e = document.activeElement
      const b = e.getBoundingClientRect()
      const cs = getComputedStyle(e)
      return { x: b.x, y: b.y, w: b.width, h: b.height, ring: cs.boxShadow, outline: cs.outline }
    })
    log.push(`info focus ring ${path.basename(file)}: ${r.ring.slice(0, 90)} | outline ${r.outline}`)
    const pad = 14
    await page.screenshot({
      path: file.replace(".png", "-zoom.png"),
      clip: { x: Math.max(0, r.x - pad), y: Math.max(0, r.y - pad), width: r.w + 2 * pad, height: r.h + 2 * pad },
    })
  }
  const tabTo = async (page, pred, max = 30) => {
    for (let i = 0; i < max; i++) {
      await page.keyboard.press("Tab")
      if (await page.evaluate(pred)) return
    }
    throw new Error("control not reached by keyboard")
  }
  await scene("focus-chip", vpKey, vp, async (page, file) => {
    await page.goto(`${baseUrl}/`, { waitUntil: "networkidle" })
    await tabTo(page, () => document.activeElement?.textContent?.includes("Sangeet outfit"))
    await focusZoom(page, file)
    await page.screenshot({ path: file })
  })
  await scene("focus-input", vpKey, vp, async (page, file) => {
    await page.goto(`${baseUrl}/`, { waitUntil: "networkidle" })
    await tabTo(page, () => document.activeElement?.tagName === "TEXTAREA")
    await focusZoom(page, file)
    await page.screenshot({ path: file })
  })
  await scene("focus-buy-button", vpKey, vp, async (page, file) => {
    await stubChat(page, answerFrames(GRID.slice(0, 3)))
    await askChip(page)
    await page.getByText("Mustard chikankari kurta set").first().waitFor()
    await page.evaluate(() => (document.activeElement instanceof HTMLElement ? document.activeElement.blur() : null))
    await tabTo(page, () => document.activeElement?.tagName === "A" && /Buy at/.test(document.activeElement.textContent ?? ""), 60)
    await focusZoom(page, file)
    await page.waitForTimeout(300)
    await page.screenshot({ path: file })
  })
  // touch-target measurement (spec note): heights of the chat-card chip buttons
  if (vpKey === "390") {
    await scene("measure-touch-targets", vpKey, vp, async (page) => {
      await stubChat(page, answerFrames(GRID.slice(0, 3)))
      await askChip(page)
      await page.getByText("Mustard chikankari kurta set").first().waitFor()
      const hs = await page.evaluate(() =>
        [...document.querySelectorAll("button, a")]
          .filter((e) => /Style this|More like this|Buy at/.test(e.textContent ?? ""))
          .map((e) => `${(e.textContent ?? "").trim()}: ${Math.round(e.getBoundingClientRect().height)}px`),
      )
      log.push(`info touch targets @390: ${[...new Set(hs)].join("; ")}`)
    })
  }
}

// OG cards + favicons
{
  const ctx = await browser.newContext({ viewport: { width: 1200, height: 630 } })
  const page = await ctx.newPage()
  for (const [name, route] of [["og-default", "/opengraph-image"], ["og-look", "/look/demo-look/opengraph-image"]]) {
    const res = await ctx.request.get(`${baseUrl}${route}`)
    if (res.ok()) {
      writeFileSync(path.join(outDir, `${label}-${name}.png`), await res.body())
      log.push(`ok   ${name} (${res.headers()["content-type"]})`)
    } else log.push(`FAIL ${name}: HTTP ${res.status()}`)
  }
  // favicon rasterised from the served SVG at its real tab sizes, plus an 8x pixel-zoom view
  const svgRes = await ctx.request.get(`${baseUrl}/icon.svg`)
  const svg = await svgRes.text()
  const dataUrl = `data:image/svg+xml;base64,${Buffer.from(svg).toString("base64")}`
  for (const px of [16, 32]) {
    await page.setViewportSize({ width: px, height: px })
    await page.setContent(`<body style="margin:0"><img src="${dataUrl}" width="${px}" height="${px}"></body>`)
    await page.screenshot({ path: path.join(outDir, `${label}-favicon-${px}.png`) })
  }
  await page.setViewportSize({ width: 560, height: 280 })
  await page.setContent(
    `<body style="margin:0;background:#fff;display:flex;gap:24px;align-items:center;padding:24px"><img src="${dataUrl}" width="16" height="16" style="width:128px;height:128px;image-rendering:pixelated"><img src="${dataUrl}" width="32" height="32" style="width:192px;height:192px;image-rendering:pixelated"></body>`,
  )
  await page.screenshot({ path: path.join(outDir, `${label}-favicon-zoom.png`) })
  log.push("ok   favicon 16/32 + zoom")
  await ctx.close()
}

await browser.close()
servers.forEach((s) => s.close())
console.log(log.join("\n"))
