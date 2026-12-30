import { mkdirSync } from "node:fs"
import path from "node:path"
import { expect, test, type Page, type Route } from "@playwright/test"

// When nothing fits the budget the answer is not empty: it says so and shows the nearest options, each labelled
// "Over budget" (evals/budget/ACCEPTANCE.md, condition 4). Production build, backend fully stubbed: no network.
//
// Screenshots are written only when E2E_SHOTS=<dir> is set (E2E_DESKTOP=1 for the wide view):
//   E2E_SHOTS=../reports/screenshots/budget npm run test:e2e -- over-budget

const API = process.env.E2E_API_URL ?? "http://127.0.0.1:8099"
const SHOTS = process.env.E2E_SHOTS
const CORS = {
  "access-control-allow-origin": "*",
  "access-control-allow-headers": "*",
  "access-control-allow-methods": "GET,POST,OPTIONS",
}

if (process.env.E2E_DESKTOP) {
  test.use({ viewport: { width: 1280, height: 900 }, isMobile: false, hasTouch: false, deviceScaleFactor: 1 })
}

const card = (id: string, name: string, price: number, store: string, over: boolean) => ({
  article_id: id,
  prod_name: name,
  display_name: name,
  colour: "Pink",
  product_type: "lehenga",
  department: "Ethnic",
  image_url: null,
  detail_desc: null,
  score: 0.9,
  price_inr: price,
  store: store.toLowerCase(),
  store_display: store,
  pdp_url: `https://example.test/${id}`,
  gender: "women",
  over_budget: over,
})

const NEAREST = [
  card("n1", "Example lehenga set A", 1299, "Libas", true),
  card("n2", "Example lehenga set B", 1499, "Fashor", true),
  card("n3", "Example lehenga set C", 1799, "Tjori", true),
]
const REPLY =
  "Nothing in our partner stores fits ₹1,000 for this. These are the nearest options, and they are over budget: prices start at ₹1,299."
const BEFORE_REPLY =
  "I couldn't find a good match for that in this catalogue right now. Try describing the item, occasion, or budget a little differently and I'll take another look."

async function answer(page: Page, items: unknown[], text: string): Promise<void> {
  const json = (route: Route, body: unknown): Promise<void> =>
    route.fulfill({ status: 200, headers: { ...CORS, "content-type": "application/json" }, body: JSON.stringify(body) })
  await page.route(`${API}/**`, async (route) => {
    const p = new URL(route.request().url()).pathname
    if (route.request().method() === "OPTIONS") return route.fulfill({ status: 204, headers: CORS })
    if (p === "/demo/session")
      return json(route, { session_token: "e2e-token", ws_ticket: "e2e-ticket", expires_in: 3600, brand: "unified" })
    if (p === "/auth/ws-ticket") return json(route, { ticket: "e2e-ticket" })
    if (p.startsWith("/brand")) return json(route, {})
    return route.fulfill({ status: 404, headers: CORS, body: "{}" })
  })
  await page.routeWebSocket(/\/chat\/stream/, (ws) => {
    ws.onMessage((raw) => {
      if ((JSON.parse(String(raw)) as { type: string }).type !== "user_message") return
      ws.send(JSON.stringify({ type: "session", conversation_id: "c-e2e" }))
      if (items.length) ws.send(JSON.stringify({ type: "items", items }))
      ws.send(JSON.stringify({ type: "token", text }))
      ws.send(
        JSON.stringify({
          type: "done",
          message_id: null,
          final_state: { filters: {}, out_of_catalogue: false, new_items_this_turn: items.length > 0, response: text },
        }),
      )
    })
  })
  await page.goto("/")
  await page.getByPlaceholder(/Ask about outfits/).fill("lehenga under 1k")
  await page.getByRole("button", { name: "Send" }).click()
}

async function shot(page: Page, name: string): Promise<void> {
  if (!SHOTS) return
  mkdirSync(SHOTS, { recursive: true })
  const w = page.viewportSize()!.width
  await page.setViewportSize({ width: w, height: w <= 480 ? 2600 : 1000 })
  await page.waitForTimeout(400)
  await page.screenshot({ path: path.join(SHOTS, `${name}-${w}.png`) })
}

test("nothing fits: the reply says so and every nearest option is labelled", async ({ page }) => {
  await answer(page, NEAREST, REPLY)
  await expect(page.getByText("Example lehenga set C")).toBeVisible()
  await expect(page.getByText("Over budget", { exact: true })).toHaveCount(3)
  await expect(page.getByText(/Nothing in our partner stores fits ₹1,000/)).toBeVisible()
  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
  )
  expect(overflow).toBeLessThanOrEqual(0)
  await shot(page, "after")
})

test("cards within the budget carry no label", async ({ page }) => {
  await answer(page, NEAREST.map((c) => ({ ...c, over_budget: false })), "Here are some options.")
  await expect(page.getByText("Example lehenga set C")).toBeVisible()
  await expect(page.getByText("Over budget", { exact: true })).toHaveCount(0)
})

test("the old answer, for the before picture", async ({ page }) => {
  test.skip(!SHOTS, "only for screenshots")
  await answer(page, [], BEFORE_REPLY)
  await expect(page.getByText(/couldn't find a good match/)).toBeVisible()
  await shot(page, "before")
})
