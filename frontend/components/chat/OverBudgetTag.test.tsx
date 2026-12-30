// @vitest-environment jsdom
import { cleanup, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import type { ItemSummary } from "@/lib/api/types"
import { ItemCard } from "./ItemCard"
import { OutfitBoard } from "./OutfitBoard"

vi.mock("@/hooks/useBrandConfig", () => ({ useBrandConfig: () => ({ data: undefined }) }))
vi.mock("@/components/ProductImage", () => ({ ProductImage: () => <span data-testid="img" /> }))
vi.mock("@tanstack/react-query", () => ({ useQuery: () => ({ data: undefined }) }))

afterEach(cleanup)

const item = (over: Partial<ItemSummary>): ItemSummary =>
  ({
    article_id: "x",
    prod_name: "Silk Lehenga",
    display_name: "Silk Lehenga",
    colour: "Pink",
    product_type: "lehenga",
    department: "",
    image_url: null,
    detail_desc: null,
    score: 0.9,
    price_inr: 4999,
    store: "libas",
    store_display: "Libas",
    pdp_url: "https://example.test/p/x",
    ...over,
  }) as ItemSummary

const board = (seed: Partial<ItemSummary>) =>
  render(
    <OutfitBoard
      items={[item({ slot_role: "seed", ...seed })]}
      lookId="look-1"
      sessionId="m1"
      anchorItemId="x"
      anchorCategory="lehenga"
      occasion="sangeet"
      lookGender="women"
      budgetTotalInr={4999}
      brand="unified"
    />,
  )

describe("the over budget label", () => {
  it("is on a product card that is over the budget", () => {
    render(<ItemCard item={item({ over_budget: true })} />)
    expect(screen.getByText("Over budget")).toBeTruthy()
  })

  it("is not on other product cards", () => {
    render(<ItemCard item={item({ over_budget: false })} />)
    render(<ItemCard item={item({})} />)
    expect(screen.queryByText("Over budget")).toBeNull()
  })

  it("is on a look's piece that is over the budget", () => {
    board({ over_budget: true })
    expect(screen.getAllByText("Over budget").length).toBeGreaterThan(0)
  })

  it("is not on the shopper's own garment", () => {
    board({ over_budget: true, is_owned: true })
    expect(screen.queryByText("Over budget")).toBeNull()
  })
})
