// Mirror types from api/schemas.py and api/routes/conversations.py
// OutfitVariant mirrors the OutfitVariant pydantic model in the backend ChatResponse.

// ---------------------------------------------------------------------------
// Shared-look types — mirrors POST /looks and GET /looks/{id}
// ---------------------------------------------------------------------------

/** Per-item buy link returned by non-Shopify brand backends. */
export interface ItemLink {
  article_id: string
  name: string
  buy_url: string
}

/**
 * A look slot with no valid candidate after the gender/slot-type/coherence/
 * budget gates — intentionally left empty rather than filled with a
 * wrong-gender or off-vocabulary item. `reason` is short and safe to render
 * directly to the user, e.g. "No women's footwear in our partner stores yet".
 * Mirrors api/schemas.py SuppressedSlot.
 */
export interface SuppressedSlot {
  slot: string
  reason: string
}

/**
 * The self-contained snapshot stored when a look is saved.
 * Typed loosely so partial-data (older saves) never crash the reader.
 */
export interface LookSnapshot {
  items: Array<{
    article_id: string
    display_name?: string | null
    prod_name?: string | null
    colour?: string | null
    product_type?: string | null
    outfit_slot?: string | null
    slot_role?: string | null
    image_url?: string | null
    price_inr?: number | null
    pdp_handle?: string | null
    buy_url?: string | null
    /** Cross-store fields — populated in unified mode; null in legacy per-brand mode. */
    store?: string | null
    store_display?: string | null
  }>
  rationale?: string | null
  cart_url?: string | null
  item_links?: ItemLink[] | null
  variant_label?: string | null
  occasion?: string | null
  look_gender?: string | null
  budget_total_inr?: number | null
  brand?: string | null
}

/** Response from POST /looks */
export interface SaveLookResponse {
  id: string
  share_path: string
}

/** Response from GET /looks/{id} */
export interface SharedLook {
  id: string
  brand: string | null
  occasion: string | null
  look_gender: string | null
  look_total_inr: number | null
  snapshot: LookSnapshot
  created_at: string
}

// ---------------------------------------------------------------------------
// Dashboard types — mirrors api/routes/dashboard.py response shape
// ---------------------------------------------------------------------------

export interface PairingStat {
  anchor_category: string
  fill_category: string
  occasion: string
  add_the_look: number
  total_signals: number
}

export interface OccasionStat {
  occasion: string
  looks_shown: number
  add_the_look_rate: number
  basket_delta_inr: number | null
}

export interface BrandStat {
  brand: string
  looks_shown: number
  add_the_look_rate: number
  basket_delta_inr: number | null
}

export interface DashboardData {
  looks_shown: number
  add_the_look_rate: number
  add_single_rate: number
  basket_size: {
    look_avg_inr: number | null
    single_avg_inr: number | null
    delta_inr: number | null
    caveat: string
  }
  top_pairings: PairingStat[]
  by_occasion: OccasionStat[]
  by_brand: BrandStat[]
}

// ---------------------------------------------------------------------------
// Catalogue / conversation types
// ---------------------------------------------------------------------------

export interface OutfitVariant {
  variant_id: string
  label: "Base" | "Colour story" | "Dressier" | "Lighter"
  rationale: string
  items: ItemSummary[]
  occasion: string | null
  budget_total_inr: number | null
  /** Shopify cart permalink pre-filled with all variant items; null for non-Shopify brands. */
  cart_url?: string | null
  /** Per-item buy links; present when cart_url is null (non-Shopify). */
  item_links?: ItemLink[] | null
  /** Slots suppressed for THIS variant (absent/empty when nothing was suppressed). */
  suppressed_slots?: SuppressedSlot[] | null
}

/**
 * A cross-store listing of the same product at a (possibly) different price.
 * Prices are catalogue SNAPSHOTS — NOT real-time.
 * Always render with a snapshot disclaimer (e.g. "snapshot price").
 */
export interface PriceMatch {
  store: string
  store_display: string
  price_inr: number | null
  pdp_url: string | null
  confidence: number
  is_snapshot_price: true  // always true; signals the price is not real-time
}

export interface ItemSummary {
  article_id: string
  prod_name: string
  display_name: string
  colour: string
  product_type: string
  department: string
  image_url: string | null
  detail_desc: string | null
  score: number | null
  price_inr?: number | null
  pdp_handle?: string | null
  outfit_slot?: string | null
  slot_role?: string | null
  /** Cross-store fields — populated in unified mode; null in legacy per-brand mode. */
  store?: string | null
  store_display?: string | null
  /** Server-built deep-link; use directly as the buy button href. */
  pdp_url?: string | null
  /**
   * Cross-store same-product listings, lowest price first.
   * Null/absent when item is not found in other stores (current reality for ~all items).
   * Prices are SNAPSHOT — never real-time. Display with snapshot disclaimer.
   */
  price_matches?: PriceMatch[] | null
  /**
   * True when this item is the user's own uploaded garment (the outfit seed from
   * an image upload), not a catalogue product. When true, pdp_url is always null
   * and the item must never render a buy link, price, or store badge.
   */
  is_owned?: boolean
  /**
   * True when the item costs more than the budget the shopper stated: an option shown because
   * nothing fits, or a product the shopper chose. The card must say so.
   */
  over_budget?: boolean
  /** The budget the card was chosen under, passed on when the page asks for similar items. */
  budget_inr?: number | null
  /**
   * Item gender, populated for gender-consistency checks in the styling agent.
   * Optional/absent on older payloads — treat as unknown when missing.
   */
  gender?: "women" | "men" | "unknown"
}

export interface ConversationSummary {
  conversation_id: string
  title: string
  message_count: number
  last_message: string | null
  filters: Record<string, unknown>
  is_public: boolean
}

export interface ConversationDetail extends ConversationSummary {
  messages: Array<{ id: string | null; role: "user" | "assistant"; content: string }>
  retrieved_items: ItemSummary[]
}

/** One option of the Women / Men refine control: the same request constrained to a gender. */
export interface GenderRefineOption {
  gender: "women" | "men"
  /** Sent as the next user message when the option is tapped. */
  query: string
}

// In-progress or completed message in the chat UI.
export interface ChatMessage {
  id: string       // Stable React key (always present — DB UUID or crypto.randomUUID())
  dbId: string | null  // Persisted DB message UUID; null when no DB backing (in-memory mode)
  role: "user" | "assistant"
  content: string
  items: ItemSummary[]
  isStreaming: boolean
  lookId?: string | null
  occasion?: string | null
  lookGender?: string | null
  budgetTotalInr?: number | null
  outfitRationale?: string | null
  outfitVariants?: OutfitVariant[] | null
  /** "More options": alternate anchors under the stated budget (see lib/moreOptions.ts). */
  moreOptions?: ItemSummary[] | null
  /** The stated budget the "More options" row is under. */
  moreOptionsBudgetInr?: number | null
  /** True while a budgeted turn is streaming: shows the row's loading skeleton. */
  moreOptionsLoading?: boolean
  /** Shopify cart URL for the base (first) look; null for non-Shopify brands. */
  cartUrl?: string | null
  /** Per-item buy links for non-Shopify brands. */
  itemLinks?: ItemLink[] | null
  /** Local object URL for an uploaded image; present on user messages from sendImage(). */
  imageUrl?: string | null
  /**
   * Local object URL for the image the user uploaded, threaded onto the ASSISTANT
   * outfit message so the board can render the user's own photo on the owned-seed
   * card. Falls back to the catalogue image_url when absent (e.g. restored sessions).
   */
  anchorImageUrl?: string | null
  /** Backend-suggested follow-up prompts; render as clickable pills for the latest assistant message. */
  suggestionChips?: string[] | null
  /** One-tap Women / Men refine for a plain search whose query named no gender; null/absent = not offered. */
  genderRefine?: GenderRefineOption[] | null
  /** Slots (of the active variant) suppressed for lack of a valid candidate. */
  suppressedSlots?: SuppressedSlot[] | null
  /** "partner" for a partner-anchored board; absent/"primary" for the user's own look. */
  lookRole?: "primary" | "partner" | null
  /** Board heading override for partner looks, e.g. "Your partner's look". */
  lookTitle?: string | null
  /** Short explanatory text for how a partner look was coordinated with the primary look. */
  coordinatedWith?: string | null
}

/**
 * A SECOND, coordinated companion board for a "couple-from-scratch" turn.
 * Mirrors the WS "done" frame's own top-level look fields (same names, same
 * shapes) so the frontend can feed it through the identical OutfitBoard prop
 * contract used for the primary look. Present only when the backend composed
 * both a primary AND a partner look in the same turn — the pre-existing
 * single-partner-turn flow (e.g. "what should my husband wear with this?")
 * never populates this; it continues to use the top-level look_role/
 * look_title/coordinated_with fields on the SAME message, unchanged.
 */
export interface PartnerLook {
  items: ItemSummary[]
  look_id?: string | null
  occasion?: string | null
  look_gender?: string | null
  budget_total_inr?: number | null
  outfit_rationale?: string | null
  cart_url?: string | null
  item_links?: ItemLink[] | null
  suppressed_slots?: SuppressedSlot[] | null
  look_role?: "primary" | "partner" | null
  look_title?: string | null
  coordinated_with?: string | null
}

// Discriminated union of every frame the WS server can send.
export type WsFrame =
  | { type: "session"; conversation_id: string }
  | { type: "routing"; decision: { action: string; query?: string } }
  | { type: "tool_start"; tool: string }
  | { type: "items"; items: ItemSummary[] }
  | { type: "token"; text: string }
  | {
      type: "done"
      message_id: string | null
      final_state: {
        filters: Record<string, unknown>
        out_of_catalogue: boolean
        new_items_this_turn: boolean
        response: string
        look_id?: string | null
        occasion?: string | null
        look_gender?: string | null
        budget_total_inr?: number | null
        outfit_rationale?: string | null
        outfit_variants?: OutfitVariant[] | null
        /** Alternate anchors under the budget; null/absent = no row, [] = hidden. */
        more_options?: ItemSummary[] | null
        more_options_budget_inr?: number | null
        /** Shopify cart permalink for the look; null for non-Shopify brands. */
        cart_url?: string | null
        /** Per-item buy links for non-Shopify brands. */
        item_links?: ItemLink[] | null
        /** Backend-suggested follow-up prompts (e.g. contextual refinements). */
        suggestion_chips?: string[] | null
        /** Women / Men refine options (plain search, no gender in the query); null/absent = not offered. */
        gender_refine?: GenderRefineOption[] | null
        /** Slots (of the active variant) suppressed for lack of a valid candidate. */
        suppressed_slots?: SuppressedSlot[] | null
        /** "partner" for a partner-anchored board; absent/"primary" for the user's own look. */
        look_role?: "primary" | "partner" | null
        /** Board heading override for partner looks, e.g. "Your partner's look". */
        look_title?: string | null
        /** Short explanatory text for how a partner look was coordinated with the primary look. */
        coordinated_with?: string | null
        /**
         * "Couple-from-scratch" turn: a SECOND coordinated board alongside the
         * primary one above. Absent/null on every other turn — including the
         * pre-existing single-partner-turn flow, which uses the fields above.
         */
        partner_look?: PartnerLook | null
      }
    }
  | { type: "cancelled" }
  | { type: "error"; message: string; code: string }
