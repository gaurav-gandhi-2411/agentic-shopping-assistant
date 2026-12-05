/**
 * Site-wide default OG image — applies to every route without its own
 * opengraph-image (notably /demo and /demo/chat, which shipped with NO OG
 * tags at all: a shared demo link rendered bare in WhatsApp — defect sweep
 * 2026-07-10, P1-8). /look/[id] keeps its dedicated dynamic card.
 *
 * Pure static brand card: cream background, Marigold Knot mark, wordmark + tagline in the
 * self-hosted Fraunces (lib/ogBrandFonts.ts), no network.
 */

import { ImageResponse } from "next/og"
import brandTokens from "@/lib/brand-tokens.json"
import { loadFrauncesOgFonts } from "@/lib/ogBrandFonts"

export const runtime = "edge"

export const alt = "Style Maitri — your AI stylist"
export const size = { width: 1200, height: 630 }
export const contentType = "image/png"

// OG cards always render on the light brand palette (link-preview surfaces are light).
const T = brandTokens.light

export default async function OpengraphImage() {
  const fonts = await loadFrauncesOgFonts()
  // design-token note: this is a Satori/next-og render tree, which
  // runs outside the DOM/CSS runtime and cannot resolve CSS custom properties —
  // hex values come from lib/brand-tokens.json (light palette) via T below, never typed here.
  return new ImageResponse(
    (
      <div
        style={{
          width: "100%",
          height: "100%",
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "center",
          backgroundColor: T.background,
          fontFamily: "sans-serif",
        }}
      >
        {/* Marigold Knot mark (brand/mark.svg) */}
        <svg width="130" height="130" viewBox="0 0 48 48" fill="none">
          <g
            transform="translate(24,24)"
            stroke={T["gold-mark"]}
            strokeWidth="3.8"
            strokeLinecap="round"
            strokeLinejoin="round"
            fill="none"
          >
            <path d="M14.50,0.00 C14.50,6.60 4.30,7.30 0.00,3.00 C-4.30,7.30 -14.50,6.60 -14.50,0.00 C-14.50,-6.60 -4.30,-7.30 0.00,-3.00 C4.30,-7.30 14.50,-6.60 14.50,0.00 Z" />
            <path
              d="M14.50,0.00 C14.50,6.60 4.30,7.30 0.00,3.00 C-4.30,7.30 -14.50,6.60 -14.50,0.00 C-14.50,-6.60 -4.30,-7.30 0.00,-3.00 C4.30,-7.30 14.50,-6.60 14.50,0.00 Z"
              transform="rotate(90)"
            />
          </g>
        </svg>

        <div
          style={{
            display: "flex",
            marginTop: 32,
            fontSize: 68,
            fontFamily: "Fraunces",
            fontWeight: 600,
            color: T.foreground,
            letterSpacing: "-0.02em",
          }}
        >
          Style <span style={{ color: T["gold-text"], marginLeft: 16 }}>Maitri</span>
        </div>

        <div
          style={{
            display: "flex",
            marginTop: 20,
            fontSize: 32,
            fontFamily: "Fraunces",
            fontWeight: 400,
            color: T["muted-foreground"],
          }}
        >
          Your AI stylist for weddings, sangeets &amp; every day
        </div>
      </div>
    ),
    { ...size, fonts }
  )
}
