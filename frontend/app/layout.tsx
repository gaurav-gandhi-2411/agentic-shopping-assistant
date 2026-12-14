import type { Metadata } from "next"
import localFont from "next/font/local"
import { Providers } from "@/components/Providers"
import "./tokens.generated.css"
import "./globals.css"

// Fonts are self-hosted (next/font/local, OFL licences in app/fonts/): next/font/google
// fetched Google Fonts at build time and its loader intermittently crashed the
// Vercel preview build ("Cannot read properties of null (reading '1')", loader.js:122).
// Latin subset, variable wght axis, same CSS variables and family names as before.
//
// Body copy: Inter. Wired as a CSS var (not .className) so both fonts coexist
// and Tailwind's font-sans/font-serif utilities (tailwind.config.ts) select
// between them per-element. adjustFontFallback keeps the size-adjusted fallback
// face (no layout shift on swap), as the Google loader did.
const inter = localFont({
  src: "./fonts/inter-latin-wght-normal.woff2",
  variable: "--font-sans",
  weight: "100 900",
  display: "swap",
  adjustFontFallback: "Arial",
})

// Display/headings + the "Maitri" wordmark: Fraunces (variable wght axis).
const fraunces = localFont({
  src: "./fonts/fraunces-latin-wght-normal.woff2",
  variable: "--font-serif",
  weight: "100 900",
  display: "swap",
  adjustFontFallback: "Times New Roman",
})

export const metadata: Metadata = {
  // Explicit canonical base: without it Next falls back to the Vercel project
  // URL, which still resolved to the pre-rename asa-stylist.vercel.app alias —
  // og:image URLs on /look/[id] pointed at the old domain (sweep 2026-07-10, P1-8).
  metadataBase: new URL("https://stylemaitri.vercel.app"),
  title: "Style Maitri",
  description: "Style Maitri — your AI stylist for fashion discovery.",
  // metadata.icons replaces the file-convention link, so both are listed: the dedicated 16 px
  // thinner-stroke variant (scripts/brand-gen.mjs) and app/icon.svg (32 px / any size, unchanged).
  icons: {
    icon: [
      { url: "/brand/favicon-16.svg", sizes: "16x16", type: "image/svg+xml" },
      { url: "/icon.svg", sizes: "any", type: "image/svg+xml" },
    ],
  },
  openGraph: {
    siteName: "Style Maitri",
    title: "Style Maitri",
    description: "Your AI stylist for weddings, sangeets & every day.",
    type: "website",
  },
  twitter: {
    card: "summary_large_image",
    title: "Style Maitri",
    description: "Your AI stylist for weddings, sangeets & every day.",
  },
}

export default function RootLayout({
  children,
}: {
  children: React.ReactNode
}) {
  return (
    <html lang="en" className={`${inter.variable} ${fraunces.variable}`}>
      <body className="font-sans">
        <Providers>{children}</Providers>
      </body>
    </html>
  )
}
