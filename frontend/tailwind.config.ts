import type { Config } from "tailwindcss"
import defaultTheme from "tailwindcss/defaultTheme"

/** Token CSS variable -> Tailwind colour with alpha support (vars are "R G B" channels). */
const rgb = (name: string): string => `rgb(var(--${name}) / <alpha-value>)`

const config: Config = {
  darkMode: ["class"],
  content: [
    "./app/**/*.{ts,tsx}",
    "./components/**/*.{ts,tsx}",
    "./lib/**/*.{ts,tsx}",
  ],
  theme: {
    container: {
      center: true,
      padding: "2rem",
      screens: { "2xl": "1400px" },
    },
    extend: {
      fontFamily: {
        // Style Maitri wedding-luxe type system: Fraunces (display/headings,
        // the wordmark) + Inter (body). Vars wired in app/layout.tsx.
        sans: ["var(--font-sans)", ...defaultTheme.fontFamily.sans],
        serif: ["var(--font-serif)", ...defaultTheme.fontFamily.serif],
      },
      colors: {
        // All colours resolve to the generated CSS variables ("R G B" channels, so alpha
        // utilities like bg-gold-mark/10 work). Values: lib/brand-tokens.json.
        // gold-mark = logo/graphics/decorative strokes; gold-text = gold TEXT (4.5:1);
        // hairline = decorative dividers only; border/input = meaningful UI borders (3:1).
        "gold-mark": rgb("gold-mark"),
        "gold-text": rgb("gold-text"),
        hairline: rgb("hairline"),
        owned: {
          DEFAULT: rgb("owned"),
          foreground: rgb("owned-foreground"),
        },
        blush: {
          50: rgb("muted"),
          200: rgb("blush-200"),
        },
        sage: {
          50: rgb("accent"),
          200: rgb("sage-200"),
        },
        border: rgb("border"),
        input: rgb("input"),
        ring: rgb("ring"),
        background: rgb("background"),
        foreground: rgb("foreground"),
        primary: {
          DEFAULT: rgb("primary"),
          foreground: rgb("primary-foreground"),
          hover: rgb("primary-hover"),
        },
        secondary: {
          DEFAULT: rgb("secondary"),
          foreground: rgb("secondary-foreground"),
        },
        destructive: {
          DEFAULT: rgb("destructive"),
          foreground: rgb("destructive-foreground"),
          wash: rgb("destructive-wash"),
        },
        muted: {
          DEFAULT: rgb("muted"),
          foreground: rgb("muted-foreground"),
        },
        accent: {
          DEFAULT: rgb("accent"),
          foreground: rgb("accent-foreground"),
        },
        card: {
          DEFAULT: rgb("card"),
          foreground: rgb("card-foreground"),
        },
      },
      borderRadius: {
        lg: "var(--radius)",
        md: "calc(var(--radius) - 2px)",
        sm: "calc(var(--radius) - 4px)",
      },
    },
  },
  plugins: [],
}

export default config
