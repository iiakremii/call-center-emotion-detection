/** @type {import('tailwindcss').Config} */
// Design tokens for the "Vivid Pulse" theme (DESIGN.md): an Enterprise-Dark system with a
// high-vis orange primary. Token names mirror the Material-3 tonal "surface-container-*" layers
// so the existing semantic component classes flip to dark with no per-component changes.
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      colors: {
        primary: '#ffb693',
        'primary-container': '#ff6b00',
        'on-primary': '#561f00',
        'on-primary-container': '#572000',
        'inverse-primary': '#a04100',
        'surface-tint': '#ffb693',
        'primary-fixed': '#ffdbcc',
        'primary-fixed-dim': '#ffb693',
        'on-primary-fixed': '#351000',
        'on-primary-fixed-variant': '#7a3000',
        secondary: '#c8c6c5',
        'on-secondary': '#313030',
        'secondary-container': '#474746',
        'on-secondary-container': '#b7b5b4',
        'secondary-fixed': '#e5e2e1',
        'secondary-fixed-dim': '#c8c6c5',
        'on-secondary-fixed': '#1c1b1b',
        'on-secondary-fixed-variant': '#474746',
        tertiary: '#c8c6c6',
        'on-tertiary': '#303030',
        'tertiary-container': '#9a9999',
        'on-tertiary-container': '#313131',
        'tertiary-fixed': '#e4e2e1',
        'tertiary-fixed-dim': '#c8c6c6',
        'on-tertiary-fixed': '#1b1c1c',
        'on-tertiary-fixed-variant': '#474747',
        error: '#ffb4ab',
        'on-error': '#690005',
        'error-container': '#93000a',
        'on-error-container': '#ffdad6',
        // DESIGN.md prose pins the page to pure black (#050505) with cards one step up (#121414).
        background: '#050505',
        'on-background': '#e3e2e2',
        surface: '#121414',
        // Neutral hairline that defines card edges (DESIGN.md "subtle 1px border #2D2D2D"),
        // distinct from the warm brown `outline-variant`.
        'card-border': '#2d2d2d',
        'surface-dim': '#121414',
        'surface-bright': '#383939',
        'surface-variant': '#343535',
        'surface-container-lowest': '#0d0e0f',
        'surface-container-low': '#1a1c1c',
        'surface-container': '#1e2020',
        'surface-container-high': '#292a2a',
        'surface-container-highest': '#343535',
        'on-surface': '#e3e2e2',
        'on-surface-variant': '#e2bfb0',
        'inverse-surface': '#e3e2e2',
        'inverse-on-surface': '#2f3131',
        outline: '#a98a7d',
        // The generated mockups render `outline-variant` as a neutral hairline (#2d2d2d), not the
        // warm brown from the frontmatter — match that so borders read neutral across every screen.
        'outline-variant': '#2d2d2d',
        // Global header anchor. DESIGN.md leaves this undefined; pinned to a deep container
        // tone so the topbar recedes into the Enterprise-Dark surface stack.
        topbar: '#0d0e0f',
      },
      fontFamily: {
        // Inter = body/data (default). Hanken Grotesk = headlines. JetBrains Mono = technical labels.
        sans: ['Inter', 'ui-sans-serif', 'system-ui', '-apple-system', 'Segoe UI', 'Roboto', 'sans-serif'],
        display: ['"Hanken Grotesk"', 'Inter', 'ui-sans-serif', 'system-ui', 'sans-serif'],
        mono: ['"JetBrains Mono"', 'ui-monospace', 'SFMono-Regular', 'Menlo', 'monospace'],
        // Named role families so the Stitch markup ports verbatim (`font-headline-md`, `font-label-md`…).
        'display-lg': ['"Hanken Grotesk"', 'sans-serif'],
        'headline-lg': ['"Hanken Grotesk"', 'sans-serif'],
        'headline-md': ['"Hanken Grotesk"', 'sans-serif'],
        'body-lg': ['Inter', 'sans-serif'],
        'body-md': ['Inter', 'sans-serif'],
        'label-md': ['"JetBrains Mono"', 'monospace'],
        'label-sm': ['"JetBrains Mono"', 'monospace'],
      },
      // Role type scale from DESIGN.md (size + weight/line-height/tracking baked in).
      fontSize: {
        'display-lg': ['48px', { lineHeight: '1.1', letterSpacing: '-0.02em', fontWeight: '700' }],
        'headline-lg': ['32px', { lineHeight: '1.2', fontWeight: '600' }],
        'headline-md': ['24px', { lineHeight: '1.3', fontWeight: '600' }],
        'body-lg': ['18px', { lineHeight: '1.6', fontWeight: '400' }],
        'body-md': ['14px', { lineHeight: '1.5', fontWeight: '400' }],
        'label-md': ['12px', { lineHeight: '1.4', letterSpacing: '0.05em', fontWeight: '500' }],
        'label-sm': ['10px', { lineHeight: '1.2', fontWeight: '500' }],
      },
      // Named spacing steps from DESIGN.md (additive — default p-4 etc. still work).
      spacing: {
        base: '4px',
        gutter: '16px',
        'stack-sm': '8px',
        'stack-md': '16px',
        'stack-lg': '32px',
        'container-padding': '24px',
      },
      boxShadow: {
        // Atmospheric, tinted depth (DESIGN.md): large blur, low opacity, near-black on dark surfaces.
        card: '0px 4px 16px -4px rgba(0, 0, 0, 0.45), 0px 2px 4px -2px rgba(0, 0, 0, 0.40)',
        // Orange "pulse" glow for active alerts / focused data points.
        glow: '0 0 8px rgba(255, 107, 0, 0.4)',
      },
    },
  },
  plugins: [],
}
