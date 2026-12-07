# Project page

Source of the Sieve and Sage project page, built with React, TypeScript and Vite and deployed to GitHub Pages by [`.github/workflows/pages.yml`](../.github/workflows/pages.yml) on every push to `main` that changes this folder.

The page shows the paper's figures, a scripted walkthrough of the two stages and the results of Table 15. It loads no model: the walkthrough examples are written by hand.

```bash
cd website
npm ci                    # Node.js 22.12 or newer
npm run dev               # local preview
npm test                  # unit tests, including the 40 result rows of Table 15
npm run build             # type check, production build and artifact checks
npx playwright install chromium && npm run test:browser
```

Figures in `public/figures/` are the original images of the EMNLP 2026 poster; `provenance.json` records their SHA-256.
