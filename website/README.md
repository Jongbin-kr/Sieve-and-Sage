# Project page

Static source of https://jongbin-kr.github.io/Sieve-and-Sage/: `index.html`, `style.css` and the figures in `static/`. There is no build step. [`.github/workflows/pages.yml`](../.github/workflows/pages.yml) checks that every local link resolves and deploys this folder on each push to `main` that changes it.

Preview locally with `python -m http.server -d website` and open http://localhost:8000.
