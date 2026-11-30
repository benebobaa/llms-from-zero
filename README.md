# LLMs from Zero

A free, hands-on book from a single neuron to training a small GPT and serving a real model on a
GPU. Every number in it is measured: each lab is a notebook that runs on a laptop (CPU or Apple
GPU) or on a free cloud GPU (Kaggle, Colab), and the book's own charts come from an RTX 3060.

Status: being written. Rules for authors (human or agent): `AGENTS.md`. Progress: `TRACKER.md`.

## What is in this repo

```
book/
  book.json            all volumes: titles, summaries, published flag
  index.md             the book's front page
  vol-N/
    volume.json        the volume's pages, in reading order
    <page>.md          one page per file (overview, ch-N-M, lab-N-M, review-N-M, glossary)
    diagrams/*.jsx     each diagram as a small JSX module that returns an SVG
    explorers/*.jsx    interactive React explorers (+ optional <name>.props.json)
notebooks/             one Jupyter notebook per lab (executed before publishing)
data/                  raw measurements behind every chart
build/                 the static-site builder (node build/build.mjs → dist/)
```

## Markdown directives

Place one directive on its own line in a chapter or lab markdown file:

- `{{diagram <name>.jsx | caption}}` — renders `book/vol-N/diagrams/<name>.jsx` (with optional sibling `<name>.props.json`) to static inline SVG.
- `{{explorer <name>.jsx | caption}}` — server-renders `book/vol-N/explorers/<name>.jsx` (with optional sibling `<name>.props.json`) as a static no-JS fallback, and bundles it into `dist/.../assets/explorers/` as a split ESM module hydrated with React on page load. Colours use `var(--cds-*)` tokens generated on `:root` from `build/palette.mjs`.
- `{{notebook <repo-relative-path> | caption}}` — renders a launch box with links to open the notebook in Colab or Kaggle, download the `.ipynb`, or run it locally with `uv`. Warns at build time if the file does not exist.

Build: `npm ci && npm run build`, preview with `python3 -m http.server -d dist`.

Text: CC BY-SA 4.0 (`LICENSE`). Code and notebooks: MIT (`LICENSE-CODE`).
