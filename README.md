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
notebooks/             one Jupyter notebook per lab (executed before publishing)
data/                  raw measurements behind every chart
build/                 the static-site builder (node build/build.mjs → dist/)
```

Build: `npm ci && npm run build`, preview with `python3 -m http.server -d dist`.

Text: CC BY-SA 4.0 (`LICENSE`). Code and notebooks: MIT (`LICENSE-CODE`).
