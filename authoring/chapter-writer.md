# Brief: writing one chapter of LLMs from Zero (chapter + lab + review)

Every chapter-writing worker gets this file plus a short chapter spec. Read both fully first.

## Read first (repo root = your worktree)
- `AGENTS.md` (the book's rules: scope, readers, lab format, visual standard, honesty labels).
- The pilot, as the model to match in voice, structure, level and density:
  `book/vol-1/ch-1-1.md`, `book/vol-1/lab-1-1.md`, `book/vol-1/review-1-1.md`,
  `notebooks/src/lab-1-1-neuron.py`.
- `book/vol-0/library.md`: cite ONLY items from it, with its URLs, in the Watch · Read · Paper box.
- The chapters before yours that exist in `book/`, so you build on what they taught and do not
  re-teach it.

## Order of work (numbers come from runs, prose comes last)
1. **Notebook first.** Write `notebooks/src/<lab-slug>.py` in percent format (`# %%`,
   `# %% [markdown]`), sections: Goal/Runs on/Versions tested → 1 Predict → Build (by hand first,
   then the real library where the chapter introduces one) → Checkpoint → Explore (table: knob ·
   try · question) → Failure playground (2-3 pre-broken cells: symptom → diagnose → fix; give the
   symptom and the questions, never the answer) → a last cell that prints "Versions tested".
2. **Run it.** `python3 build/nb.py <lab-slug>`, then execute headless:
   `uv run -q --python 3.12 --with nbconvert --with ipykernel --with matplotlib [--with torch] jupyter nbconvert --to notebook --execute --output-dir .work --output run.ipynb notebooks/<lab-slug>.ipynb`.
   Every cell must run (failure-playground cells catch their own exception and print it).
   Read the real outputs. Save every number a chart needs as CSV under `data/<lab-slug>/` and add a
   row to `data/README.md` (file · produced by · machine).
3. **Write the chapter** `book/vol-N/ch-N-M.md`, the lab page `lab-N-M.md` and the review page
   `review-N-M.md`, in the pilot's structure:
   - Chapter: title; `{{diagram ch-N-M-01.jsx | Ch N.M at a glance}}`; "The problem: …";
     "How it works, part 1 … part k" (at least 3 more diagrams placed where they teach; an
     `{{explorer name.jsx | caption}}` only if the spec asks for one); "In production" (how real
     teams use it and how it fails); "Watch · Read · Paper" (| | What | Why it is worth your time |);
     a closing "Next:" line. Every section's FIRST sentence states its point.
   - Lab page: Goal · Time · Runs on · Versions tested (exactly what ran) · `{{diagram lab-N-M-01.jsx | What you will build}}` ·
     `{{notebook notebooks/<lab-slug>.ipynb | …}}` · Steps (outline) · Checkpoint (real output lines
     from your run) · Explore · Failure playground table (break · symptom · what you learn).
   - Review page: 6-8 questions (concept / trace / debug (lab) / design), hint under each, at
     least one "Read this diagram" question, then "Checkable lab outputs". NO answers anywhere.
4. **Diagram specs.** `book/vol-N/diagrams/SPECS-ch-N-M.md`: for every diagram you placed, exactly
   what it shows (boxes, labels, arrows, numbers, which CSV a chart reads). The illustrator draws
   only what you write.

## Hard rules
- **No invented numbers.** A number is (a) printed by your executed notebook, (b) computed in the
  text from stated inputs, or (c) a well-known published fact you are certain of. If unsure, leave
  it out. A wrong number is the worst error this book can contain.
- Readers: Python + high-school maths; new maths is taught when first used, with a worked example.
- Plain precise English, short paragraphs, no filler ("In this chapter we will…"), no hype.
- Chapter body ~2,500-3,500 words. Maths in ```latex blocks. Tables for worked numbers.
- Do not edit pages of other chapters, `build/`, or `book.json`. Add your tabs to the volume's
  `volume.json` only if the spec says so.
- On the shared `ai` VM (user `book`), stop only processes you started, by PID. Never `pkill`/`killall` by pattern: other workers' kernels and servers run as the same user.
- Never run `npm run build:site`. `npm run build` is fine (check zero warnings for your pages,
  except diagrams that do not exist yet).
- Commit on your branch with a clear message. No push, no merge.
- If worker_guard denies something, do not work around it; report the exact command.

## Result (your final answer)
summary · files_changed · evidence (where each quoted number came from: file:line or notebook
output) · commands (with real output lines) · commit · doubts (anything you are unsure is correct) ·
denied.
