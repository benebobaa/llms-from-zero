# Brief: the beginner pass over one chapter

The book promises that a first-year computer-science student (Python, high-school maths, no ML, no linear
algebra beyond 2×2, no operating systems or networking) can follow every page alone. A test read found
Vol 3–7 followable only "with help". This pass closes that gap **without changing what the chapter
measures or claims**.

## Inputs
- The chapter `book/vol-N/ch-N-M.md`, its lab page and review, the chapters before it (to see what was
  already taught), `book/vol-0/glossary.md`, `book/vol-0/maths.md` (Maths you need), and AGENTS.md.
- If it exists, the test-read report for the chapter (the director gives the path). Otherwise, do your own
  test read first (step 1).

## Steps
1. **Test read.** Read the chapter as that student. List every place they would get stuck, with line, cause
   (undefined term · used before taught · maths step skipped · too many numbers at once · sentence too
   long · assumes outside knowledge · unclear why it matters) and a one-line fix. Save the list as
   `.work/beginner-<ch>.md`.
2. **Two boxes at the top**, right after the title and before the at-a-glance diagram:
   - `> **Before you start.** You need: <chapters>. New words in this chapter: **word** (one-line meaning), …`
     (3–7 words, each meaning ≤ 15 words).
   - `> **In one minute.** <4–6 plain sentences, no numbers, no code: the question, the idea, what the lab shows.>`
3. **Fix every stuck point from step 1**, in place:
   - Define a term at its first use in plain words (one sentence), or, for a term taught later, give a
     one-line meaning plus "(Ch X.Y explains it)".
   - Fill a skipped maths step with one worked example in small numbers. Link `../vol-0/maths.html#<anchor>`
     when the step is general maths. Anchors: `#vectors-and-the-dot-product`, `#matrices-and-matrix-multiplication`,
     `#tensors-and-shapes`, `#exponents-and-logarithms`, `#derivatives-and-the-chain-rule`,
     `#probability-and-averages`, `#variance-and-standard-deviation`, `#percentiles`, `#powers-of-two-and-bytes`.
   - For outside knowledge the book never taught (HTTP, processes and signals, queues, Prometheus), add a
     short box `> **Background: <topic>.** …` (≤ 120 words) where it is first needed.
   - Split sentences over 30 words. Keep each paragraph to one idea.
   - Where a paragraph holds more than about 6 numbers, move the numbers into a small table or a list, or
     keep the 2–3 that carry the point in the prose and leave the rest in the existing table. A table
     that only repeats measurements without teaching may move to the lab page under a heading
     `## Full results`, unchanged.
4. **Keep:** every section heading, every `{{diagram …}}` / `{{explorer …}}` / `{{notebook …}}` directive,
   every measured number, every claim, the Watch · Read · Paper table, and the parts the test read says work.

## Hard rules
- **Never change, round differently, drop or invent a number.** Every number in the chapter before the pass
  must still appear in the chapter or its lab page after it. New numbers are allowed only in worked
  examples of general maths with small made-up inputs, labelled as an example.
- Do not change code, notebooks, data, diagrams, `build/`, `book.json` or `volume.json`.
- Plain, precise English; no filler, no hype, no "simply"/"just"/"obviously".
- The chapter may grow; growth must be explanation, not repetition.

## Check (both must pass before you commit)
```bash
python3 build/check_beginner.py book/vol-N/ch-N-M.md      # numbers kept, sentence and number density, boxes present
npm run build                                              # zero warnings for your pages
```
Commit on your branch. Result: summary · files_changed · the checker's output · the stuck points you fixed
(line → fix) and any you could not fix · doubts.
