# LLMs from Zero — tracker

## 2026-11-30
- Grilling rounds 1–3 with the operator; all decisions in AGENTS.md.
- Repo skeleton (build copied from Cloud Native from Zero, generic over slug).
- Explorer + notebook directives (agy neon-high worker, reviewed, verified in Chromium at 360 px).
- GPU access: `book` user on the ai VM (homeserver af3abdd), `agy-gpu`, launcher flag; worker_guard
  GPU rule staged (142/142 self-test), goes live when no agy session runs.
- Lab 0.1 + Lab 1.1 notebooks executed (M1, RTX 3060); data/ with provenance.
- References: 67 verified (reference/refs.json); Library page generated.
- Pilot prose: Vol 0 (all pages) + Vol 1 overview/Ch 1.1/Lab 1.1/Review 1.1.
- Pilot diagrams (15) merged and checked in Chromium; 3 pilot text errors found by checking and fixed
  (19/20 vs measured 20/20; lr 0.7 'fastest'; flat-tail claim; Lab 1.1 7b clip vs stable form).
- Bake-off Ch 2.3 (blind, 2 judges): Sonnet 31 · Opus 30.5 · Neon 30 (each judge favoured its own
  family) → default prose writer = agy Neon + director fact-check (routing file). Drafts: drafts/ (git-ignored).
- Ch 1.2 (chapter, lab, review, notebook) and Ch 1.3 (chapter, notebook) written by agy Neon, reviewed:
  every number re-run (Ch 1.2 had 2 numbers not from any run → fixed; Ch 1.3 GPU claim measured on the 3060).
- Ch 2.3 publishable text merged from the bake-off (Vol 2 unpublished; Lab 2.3 not written).
- Instructor Companion: private Claude Doc (link kept outside the repo)
- 13:26 both agy pools out: Gemini until ~16:15 WIB 2026-11-30, Claude until ~2026-12-03 15:00 WIB.

## 2026-11-30 afternoon
- LIVE: benelabs.tech/llms-from-zero — Vol 0 + Vol 1 complete (Ch 1.1-1.3, 3 labs, 3 reviews, 30 diagrams,
  2 explorers). Repo public: github.com/benebobaa/llms-from-zero (pushed). Site deployed from personal-page
  branch publish/llms-from-zero (clean, without the operator's uncommitted index/experience edits).
- Ch 1.2 diagrams + Ch 1.3 lab/review/diagrams/mlp explorer done by Sonnet subagents (Gemini pool out),
  reviewed in Chromium. Explorer CSS fix (legend icons).
- authoring/specs/: specs for every remaining chapter (Vol 2-7, Lab 2.3, Field Guide).

## 2026-11-30 evening (~20:45 WIB)
- LIVE: Vol 0, 1, 2, 3 (complete), Vol 4 (4.1, 4.2), Vol 6 (6.1, 6.2) = 15 chapters, 11 explorers.
- On main as draft (reviewed): Ch 4.3, 5.3 (need illustrations).
- In progress: Ch 6.3, 5.2, 7.1 (Claude Sonnet); 21:20 Gemini batch: Ch 4.3 + 5.3 illustrations, Ch 5.1 resume.
- Still to write: Ch 5.4, 7.2, 7.3, Field Guide; then the Instructor Companion for Reviews 2.1 onward.
- Review findings fixed today: L2 is 2.25 MiB on this card; 31.0 % not 31.1 %; staircase not straight line
  (Ch 6.1); 79 vs 111 users (Ch 6.2); several invented/unrun numbers caught before publishing.
- Tools: build/merge_make_props.py (parallel-branch merges), "draft": true tabs.

## 2026-11-30 night (~23:30 WIB)
- Vol 4 complete on main (Ch 4.3 illustrated, published; diagram fixes: per-SM 6.4 TB/s claim removed,
  label overlaps). Glossary: Vol 3, 4, 6 terms added (80 rows).
- Ch 5.3 illustrated (checked in Chromium; ring all-reduce traced cell by cell). Ch 5.1 merged (Gemini Neon,
  RTX 3060): director fixed AdamW weight-decay claim + 4 wording issues; logged in routing-log.
- Colab T4 (operator's Google AI Pro): Lab 0.1 verified end to end (`colab run --gpu T4`, notebook fetched
  from GitHub main); method in data/README.md + memory. Other GPU labs: one at a time, same way.
- Running: Ch 5.1 + 5.2 illustrations (agy Neon), Ch 5.4 / 7.1 / 7.3 writers (Claude Sonnet).
- Left: Ch 5.4 + 7.x illustrations, Ch 7.2, Vol 5 + 7 overviews and publish, Field Guide, Instructor
  Companion answers (Review 2.1 onward), syllabus/learn page, deploy + push.

## 2026-12-03 ~00:40 WIB: Field Guide + glossary matched to the chapters (pushed 3b4544f, NOT deployed)
- 43 problems in 26 files fixed (Sonnet; agy Gemini quota was out); director spot-checked and merged; Ch 5.2 Llama 3 wording.
- Deployed 2026-12-03 16:05 WIB with a new operator token: live = a7266c0 (Field Guide pass + Lab 5.4 fix).
- Minor, deferred by the operator (2026-12-03 16:05, "do not do immediately"): Ch 6.3 1.12 vs 0.95 bpb span caveat in
  every place; Ch 6.2 "300 MiB" vs log 0.29 GiB; Companion 7.3 Q4 bootstrap interval (save a script or drop it);
  remove the rerun/gpu-2 worktree. Retry Colab T4 (real Lab 5.4 run) and A100 probe, one at a time.
- 00:50: Lab 5.4 T4 path (float16 + loss scaler) crashed on bfloat16 gradients; fixed, tested end to end by forcing it on the 3060 (pushed 0b4cc43). Real T4 run still open (Colab).
- Colab A100 retry 00:20: Service Unavailable again.

## 2026-12-03 ~00:30 WIB: GPU re-runs, L4 probe, Companion resynced (LIVE ae26df0)
- RTX 3060 (agy Neon, rerun/gpu-2, merge ae26df0; director checked every median/range and queue count against the CSVs):
  Ch 7.1 restart x3 per setting (default --shutdown-timeout 0 now HANGS open connections in 3/3 repeats: vLLM 0.34.0
  kills the engine before the abort frame; notebook got a 25 s read timeout; timeout 60: streams 3.52 s, exit 6.19 s),
  API tour saved (api-tour.csv, 614 lines), steady-window capacity 18.49 req/s done / 19.16 by tokens at 24 req/s,
  Lab 0.1 8a 3,013-4,051 TFLOP/s. Merge commit message is the default one (README conflict resolved by hand).
- Colab: L4 probe saved (data/gpu-probe/l4.txt): FP8 4096 matmul 145.10 vs bf16 77.85 TFLOP/s -> Ch 5.1, 6.3, card.
  A100 and T4: "Service Unavailable" 2026-12-02 ~23:30; retry one at a time another day. Balance 199.75.
- Instructor Companion resynced with every review page (Sonnet, rev 360).
- Worktrees pruned (66) and merged branches deleted; review reports archived in .work/reviews/ (git-ignored).
- Still open: Colab A100/T4 probes; Lab 5.4 T4 path untested; 7.3 Q4 Companion bootstrap number is computed, not saved.

## 2026-12-02 ~22:55 WIB: every chapter has a cross-family technical review
- 20:47 network outage killed the session and 3 agy workers; nothing lost (resumed/restarted 21:30).
- GPU re-run Lab 7.2 (cancelled requests at the lower bound, closed-loop TTFT) + Lab 5.4: merged, numbers updated.
- Gemini reviews g-1 (Vol 0, 1.1), g-2 (2.1-2.3), g-5 (5.2, 5.3), g-7 (7.1, 7.3): 44 findings, verified and fixed by
  Claude Sonnet (40 confirmed, 4 partly); director re-ran every deterministic rerun script (identical)
  and rendered changed diagrams (fixed ch-5-2-06 callout, ch-1-1-06 band). make-props.py fixed for ch-4-3-04 (31.5).
- LIVE + pushed 513b5dd.
- Needs a GPU re-run (text says so honestly meanwhile): Lab 0.1 8a on the RTX 3060; Ch 7.1 SIGTERM exit time,
  API tour counts, repeat capacity run; Lab 5.4 T4 path.
- Open: Instructor Companion full resync (5.1 key wording, 4.1-4.3 values, intro placeholder, today's fixes);
  Colab probes; prune ~60 merged worktrees.

## 2026-12-02 midday: beginner pass + verified review fixes
- Beginner pass (authoring/beginner-pass.md, build/check_beginner.py) merged: 1.2, 3.1-3.4, 4.1, 5.1-5.4, 6.1-6.3,
  7.1-7.3, plus Vol 0 "Maths you need". Running: 1.3, 2.1-2.3, 4.2-4.3. Left: 0.1, 1.1.
- Gemini technical review of Ch 7.2 + 5.4: 28 findings, 25 confirmed or partly, fixed (fix/verify-*). Lesson: the
  cross-family review caught errors the director missed (e.g. electricity vs card cost) -> run it on other chapters.
- NEEDS A GPU RE-RUN (no measured number changed yet):
  - Lab 7.2: count requests cancelled at the end at the lower bound (end - sched_s) in load_run/measure; changes
    power-sweep.csv, shapes.csv, concurrency-power.csv TTFT columns and the ch-7-2-02 repeat series.
  - Lab 5.4: check 3 (W frozen), pair_stats beta, logits print (329 MiB), loss-share print; T4 path (fp16 weights,
    scaler in run_dpo) untested.

## 2026-12-02 ~09:10 WIB: THE WHOLE BOOK IS LIVE
- Vol 0-7 (23 chapters, 23 labs, 23 reviews), Field Guide (58 cards, 8 groups), glossary 117 terms,
  Instructor Companion (private Claude Doc) answer keys for every Review except 7.2.
- 14 book errors found while writing the answer keys, all fixed (incl. Ch 7.3 regression rule; Lab 7.3 re-run).
- Running (read-only, agy Gemini): beginner test read of Ch 3.1/5.1/7.1, technical review of Ch 7.2/5.4,
  laptop (no-GPU) run of every lab. Next: act on their findings; the beginner pass waits for the operator's go.
- Open: Review 7.2 answer key; Colab probes (T4/L4/A100/G4, one at a time); worktrees to prune.

## 2026-11-30 23:20 WIB: PAUSED by the operator (resume on "continue"; see HANDOFF.md)
- Merged and reviewed since the night status: Ch 7.1, Ch 5.4, Ch 7.3 (drafts until illustrated); Ch 5.1/5.2
  illustrations; Vol 5 live (5.1-5.3). Field Guide 47 cards drafted on write/fg-a, write/fg-b (unreviewed).
- agy lane down until ~2026-12-03 14:20 WIB (Gemini weekly cap) / 15:00 (agy Claude).

## Next (Gemini pool, from ~16:15 WIB)
Resume the stopped workers in their worktrees (they keep their context):
- Ch 1.3: `AGY_CONVERSATION=f915c804-6372-4541-bdcf-64ac45d06d18 ~/.agents/bin/agy-worker <wt llms-ch-1-3> lfc13- gemini-4-neon-high <brief: finish lab-1-3.md, review-1-3.md, SPECS-ch-1-3.md>`
- Ch 1.2: `AGY_CONVERSATION=cc536409-2a75-4662-b870-270fcaf203b9 … <wt llms-ch-1-2> lfc12- … <brief: write SPECS-ch-1-2.md>`
- Then one diagram worker per chapter from SPECS (Ch 1.2: 7, Ch 1.3: 7 + mlp explorer, Ch 2.3: 8 + softmax explorer).
- Lab 2.3 notebook (fills the [MEASURE] in Ch 2.3; needs GPT-2 small on the 3060 for the repetition measurement).
- Instructor Companion: add Review 1.2 / 1.3 answers.

## Open
- Operator reads the pilot (published locally only; nothing pushed).
- Instructor Companion (answer keys for Review 0.1, 1.1) in Claude Docs.
- Field Guide structure (one card per concept) — decide during Vol 1.
- Public repo creation + site deploy: operator's call.
