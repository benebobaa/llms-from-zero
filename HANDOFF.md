# Handoff: LLMs from Zero

**2026-12-03 00:30 WIB: whole book live (ae26df0), every chapter reviewed and fixed, GPU re-runs done, Companion resynced. Open items: TRACKER.md top entry. The rest of this file is history.**


Resume only when the operator says "continue". Read `AGENTS.md`, `TRACKER.md` and this file first.

## Goal
Finish the book: every volume published on benelabs.tech/llms-from-zero, the Field Guide, and the
Instructor Companion. Every number comes from an executed run; the director checks each worker's
result before it is merged.

## Done (on `main`, pushed to github.com/benebobaa/llms-from-zero)
- **Live:** Vol 0–4 and Vol 6 are complete. Vol 5 is live with Ch 5.1–5.3; Ch 5.4 is a draft.
  The glossary has 94 terms. The syllabus and the Learn page are updated.
- **Merged as drafts, reviewed but not illustrated:** Ch 5.4, Ch 7.1 and Ch 7.3. Vol 7's overview
  was written by the Ch 7.1 writer.
- **Colab T4 checks:** Lab 0.1 and Lab 4.1 ran end to end, each noted on its lab page.
- **`tools/gpu_probe.py`:** the RTX 3060 run is saved in `data/gpu-probe/rtx3060.txt`.
- **Field Guide skeleton:** `book/field-guide/` holds `volume.json` (7 groups, 47 cards) and
  `overview.md`. It is not published (`book.json` has field-guide with `"published": false`).

## Left (in order)
1. **Field Guide review.** All 47 cards and 7 group pages are drafted but UNREVIEWED, as WIP commits
   on branches `write/fg-a` (groups 1–4) and `write/fg-b` (groups 5–7), in worktrees
   `../.worktrees/llms-fg-{a,b}`. Gemini wrote them, and the quota stopped them mid-way. Check every
   number against its cited file and that every reused diagram path exists, then build with
   field-guide temporarily published. Merge both branches; they touch disjoint files.
2. **Ch 7.2 (Capacity and Cost).** Only a partial notebook exists, `notebooks/src/lab-7-2-cost.py`,
   as a WIP commit on `write/ch-7-2`. Restart the writer with the same brief (see TRACKER) in that
   worktree. Its vLLM run on the VM was stopped by PID and the GPU is free.
3. **Illustrations:**
   - Ch 5.4: worktree `llms-ill-5-4` is clean; start it.
   - Ch 7.1: worktree `llms-ill-7-1` is clean; start it.
   - Ch 7.3: a partial WIP commit on `illus/ch-7-3` (some props and make-props). Review it or redo it.
   - Ch 7.2: after the chapter.
4. **Publish.** Remove the draft flags for Ch 5.4 and Vol 7, set vol-7 `published: true`, then:
   - publish the Field Guide and add a Serving group (Vol 7 cards);
   - add the Vol 7 glossary terms;
   - update the syllabus and the Learn page (Vol 7, Field Guide);
   - `npm run build:site`, then `cd ../jobseeker && CLOUDFLARE_API_TOKEN=… ./deploy.sh`
     (the operator's token goes in the env only, never in a file);
   - verify live, and confirm the operator's Allo Bank edits are still on `index.html`;
   - `git push origin main`.
5. **Instructor Companion.** Answer keys for Review 2.1 onward, in the private Claude Doc. A Sonnet
   subagent with the Claude Docs connector does this.
6. **Colab GPU probe** (`colab run --gpu <T4|L4|A100|G4> tools/gpu_probe.py`). On 2026-11-30 at
   about 23:10 every GPU type returned "Service Unavailable", probably throttling after about 8
   sessions in 2 hours. Try ONE at a time, spaced out. The results feed Ch 4.1 (A100 HBM), Ch 5.1
   and Ch 6.3 (L4 FP8), replacing their "not run here" notes. The operator OKed any GPU on the plan.

## Quota state (2026-11-30 23:15 WIB)
- agy Gemini has hit its WEEKLY cap and resets about 2026-12-03 14:20 WIB.
- The agy Claude pool resets about 2026-12-03 15:00 WIB.
- Until then Claude Code carries everything: Sonnet subagents, at most 3 at a time.

## Commands to verify
```bash
cd ~/Documents/benelabs/llms-from-zero && npm run build          # zero warnings expected
git worktree list                                                 # the WIP branches above
~/.agents/bin/agy-gpu check                                       # GPU free, lock free
colab usage                                                       # balance ~199.96, no CLI sessions
python3 build/merge_make_props.py <branch>                        # on make-props.py merge conflicts
```

## Open questions for the operator
- None blocking. The operator should disconnect their own browser Colab CPU runtime when done
  (it was the only active assignment).
