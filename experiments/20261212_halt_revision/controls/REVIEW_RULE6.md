# Rule-6 code review of the reviewer controls (2026-12-12)

One independent agent (Claude Fable, general-purpose, read-only) was given the diff (`src/qtl/cpolicy.py` change +
`controls/common.py`, `run_controls.py`, `enum_exp.py`, `launch/run_controls_lab3.sh`) and a description of the method
and of the intended variants, not any result or conclusion. Besides reading the code it ran a CPU check on 6 synthetic
videos (T = 3 … 101, random answer model, closed zero-inflated chain, node potentials, about 5% missing answers).

**Verdict: no bug that changes a reported number.** Six points on how the numbers may be read; what was done:

| # | finding | action |
|---|---|---|
| 1 | `c1` (a, b kept, c = 1) and `noweight` (no weights) are the same run: all 180 revision-7 checkpoints have fitted a = 1, b = 0 | `noweight` removed from the launch script; README reports one control "c = c* versus c = 1" and states a = 1, b = 0 |
| 2 | Agreement statistics of experiment 2 include steps with 1–3 candidates, where top-1 / top-3 agree by construction | `summarize.py` reports top-1 on steps with ≥ 2 candidates and top-3 on steps with ≥ 4 candidates (from `steps.npz`), Spearman on ≥ 3 |
| 3 | The 5 random draws used the same generator stream on the three seed checkpoints (5 distinct question sets per corpus, not 15) | the training seed was added to the generator key before the runs |
| 4 | `uniform8` / `uniform16` ask fewer than K questions on videos shorter than 32 s / 64 s | README reports the `_fill` variants next to them and the mean number of calls of every row |
| 5 | The joint one-shot plan may hold fewer than K nodes also when a parent's score exceeds the sum of its children's | docstring and README describe it |
| 6 | Tempering through `ll_weight` changes the posterior, not the predictive distribution inside the question score | stated in the code and README ("tempered posterior, untempered question score") |

Checked and found correct (reviewer's list, shortened): the default path of `run_batch` / `_frame_eig_chain` is
unchanged (`halt_callable` equals `halt` exactly on the synthetic set; length-sorted batching equals unsorted); the
callable receives this step's posterior, the masked candidates and the right offsets; OneShot caches the pre-call
score of every queryable node and indexes it by candidate position; `_plan_disjoint` arguments and the bonus; Random
goes through the same wave masking; uniform node sets are one full tree depth, all queryable, and exactly the
`allowed` set is asked; enumeration indexing (replicated forest rows, `table[ii, :, oo]`, prior weights already in
`x.S / x.G / x.PHI`, `P(o | D)` from `x.w`; martingale deviation 8.6e-9 on the synthetic set; driving with `enum_chain`
reproduced HALT's trajectory there); `common.evaluate` (evaluator on 6-decimal scores, `scores[k]` = after k calls,
ECE / NLL formulas, diagnostics labelled); `o_trials` = `m1/stage_a.py::select_trials` tag O; `temper_1.0` equals
`halt` exactly; `kw.setdefault("prior_weight", w)` keeps an explicit `None`; launch script is CPU only and writes
only under `runs/20261212_halt_revision/controls/`. Monitoring note from the reviewer: the launcher prints `ALLDONE`
even if a process failed, so the per-log `DONE` lines and `Traceback` are what to check.
