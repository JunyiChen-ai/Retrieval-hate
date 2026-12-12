# Independent code review (rule 6), 2026-12-13

Reviewer: a separately spawned agent (Claude Fable, read-only, no access to the author's conclusions). Scope: all
files of `experiments/20261212_halt_revision/answer_model3/` at the commit "kind ordf ... suffix v", plus
`src/qtl/ctree.py`, `cpolicy.py`, `qtree.py`, `policy.py`, `checkpoint.py`, `prior_weight.py`, `data.py` and
`hc.load_fixed_cohort` / `hc.frame_metrics`. The reviewer also ran four in-memory numerical checks on synthetic
inputs: `am3.neg_branch` against enumeration of all chain paths (T = 5, 7, 9; agreement 1e-15), the `m0` gradient
against enumeration, `mixpolicy.Inference` (K = 4, node potentials, unequal lengths) against `ctree.marginals_mix`
(identical), `frame_eig_mix` with K = 1 against `cpolicy._frame_eig_chain` (1e-16). It did not run
`replay.py --check` (run by the author on uoa-lab3: identical question sequences on all test videos of the seed-234
O trials of the three corpora).

**Verdict: no blocker. No test label reaches any fit.**

## 1. Labels

| fit path | split | labels |
|---|---|---|
| `fits.neg_train` -> `am3.fit_stage1` | train | video label 0 only |
| `fits.labelled` -> `am3.fit_stage2_lab` | validation, hateful videos | validation per-second labels (mode L; the only place a fit asks for node states) |
| `fits.free` -> `chunks_for` / `evidence` / `fit_free` | validation | none |
| `ckw` -> `prior_weight.fit(mode="joint")` | validation | none |
| `fits.video_calibration` (suffix v) | validation | validation video labels |

Test labels are read only in `common.evaluate` / `common.calib` and in the diagnostic scripts (`fits.heldout` via
`fit_report.py`, `fit_bumps.py`, `diag.py`, `probe.py`, `explore.py`). `mixpolicy.run_batch` has no label argument and
reads an answer only for the node it just asked. Level edges and the length standardisation come from training
answers.

Notes of the reviewer: trial set O is checkpoints selected by test AP + ROC (inherited; only V is free of test
selection); validation metrics of any L or v variant are in-sample; choosing among the variants from the test tables
is selection on test, outside the code.

## 2. Findings and what was done

| severity | finding | action |
|---|---|---|
| should-fix | labelled and stage-1 fits integrate the class on 41 points (15 for `ordf` stage 1), `fit_free` and inference on the model's C points; `ord9L` against `ord9U` differ in grid as well as in labels | docstring corrected; stated in README section 2 (9 against 41 points: .004 to .015 log-likelihood per answer) |
| should-fix | `tables.py` without `--variants` also globbed `*.probe.json` and crashed | fixed |
| should-fix (diagnostic) | `fit_report.py` level means / `fits.heldout` are wrong for `ordf` (unshifted states; runs ignored) | `fit_report.py` now refuses `ordf`; no `ordf` number of the README comes from it |
| note | `ordf` stage 1 uses the first 450 non-hateful training videos and refits tau, beta_0, sigma_0 | stated in the code (`fits.NEG_CAP`) |
| note | `<spec>L` without w uses the checkpoint's saved (a, b, c), estimated under the checkpoint table; `ck` against `...Lw` changes two things | README section 4 reports `w` and `v` as separate attempts, with `ckv` as the control of `v` |
| note | adaptive minus Uniform is not at equal call counts (Uniform uses fewer calls on short videos) | mean calls given in README 4.1 |
| note | `evidence` does not assert the zero-inflated chain (mixpolicy does); single L-BFGS call without convergence flag; a hateful validation video with all-zero labels gets state 1 on every node; `mk` clipped to [0, 1] (1e-16) | left as is |
