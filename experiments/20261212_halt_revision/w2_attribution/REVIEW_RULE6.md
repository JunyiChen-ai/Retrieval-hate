# Code review before the full run (rule 6) — W2 attribution, 2026-12-12

Reviewer: independent agent (Claude Fable, fresh context, read-only), given `common.py`, `run_replay.py`,
`answer_dists.py`, `launch/run_w2_lab3.sh` and the reference code (`m1/stage_a.py`, `controls/common.py`,
`controls/run_controls.py`, `src/qtl/{cpolicy,policy,data,checkpoint,qtree}.py`). Nothing had been run except an
import check and unit checks of the pure helpers on synthetic input.

Verdict: **OK to run, no blocker.**

Checked and found correct: trial sets (O / V), loading, prior weights, batching, policy arguments and the evaluator
call are those of `m1/stage_a.py`; `nowave` equals the controls' definition; labels enter only the resampled answer
sets and the diagnostic statistics; the evaluator is untouched and no AP / ROC / within-AUC code is rewritten (sklearn
is used only for video ROC of P(G) and positive-only AP, as in `stage_a.py`, and for node-separation AUCs in
`answer_dists.py`); A1 / A4 permutation indexing, A2 table rows (`po_s[qpos[index[(a, b)]], state]`, state 1 = the
duplicated state-0 row for `n_state = 2`), answer format (`np.array([level])`, None kept); levels 0..7 consistent with
`soft_both` 8 levels; pair masks, coverage and the symmetrised Pearson; table / LLR indexing in `answer_dists.py`; no
crash path found; the launch script writes only inside the run directory.

| # | severity | finding | action |
|---|---|---|---|
| 1 | should-fix | `real` / `kish` cannot equal m1 bit for bit: m1 ran on GPU (`--device cuda`, 4 threads), this run is CPU, 1 thread. On existing outputs (m1 `base` vs controls `halt`, lab3 CPU, same trials) the differences are 1e-8 to 5e-6, one case 1.2e-4 (DeHate seed 2025 trial 14, K = 64: one question choice flipped) | the reproduction check is reported as the largest absolute difference (`summarize.py`), not as exact equality |
| 2 | operational | lab3 behind, directory untracked, no README | committed and pushed before launch; README written with the results |
| 3 | should-fix | A3 groups had no hateful-fraction bin, so it also shuffled answers between low- and high-fraction hateful nodes; docstring wrong for short videos | fraction bin added to the A3 group key; docstring corrected (still removes within-group position information: stated) |
| 4 | should-fix | A1 / A2 / A4 also remove the dependence between a video's answers and its own prior, not only answer–answer dependence | stated in the docstrings and README; arm A5 added (A1 with strata also split by the tercile of the video's prior P(G) within its label class) |
| 5 | should-fix | A1 minus A4 was not paired (different random streams) | one generator per (resample index, stratum), shared by A1 and A4: state-0 and state-2 strata get identical permutations |
| 6 | minor | recalibration slope: undamped Newton could overshoot | step halving on the loss; returns None when not converged |
| 7 | note | residual correlations are pooled over pairs, so at 64 / full budgets long videos dominate | stated in the README |
| 8 | note | `answer_dists.py` uses the answers' T, `run_replay.py` the features' T | assertion added in `run_replay.py` that they are equal for every validation / test video |
| 9 | note | small-stratum fallback could still leave small strata; only share under 5 recorded | share of state-2 rows without fraction bin also recorded |
| 10 | note | with `n_state = 2` the two LLR columns in `answer_dists.py` are equal | kept (harmless) |
| 11 | note | possible NaN in JSON | guarded |
