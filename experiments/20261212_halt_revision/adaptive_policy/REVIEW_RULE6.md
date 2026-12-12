# Rule-6 code review: adaptive-policy study (2026-12-12)

Reviewer: one independent agent (general-purpose, model fable), read-only, once, before the all-60-trial comparison.
Scope: `ap_common.py`, `policies.py`, `replay.py`, `ap_tables.py` (then `summarize.py`), `diagnose.py`,
`ap_tables_diag.py` (then `summarize_diag.py`), `launch/run_lab1.sh`, at the code state of commit "round 2 candidates".
Checks the reviewer ran: a toy replay through `cpolicy.run_batch` (random priors, answer model, answers) and
`trial_sets` on the local replay files. Full replays cannot run on the review machine (no backbone features).

**Result: no blocking finding.**

Confirmed by the reviewer: anytime runs equal the prefixes of the 16-call run; K-specific policies run with budget K;
`pack` stores exactly the evaluator's rounded scores; `halt`, `oneshot`, `uniform` are argument-identical to the
controls; `terms()` reproduces `cpolicy._frame_eig_chain`; no policy registered without labels reads ground truth,
labels or unasked answers; the stopping threshold uses validation scores only; `Look2` equals a naive recomputation
(6e-17); `realised()` equals the posterior after actually asking the node; `_kish(0.5)` equals m1's `kish:0.5`; O / V /
ALL trial sets equal the controls' and m1's rules; the bootstrap pairs videos across seeds and policies and its W-AUC
equals the evaluator's macro.

Notes (caveats, recorded in README section 6):
1. `diagnose.py` must run DeHate's three seeds in one process (`JOBS="... dehate:234,2025,3407"`), otherwise
   `ap_tables_diag.py` silently drops DeHate. Done that way in every diagnosis run.
2. Uniform asks fewer than K windows on short videos (as in the controls); the margins against Uniform are not
   equal-call comparisons. The calls column is printed in every table.
3. `halt_stop` / `oneshot_stop`: the test mean number of calls is not forced to K; the stopping statistic is the score
   of the question actually asked (under the wave plan the best non-nested one; for One-shot the initial score).
4. Protocol (i): the bootstrap interval is conditional on the selected trials (selection is not resampled).
5. `diagnose.avg` would mis-average table E's P(G) bins if a bin were empty for one seed. Not fixed; table E is
   read as indicative.
