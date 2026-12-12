# Rule-6 code review: learned value of a query (2026-12-13)

**Verdict: PASS with notes.** No bug found that changes an observation or a conclusion. Five notes, none blocking.

Scope: `lv.py`, `lv_run.py`, `lv_fit.py`, `lv_agree.py`, `lv_tables.py`, `launch/run_cpu.sh`, and their use of
`../adaptive_policy/{ap_common,policies}.py`, `../controls/{common,run_controls}.py`, `src/qtl/{cpolicy,ctree,policy,
qtree}.py`. Method: reading, plus toy `cpolicy.run_batch` runs on the local machine (random priors with node
potentials, random answer model with length term, closed zero-inflated chain, prior_weight (1, 0, 0.6), 10 and 90
videos, i.e. one and two batches of 64) and a count over the cached `soft_both` answers of the three corpora.
Full replays were not run (no backbone features on this machine).

## Confirmed

1. `lv.lookahead` (lv.py:54-80). Row of the chosen candidate equals what `run_batch` computes at the next step:
   scores, P(G = 1) and all node marginals, max difference 0.0 on the toy runs for behaviours halt / random /
   ref_kish / dll. Same `asker.loglik` row, S / G / PHI already scaled by prior_weight, slices `off:off+nn`,
   `Forest([T]*B, T)` node order = video-major so `reshape(B, nn)` is right.
2. `lv.VideoRef` (lv.py:88-115). `q_kish` equals the final scores of `run_batch(ll_weight=_kish(0.5),
   ll_weight_scope="all")` with every node asked; `q_fine` equals `run_batch(allowed=fine cover)`; both max
   difference 0.0. The finest cover is disjoint, covers [0, T), is queryable and is the deepest such depth for every
   T in 4..299; empty for T < 4. A3 is indexed by node id.
3. `lv.targets` (lv.py:140-162). All targets are "larger = better". `held_all` / `held_fine` equal brute-force
   evidence ratios (difference 6e-15); asked nodes and the candidate are excluded; marginals indexed by `q`.
   `vid` reads only the video-level label.
4. `lv.Feat` (lv.py:188-289). Features are unchanged (difference 0.0) when the answers of all never-asked nodes are
   replaced and the video labels flipped, along the same trajectory: no label, no unasked answer, no leak of the
   candidate's own answer. Step-0 cache (pG0, p0, m0) equals the prior of the video computed alone, also with two
   batches. Ancestor / parent / sibling / descendant / disjoint / coverage features equal a brute-force
   recomputation from the asked list (differences at float32 precision).
5. `lv.Probe` (lv.py:293-339). `chosen` equals the node `run_batch` asks under plan="wave" (all behaviours);
   "random" is reproducible from (20261213, seed, trial number); rows without per-second labels have NaN realised
   gains. `gt` of `load_fixed_cohort` has only val / test keys, so training rows are always NaN, and lv_fit.py:38
   asserts it.
6. `lv_run.py`. halt / oneshot / uniform take `P.REG[...]` unchanged (same arguments as adaptive_policy; anytime
   runs with 32 instead of 16 calls, which does not change the first calls). K: one 32-call run evaluated at
   4 / 8 / 16 / 32; uniform one run per K; orc_ / rec_ 16 calls, K = 32 skipped. Metrics only from `C.evaluate`
   (`hc.frame_metrics`). `Corp`: subsample fixed by a constant seed, Store and priors built for `self.vids`, the
   answer-model length normalisation still uses all training ids. Scorer path = corpus / seed_trial / variant.
   Cohort: 0 val / test videos without answers in the three corpora, so `Corp` = `C.Corpus` on val / test.
7. `lv_fit.py`. Group ids are offset per file; `group_z` equals the stated formula; the fit sees only `F` and one
   `TG` column; round-2 file name `rec_lv-<model>.<target>.<norm>.r1` matches what lv_run.py:73 writes.
8. `lv_agree.py`. Grouping by group id, step filter, Spearman, chosen / mean / best, hateful flag = meta column 6
   (video label) are as described; candidate sets with NaN realised gain are skipped.
9. `lv_tables.py`. Margins, selection statistic and acceptance follow README section 0 step 4 (K = 8: min over
   both baselines and three metrics >= 1.0 and AP / ROC vs HALT >= -0.3; K = 4 / 16: >= 0 on all three metrics).
   Terciles: scores are stored in `cp.vids` order, which equals `ids["test"]` order (no video dropped), and
   T = len(gt) for every val / test video, so the per-video split is aligned.

## Notes (not blocking)

- N1. lv.py:356-362 with lv.py:26. Training rows cover steps 0-15 (`REC_CALLS = 16`); the `lv:` policy is run for
  32 calls. The K = 32 column of a learned scorer is outside the range of `step`, `n_asked` and coverage features it
  was fitted on. Acceptance uses K = 4 / 8 / 16 only. Fix if K = 32 is to be reported as a result: record 32 calls
  on the training split, or mark the K = 32 column as extrapolation in the table.
- N2. lv_tables.py:170. `np.split` by `cumsum(ln)` has no check that the stored score vector has `ln.sum()`
  entries. Aligned today (see 9). Fix: `assert len(z[f"s{a.K}"]) == ln.sum()` before the split.
- N3. lv.py:104-113 and lv.py:133-137. Nodes whose cached answer is None would be counted in the kish coverage
  (run_batch counts only answered nodes) and would not be recognised as asked by `asked_nodes`. The `soft_both`
  caches have 0 None and 0 missing answers on the queryable nodes of train / val / test in the three corpora, so
  there is no effect. Fix only if another answer source is used: restrict `a, b` to answered nodes in VideoRef.
- N4. lv_tables.py:102-113. `select` lists every non-rec policy found under `val/` (baselines and `orc_*` too).
  The variant must be chosen among the `lv:` rows only; `orc_*` read unasked answers (and labels for orc_dll).
- N5. lv_tables.py:136-141. Criteria are tested on unrounded differences while the cells show one decimal: a cell
  printed "+1.0" can be "NOT met" (e.g. +0.96). Behaviour is the stricter one; no change needed.

Scratch files of the toy checks: `/tmp/claude-135258174/-home-jehc223-Retrieval-hate/754ded82-72ee-40eb-8359-bc482d6f6dbc/scratchpad/review6/`
(`toy.py`, `toy2.py`, `ans.py`); nothing written under `runs/`.
