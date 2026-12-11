# Rule-6 code review: M2 sparse training calls + M1 answer-weight hook

Date 2026-12-12. Reviewer: independent agent (one pass, rule 6). Code state: HEAD `M1 Stage A: answer-weight hook ...`
(2026-12-12) plus the uncommitted changes to `src/qtl/train.py`, `src/qtl/data.py` and the untracked
`experiments/20261212_halt_revision/m2/`. No GPU job or training was run; CPU checks only (pure functions on the
cached answers, both `PYTHONHASHSEED=1` and `2`). `hc.load_fixed_cohort` could not be called on this machine
(`missing baseline features in train` for HateMM), so the splits were read with `hate_common.data.load_split` +
`gt_arrays` in the same order as `load_fixed_cohort` builds them.

## Verdict: PASS

No bug found that changes the M2 replay numbers or the M1 Stage A numbers. Three items below need a decision or a
wording before the results are interpreted (F1 counting scope, F2 sampling strata, F3 trial count); none of them is a
train/val/test leak.

## Findings

### F1 (counting, check e/b) — validation reads inside `evaluate()` are not in `summary["vlm_calls"]`
`src/qtl/train.py:494` adds only the per-epoch checkpoint-selection questions to `val_asked`. After training,
`evaluate()` (`train.py:590`, `:604-606`) runs the policy on the validation videos at `max_calls = 32` for the greedy
trajectory and, with `first_level: "validated"`, for every depth d = 1..5; `train.py:624-625` picks d per budget with
validation labels and `train.py:668` calibrates the adaptive thresholds on the full validation trajectories. These
are policy queries, but none is counted (`train.py:525-530`).
- Effect on results: none on the replayed checkpoints (model, chain, prior weight are fixed before `evaluate()`).
  They do set `summary["test"]` at 8 calls, which is the Optuna objective, so they influence which hyper-parameters
  TPE samples in trials 10-19.
- Effect on the claim: `val_union` is the validation call count of "weight fit + checkpoint selection" only. Stated
  as "all validation answers the pipeline read" it is too low (up to 6 trajectories x 32 calls per validation video).
- Minimal fix (either): (i) word the count as above; or (ii) in `evaluate()` collect
  `{(v, n) for d in traj for v, r in traj[d][0].items() for n in r["asked"]}` and report it as a separate
  `val_eval_calls` entry in `summary["vlm_calls"]`.
- Same remark for `m2/replay.py:78-83`: it runs the official policy on validation at 32 calls for the reported
  validation metrics; not counted anywhere (reporting only, no selection in the stated protocol).

### F2 (check d) — `sparse_keys` stratifies by node length, which is finer than tree depth
`src/qtl/data.py:170-173`. In `qtree.tree` a node splits at `a + (b - a) // 2`, so one depth has up to two lengths
(floor / ceil of T / 2^d). Measured on the cached training nodes (all >= 4 s): no length occurs at two depths, but a
depth is split into two strata whenever its nodes have two lengths. Mean strata vs mean depths per video (root
excluded): HateMM 7.6 vs 4.4, HateClipSeg 10.1 vs 5.9, DeHate 6.4 vs 3.9.
- Effect: a round takes one node per (depth, length) group, so depths with two lengths get two picks per round and
  the rarer length of a depth is over-sampled. Still label-free, still <= k, and train.py and replay.py use the same
  function, so results are internally consistent; the sampling is just not "one node from each tree depth in turn".
- Minimal fix: group by depth, e.g. `tr = qtree.tree(_T[v]); by_len.setdefault(int(tr["depth"][tr["index"][ab]]), [])`
  and order the levels by depth; or keep the code and describe the sampling as length-stratified.
- Other properties verified: never more than k nodes (k = 4, 8, 16, three corpora); the root is always kept when the
  video has any cached node; fewer than k only when the video has fewer cached nodes (mean kept at k = 8:
  HateMM 7.65, HateClipSeg 8.00, DeHate 7.27); one HateMM training video has no cached node (empty set, as in the
  baseline); identical output on repeated calls and across hash seeds.

### F3 (check f) — trial count is decided by the first trial's time
`src/qtl/search.py:109-113` (budget rule) with three seeds sharing one GPU (`m2/launch/sbatch_search.sh:21-29`). The
baseline searches all have 20 trials (first trial 389-2869 s). If an M2 first trial exceeds 3600 s the budget becomes
5 and "best trial per seed by test" is best-of-5 against best-of-20. `replay.py:48` only checks that the number of
checkpoints equals `budget.json`. Check `budget.json` = 20 after the first trial of every (corpus, seed), DeHate first.
No code change needed.

## Checks that passed

**(a) `train_calls = 0, val_calls = 0`.** `keep = val_keep = None`, `answers_wfit is answers`, `sparse_keys` not called
(it has its own `RandomState`, so no global RNG is consumed either way). Added work: `val_asked` bookkeeping and the
`summary["vlm_calls"]` entry. Training, checkpoint choice and evaluation are unchanged.

**(b) Readers of answers under `EXTRA_DEFAULTS` of `m2/search.py`** (objective "tree", `answer_model`
"anchored_shared", `prior_weight` "loc", `first_level` "validated", no `eval_table`, no `answer_offset`, no `refit`,
`query_level` 0):

| Reader | Split | Kind |
|---|---|---|
| `data.load_answers` level edges (`data.py:210-212`) | train | kept nodes only (jsonl `split == "train"` equals `ids["train"]` on all three corpora, 0 mismatches) |
| `train_obs` (`train.py:266`), `ta` (`:276`), `loglen` (`:278`), `fit_anchored_shared` (`:299`), loss (`:429-451`) | train | kept nodes only |
| `pweight.fit(..., answers_wfit, ...)` (`:489`) | val | kept validation nodes only, counted (`val_weight_fit_nodes`) |
| `ev.run` per epoch (`:490`) | val | policy query, 8 calls, counted (`val_policy_distinct_calls`, all epochs) |
| `evaluate()` `ev.run` val (`:590`, `:605`) | val | policy query, 32 calls x depths 0-5, NOT counted (F1) |
| `evaluate()` `ev.run` test (`:592`, `:605`) | test | policy query (protocol: test-selected search) |
| `vlm_verdict.load_verdicts` (`:687`) | test | old verdict cache, `silent_group` analysis only |
| `m2/replay.py:81` | val, test | policy query, 32 calls (val not counted, F1) |

Not reached under this configuration: `ev.run` on training videos (`objective == "posterior"`, `:392`),
`fit_validation_answer_model` (`eval_table`), `refit_answer_model`, `answer_offset.fit_offset`. No full-tree read of a
dropped training node or of a non-kept validation node for the weight fit remains.

**(c) `replay.py` vs training.** Same call `sparse_keys(corpus, "soft_both", ids["train"], train_calls, seed)`
(`train.py:241`, `replay.py:56`); one `RandomState(seed + 7919)` consumed in `ids["train"]` order; `ids["train"]` is a
list in file order, identical across processes. Level edges come from `load_answers(keep=keep)` in both;
`checkpoint.load_trial` recomputes `loglen` over `answers[v]` for `ids["train"]`, which are the kept nodes, as
`train.py:278`. Validation / test videos keep the full cache in both (verified: node counts unchanged). `val_calls` is
not needed at replay (the weight is read from the checkpoint). Remark: `replay.py` hard-codes `"soft_both"`, 8 levels
without asserting `cfg["answer_source"]`; correct for `EXTRA_DEFAULTS`.

**(e) Counts.** `train_nodes` and `val_weight_fit_nodes` count kept nodes including unanswered ones (there are none:
0 `None` answers in train + val on the three corpora, so `val_union` built from `observed()` is exact).
`val_policy_distinct_calls` = distinct (video, node) over all epochs, not only up to the chosen epoch: correct as
"what was read". Scope limit: F1.

**(f) Comparability.** Search space, `EXTRA_DEFAULTS` (plus the two new keys), trainer entry (no `model_factory`,
backbone "macil") and replay policy call are the same as `search_first_level.py` / `replay_all.py`; budget indexing
`min(B, len(scores) - 1)`, 6-decimal rounding and `hc.frame_metrics` are the same. Shared code changed since the
baseline searches (2026-11-10) only by default-off switches (`s_head`, `per_video`, `ll_weight`, wave policy).
Differences that are the intended treatment: level edges and length standardisation come from the kept nodes (e.g.
HateMM top edge .989 vs .915, log-length mean 2.91 vs 2.19). Open point: F3.

**M1 hook (`cpolicy.run_batch`, commit 36005a7).** With `ll_weight=None` the only executed additions are two unused
lists and the `wave_id` increment; the `elif ll is not None` branch is the old code. With a weight function the rows of
all answered nodes of the video are rewritten from the stored unweighted rows after every answer (no compounding);
unanswered nodes stay 0. `wave_id` increments exactly where the wave policy resets `nest`, before the node of the new
wave is chosen, so each answer carries the wave it was asked in. In the replay files of the baseline the first question
is the root in 0-10 % of test videos, so wave 0 is normally a set of disjoint nodes, not the root alone. With
`ll_weight` the `llr` / `cnt` accumulators are not updated; they are read only for `fusion != "tree"`, not used here.

**`m1/stage_a.py`.** `make_weight`: kish, pow, wave, wavegeo, replace compute what their comments say. `fnorm` computes
"mean over the node of 1 / cover" as written; the per-second total weight is then 1 only on average over a node, not
for every second (root + one half-length child: totals 1.25 inside the child, .75 outside) — wording only.
`select_trials` reads budget "8" of `runs/20261130_dynamic_query/replay` and resolves the absolute trial paths to this
checkout correctly. Metrics: same indexing, rounding and `hc.frame_metrics` call as `replay_all.py`; `max_calls =
100000` does not change the trajectory (the wave policy and `frame_eig_chain` do not read the budget), and the "full"
entry is the posterior after every queryable node (`len(scores) - 1`). `video_roc_pG` and `pos_only_ap` are sklearn
diagnostics, labelled as such.
