# Rule-6 code review: `length_slope: "state"` (reviewer additions, part C)

Date: 2026-12-12. Reviewer: independent agent (Agent tool, model fable, one pass, rule 6). Scope: the then uncommitted
diff of `src/qtl/train.py` and the files `c_state_slope/{launch/sbatch_search.sh, summarize.py, diag_loglik.py}`.
Review only: the reviewer edited no file and ran no training or GPU job. The report below is the reviewer's text.

**Resolution of finding 1 (same day, before the jobs were submitted):** `summarize.py` computes the difference
state - shared only when both arms have the same number of trials for every seed (otherwise it prints the mismatch
and records `trial_count_mismatch`); `diag_loglik.py` asserts the same. DeHate runs with at most two seeds per job.

---

**Verdict: PASS.** No bug found that changes the experimental observation or conclusion. One conditional asymmetry in
the comparison is listed below; it is a guard to add, and it does not block the launch.

## Findings

1. **`c_state_slope/summarize.py:34-39` (and `diag_loglik.py:90-91`): the trial count per seed is printed but not
   required to match between arms.**
   - What is wrong: the reference arm has 20 trials for every corpus and seed
     (`runs/20261110_prior_weight/search_first_level/*/seed*/budget.json`, and 20 replay files each). The new arm gets
     5 trials if its first trial takes more than 1 h (`src/qtl/search.py`). The DeHate reference first trials took
     2073-2869 s, so three DeHate seeds on one GPU or a slower node can cross 3600 s.
   - A second route to the same problem: `summarize.py` run while a replay is still writing reads whatever
     `trial*.json` files exist, because `m2/replay.py` writes one file per trial.
   - Effect: each seed's number is the best trial on test, so best-of-5 against best-of-20 biases the
     "state - shared" delta downwards for the new arm.
   - Minimal fix: in `summarize.py`, compute the delta only when `ps[s]["n_trials"]` is equal in both arms for all
     seeds (otherwise print the mismatch); the same assert in `diag_loglik.py`. Keep DeHate at no more than two seeds
     per job, as the launcher header already says.

No other findings.

## Checked and found correct

**1. Gradient and optimizer (`train.py:321-336, 385-396, 451-474`)**
- Under "state", `am.loglik` (line 465) is built with graph; `A3.index_put` keeps it. `ctree.log_evidence` returns the
  label terms `l1, l0` from the pass with zero answers, so `loss_g` has no path to the answer model.
- CPU check on a toy forest (real `AnswerModel`, `Chain`, `log_evidence`, same hooks, Adam):
  - gradient of `loss_g` w.r.t. theta is `None`;
  - an all-negative batch gives exactly 0 raw gradient on the state-1 row (`lo0` is the sum of column 0 only);
  - positive videos give non-zero gradient on theta_1 and omega_1;
  - the hooks zero the state-0 row in `.grad`, and after the Adam steps the state-0 rows are bit-identical to the
    start while state 1 moved.
- `keep[:, 1]` indexes the state axis of the `(N_CAT, 2, N_LEV)` tensor, which is correct.
- theta and omega enter the `small` group with `lr_answer` and the common cosine scheduler. There is no weight decay,
  so zero gradient gives a zero Adam update.
- Nothing else becomes trainable: `am.parameters()` is theta and omega only. CMAL uses `p_video.detach()`.
- Adam momentum can still move theta_1 on a step whose batch holds only negative videos. That is optimizer state from
  earlier positive batches, not gradient leakage.
- The lambdas capture `keep` by name; `keep` is not reassigned later in `train()`.

**2. Values used downstream**
- `qam is am` (no offset, no `eval_table`), so the per-epoch `pweight.fit`, `ev.run` and the final `evaluate` read the
  current parameters.
- No stale table: `policy.Asker` is rebuilt inside every `cpolicy.run_batch` call under `torch.no_grad()`;
  `prior_weight._chunks` calls `am.loglik` under `no_grad`; `Evaluator.trees` caches tree structure only.
- `best["am"]` is a deepcopy of the state dict at the selected epoch, restored at line 529 before `evaluate`, and
  written to `model.pth`.
- `checkpoint.load_trial` rebuilds the model with `length_term=True` and loads theta and omega with `strict=True`.
  `len_mu`/`len_sd` are recomputed from the same full training answers (`train_calls` 0, so `keep=None` in
  `m2/replay.py`). CPU check: the reload is identical.
- No re-fit path is active: "refit" and `answer_offset` are excluded by the new assert, and `eval_table` is None in
  these runs.
- No `.numpy()` on a tensor requiring grad: every use is under `no_grad` or `.detach()`. `load_trial` already produced
  a requires-grad answer model before this diff.
- The "state 0 moved" assert at lines 568-569 compares after the restore, which is the right place.

**3. Default path**
- With "shared", `state_slope` is False: the `small` list expression is the old one, no hook, no extra RNG draw, no
  extra summary key except `cfg["length_slope"]`.
- `search.py`'s known-key assertion passes because the key is in `DEFAULTS`; so does `train.main`'s unknown-key check.
- `load_trial` on old checkpoints fills the key from `DEFAULTS` and does not read it. `m2/replay.py` does not read it.
- Config of the new arm against a reference trial's `summary.json` cfg (all three corpora): apart from the four
  sampled scalars, the only differences are `length_slope`, the later-added default keys `s_head: True`,
  `train_calls: 0`, `val_calls: 0`, and `categories`, which `train()` forces to `[0]` for the soft source.

**4. Leakage**
- theta_1 and omega_1 receive gradient only from training answers and training video labels.
- Validation labels enter only the checkpoint criterion and the first-level depth choice, without gradient.
  `pweight.fit` is label-free.
- Test labels enter nothing before the final evaluation. The test numbers go through `hc.run_evaluator` in training
  and `hc.frame_metrics` in the replay.

**5. `launch/sbatch_search.sh`**
- Same entry points and arguments as `m2/launch/sbatch_search.sh`: `m2/search.py --corpus --seed --out-root
  --num-workers 4`, and `m2/replay.py --corpus --seed --src --out-root`. Only the extra-config, the output root and
  the task loop differ.
- `corpus[:seed,seed]` parsing is correct: `${task%%:*}`, default seeds when there is no colon, `tr ',' ' '`.
- `search.DONE` is touched only on return code 0. `search.py` raises when the number of complete trials differs from
  the budget, so that path writes `search.FAILED`.
- A failed search skips that corpus's replay and sets `bad=1`. Replay failures are collected per pid. The script exits
  1 unless everything succeeded.

**6. `summarize.py` and `diag_loglik.py`**
- Both arms go through the same `S.read` and `S.agg`: per seed the highest test AP + ROC at K=8, the same trial read
  at K=16, population std. Both replay roots have the same JSON layout (`budgets[K][split]`, `test_mean_calls`).
- Both replays use `order="frame_eig_chain", plan="wave"`, the saved prior weight, 6-decimal rounding and
  `hc.frame_metrics`.
- `diag_loglik.py`:
  - Level bins and length standardisation are those of training: `configure_source("soft_both", 8)`, train-quantile
    edges, `loglen` over all training node keys.
  - Column `2 * Z` of `[state0, state0, state1]` is the right one for each state.
  - Node state is `labels[v] == 1 and y[a:b].any()` on the 1-fps GT.
  - `trial_dir` re-roots the reference's absolute path correctly (`parents[5]` is the repo root) and handles the new
    arm's relative path.
  - The right checkpoint per arm is the "O" pick of each replay root.
  - The asserts confirm that the reference has one shared slope and that state-0 rows agree between arms.
- CPU check on the local data, all three corpora: `len(gt) == T` for every test video, every test video has its root
  key, no hateful test video lacks a positive second, and no non-hateful one has one. The "hateful roots" group is
  therefore scored under state 1 throughout.

## Not checked, and why

- No end-to-end run of `train()` with "state": training and smoke runs are forbidden, and the training features are
  not on this machine. The crash-freedom of the full path (the `summary["length_slope_fit"]` block, JSON dump) was
  read, not executed.
- Whether training on GPU reproduces the reference arm's shared fit to the last bit across machines: `diag_loglik.py`
  asserts `allclose` on the state-0 rows, which will catch a real difference.
- `reviewer_additions/README.md`, which the `train.py` comment cites as "part C", did not exist yet at review time
  (rule-7 documentation point: search space written before the search), outside rule 6.
- The uncommitted `src/qtl/cpolicy.py` diff of another task (callable `order`, `count` argument) was read only for its
  effect on this path: `_frame_eig_chain` is called without `count`, so it takes the unchanged "chain" branch, and the
  replay's `order` is a string.
