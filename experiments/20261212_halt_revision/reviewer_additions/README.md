# Reviewer additions (2026-12-12): budget-matched dense baseline, input tokens, state-specific length slope

Three additions asked for by reviewers of the HALT paper. Host of every run is written in its log / result file.
Status of each part is in its section; numbers are transcriptions, the source file is named with every table.

- Part A: `../e2_same_vlm_dense/dense.py --uniform 8` (code), runs in `runs/20261212_halt_revision/e2_same_vlm_dense/`.
- Part B: `b_tokens/` (code), `runs/20261212_halt_revision/reviewer_additions/b_tokens/`.
- Part C: `src/qtl/train.py` option `length_slope`, `c_state_slope/` (launcher, table, diagnostic, review),
  `runs/20261212_halt_revision/reviewer_additions/c_state_slope/`.

## Part C. State-specific length slope in the answer model (written before the search)

### C.1 Model
Method (revision 7, shared slope): the answer o of a node with state z (z = 1: the node contains a harmful second)
and length feature u (standardised log length) has P(o = l | z, u) = softmax_l(theta_{z,l} + omega_l u), one slope
vector omega for both states. theta_0 and omega are fitted before training on all nodes of the non-hateful training
videos (every node is z = 0), theta_1 on the roots of the hateful training videos (z = 1 by the video label) with
omega fixed (`src/qtl/qtree.py fit_anchored_shared`); the table is then frozen.

Variant (`length_slope: "state"`): P(o = l | z, u) = softmax_l(theta_{z,l} + omega_{z,l} u). State 0 keeps its fit
(theta_0, omega_0 as above, frozen). State 1's row (theta_1, omega_1) starts at the shared fit (omega_1 = omega_0) and
is learned jointly with the network by the answer term of the training loss, -log P(all cached answers of the video |
G = Y, x) / n_answers, the exact marginal likelihood on the tree; only hateful training videos give it gradient
(checked in `c_state_slope/REVIEW_RULE6.md`). It uses the learning rate `lr_answer` of the chain (already in the
search space). No new method hyper-parameter, no label other than the video label. The intercept theta_1 is learned
together with the slope: with a slope of its own, the state-1 intercept fitted under the shared slope is no longer the
maximum-likelihood one.

### C.2 Can a state-specific slope be identified under weak supervision?
State 0 poses no problem: every node of a non-hateful video is z = 0 and node lengths vary within each video, so
(theta_0, omega_0) are a plain multinomial regression. For state 1 the only nodes with known state are the roots of
hateful videos; there the length varies only between videos (video duration), so a slope fitted on roots alone mixes
the effect of length with how duration relates to content (this was the reason for the shared slope, docstring of
`fit_anchored_shared`). Below the root the state of a node of a hateful video is latent, and its answer is a mixture
(1 - q_n) P_0(o | u_n) + q_n P_1(o | u_n), q_n = P(z_n = 1 | G = 1, x).
What identifies omega_1 in the marginal likelihood:
1. P_0 is known (fitted on non-hateful videos; this assumes hate-free parts of hateful videos answer like non-hateful
   videos, the assumption the method already makes).
2. The tree constraint: a positive node has at least one positive child, the root is positive. For a positive parent
   with children (L, R) the joint table of (o_L, o_R) has 8 x 8 - 1 = 63 free cells, the model has 7 free state-1
   level probabilities per child length plus 2 mixing weights; with P_0 known and P_1 different from P_0 this is
   generically identified without knowing the prior. The linear-in-u form ties all lengths to 2 x 7 numbers.
3. In practice the mixing weights q_n are not free either: they come from the network and chain trained at the same time.
Limits (stated here, before the result): (i) identification rests on answers being independent given the node
states; nested answers are correlated beyond that (M1), which can be absorbed by omega_1; (ii) the slope and the
prior can trade off: a low answer on a short node of a hateful video is explained either by z_n = 0 or by a state-1
table that approaches P_0 for short nodes (answers of short nodes then carry less evidence); the likelihood alone
does not prefer the first; (iii) no pseudo-count regularises the joint step. So omega_1 is identified by the model
structure, weakly, not by observed states. Whether it helps is an empirical question answered by C.4/C.5.

### C.3 Protocol (identical to the shared-slope runs except the option)
- Search: `m2/search.py` (revision-7 first-level search: answer_source soft_both, node_prior, answer_model
  anchored_shared, length_term, prior_weight loc, first_level validated) with
  `--extra-config '{"train_calls": 0, "val_calls": 0, "length_slope": "state"}'` (dense training calls).
  Optuna TPE, sampler seed = training seed, seeds 234 / 2025 / 3407, one study per corpus and seed, 20 trials if the
  first takes <= 1 h (rule 7), objective = test (pooled AP + pooled ROC) / 2 at 8 calls. Search space unchanged, same
  for the three corpora (`src/qtl/search.py sample`): lr log-uniform [1e-4, 1e-3], lamda_cma uniform [0.5, 2.0],
  dropout uniform [0.1, 0.5], lr_answer log-uniform [1e-4, 1e-1] (now also the rate of theta_1, omega_1).
- Replay of the official policy on every trial's checkpoint: `m2/replay.py` (cpolicy.run_batch
  order="frame_eig_chain", plan="wave", unified evaluator, scores rounded to 6 decimals).
- Launcher: `c_state_slope/launch/sbatch_search.sh` on uoa-lab1 (partition local-sc474397); DeHate at most two seeds
  per GPU job.
- Reading (both arms): per seed the trial with the highest test (AP + ROC) / 2 at K = 8 in the replay; K = 16 = the
  same trial at 16 calls; 3-seed mean ± population standard deviation (`c_state_slope/summarize.py`). Reference =
  the same reading of `runs/20261130_dynamic_query/replay/` (shared slope; checkpoints of
  `runs/20261110_prior_weight/search_first_level/`). The trial is selected on test in both arms (project protocol,
  rule 7: development-time upper measurement); the validation-selected trial is printed too.
- Diagnostic (`c_state_slope/diag_loglik.py`, CPU): mean held-out log-likelihood of the test answers under each
  arm's selected answer table, by true node state (from per-second test labels, used to measure only) and node-length
  bucket.
- Code review (rule 6): `c_state_slope/REVIEW_RULE6.md`, PASS, one guard added.
