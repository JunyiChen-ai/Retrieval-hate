# Answer model 3: three node states and a per-video shared component (CPU replay, 2026-12-12/13)

Run on `uoa-lab3` (sc474398) and `uoa-lab1` (sc474397), CPU only, revision-7 checkpoints
(`runs/20261110_prior_weight/search_first_level/<corpus>/seed<s>/trial<k>/`), prior network frozen, cached answers
(`soft_both`, 8 levels), no VLM call, no training of the prior network. Code version: the commits of this directory
on `main` of 2026-12-12/13 ("Answer model 3: ..."). Outputs: `runs/20261212_halt_revision/answer_model3/`
(JSON / markdown copied to the local machine; `.npz` score arrays stay on the two hosts).

**Result in one paragraph.** The new answer model fits the cached answers much better than the checkpoints' table
(held-out test log-likelihood per answer -1.66 / -1.70 against -1.91 / -2.00 on HateMM, non-hateful / hateful videos),
but in replay it does not reach the target on any corpus: AP and ROC at K = 8 fall by 1 to 5 points against current
HALT, W-AUC rises by 0 to 3 points. The loss is entirely in the ranking of videos (video-level ROC of P(G = 1 |
answers)), not in the localisation inside hateful videos. No variant of the seven tried (section 4) is above both
baselines by 1.0 on three metrics on any corpus, so the 60-trial protocol (i) was not run. Section 6 says what this
shows about joint training and gives the training change.

## 1. Model

A video has T seconds, y_t in {0, 1}; G = 1 iff some y_t = 1. A tree node n (interval of u-standardised log length
u_n) has state s_n: 0 = node of a non-hateful video (G = 0); 1 = node of a hateful video with no hateful second;
2 = node with a hateful second. The answer o_n is one of L = 8 ordered levels. Every video has one latent standard
normal variable z shared by all its answers (the "class"), on a grid of C equally spaced points in [-3, 3] with
normalised normal weights; C = 1 means no shared component.

- kind `ord` (main): P(o_n <= l | s, z) = sigmoid(tau_l - eta), eta = alpha_s + beta_s u_n + sigma_s z, alpha_0 = 0,
  7 increasing thresholds tau. sigma_2 = sigma_1 by default (one offset per hateful video); option `s`: sigma_2 free.
- kind `tilt`: P(o_n = l | s, z) = softmax_l(theta_{s,l} + (beta_s u_n + sigma_s z) c_l), c_l = l / 7 - 1/2 (a free
  8-level table per state, as revision 6's offset model but with three states and a state-specific scale).
- kind `ordf`: `ord` plus a second structure for the non-hateful videos: a two-state Markov chain of "elevated"
  seconds (free transitions p01, p10, stationary start); a node of a non-hateful video containing an elevated second
  answers with eta = alpha_e + beta_e u_n + sigma_0 z (four rows: 0, e, 1, 2).

Posterior: for each class one exact tree pass (`ctree._up`), log W1_k = g + log V1_k(answers) - log V1(no answers),
log W0_k = sum of the state-0 rows (kind `ordf`: the elevated runs summed out on the same tree), classes combined with
P(k, G | answers); cost O(T) per class (`mixpolicy.Inference`). Policy: the HALT per-second expected-information score
with the class inside the expectation (`mixpolicy.frame_eig_mix`, formula in its docstring); orders adaptive (`ad`),
One-shot (`os`: the step-0 score kept fixed), Uniform (`un`: equal windows, `controls/` rule); wave plan as HALT.
With the checkpoint's own two-state table as a one-class model (`ck`) the code reproduces `cpolicy.run_batch(
order="frame_eig_chain", plan="wave")`: identical question sequences in 214 / 214 (HateMM), 79 / 79 (HateClipSeg),
1151 / 1151 (DeHate) test videos, largest score difference 2.9e-15 (`replay.py --check`, seed-234 O trials), and the
O-trial means equal the HALT numbers (72.7 / 89.8 / 79.7 and 70.9 / 70.0 / 60.9). Nothing in `src/qtl/` was changed.

## 2. Estimation and identifiability

| parameters | data | labels | why identified |
|---|---|---|---|
| tau (7), beta_0, sigma_0 (`ordf`: + alpha_e, beta_e, p01, p10) | non-hateful TRAINING videos, all cached answers | video label only | every node is in state 0; tau from the level frequencies, beta_0 from the level against node length, sigma_0 from the between-video variance of the answer level (many answers per video) |
| alpha_1, alpha_2, beta_1, beta_2, sigma_1 (`s`: sigma_2) — mode `L` | hateful VALIDATION videos | validation per-second labels give each node's state (allowed by the 2026-09-29 ruling; no gradient to the prior network) | states known; alpha_s = mean shift of state s against state 0 on the common latent scale, beta_s the length slope, sigma from the between-video variance |
| the same — mode `U` (label-free) | all validation videos, answers only | none | marginal likelihood of the answers under the frozen prior network (`am3.fit_free`); identified only through the prior network's P(G) and per-second prior, see below |
| prior weights (a, b, c) — suffix `w` | validation answers | none | as `src/qtl/prior_weight.py` but under the new model |
| (a, b) — suffix `v` | validation video logit g | validation VIDEO labels | 2-parameter logistic regression |

Hyperparameters introduced: the number of grid points C (inference 9; the fits integrate on 41 points; held-out
log-likelihood with 9 against 41 points differs by .004 to .015 per answer) and the grid range +-3 standard
deviations. Nothing is set per corpus.

Fitted values (mode L, kind `ord`; `runs/.../fit/<corpus>.json`, seed-234 O trial; stage 1 and stage 2 L do not depend
on the checkpoint):

| corpus | alpha (states 0, 1, 2) | beta | sigma_0, sigma_1 |
|---|---|---|---|
| HateMM | 0 / 2.03 / 3.64 | .31 / .71 / .95 | 1.97 / 1.63 |
| HateClipSeg | 0 / 1.32 / 2.72 | .46 / .70 / .75 | 2.54 / 1.27 |
| DeHate | 0 / 1.03 / 1.93 | .48 / .78 / .64 | 1.87 / 1.35 |

So the three states are separated (a hate-free node of a hateful video sits 1 to 2 latent units above a node of a
non-hateful video; a node with hate another 0.9 to 1.6 above), the state-1 row depends on node length more strongly
than the state-0 row (beta_1 > beta_0), and the per-video component is large (sigma about 1.3 to 2.5 latent units,
i.e. as large as the gap between states). HateClipSeg has only 32 non-hateful training videos; its sigma_0 = 2.54 is
not confirmed by the test negatives (posterior-mean offsets of the 10 test negatives have sd .34 sigma_0).

Label-free mode `U` does not recover these rows: alpha_1 becomes negative (-0.87 HateMM, -1.03 HateClipSeg, -0.95
DeHate; the state-1 row goes below state 0) and the held-out log-likelihood of hateful videos is worse (-1.79 against
-1.70 on HateMM, -1.92 against -1.82 on DeHate). Reason: without labels the split of a hateful video's nodes into
states 1 and 2 is given only by the frozen prior network, whose video logit is used at full strength (saved weights
a = 1, b = 0), so the likelihood is raised by making state 2 "all elevated nodes" and state 1 "the rest". Mode L is
therefore the main variant; U is reported as tried.
