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

## 3. How to run

```
# on uoa-lab3 / uoa-lab1, repository root, CPU only (one single-thread process per job; pid and log in the run directory)
R=runs/20261212_halt_revision/answer_model3; mkdir -p $R
TAG=check setsid nohup bash experiments/20261212_halt_revision/answer_model3/launch/run.sh replay.py --check --seeds 234 --sets O > $R/launch_check.out 2>&1 &
TAG=fit   JOBS="hatemm hateclipseg dehate" ... launch/run.sh fit_report.py          # fits, held-out log-likelihood
TAG=bumps JOBS="hatemm hateclipseg dehate" ... launch/run.sh fit_bumps.py           # run structure of non-hateful videos
TAG=r1 ... launch/run.sh replay.py --sets O V --variants ck.ad ck.os ck.un ord9L.ad ord9L.os ord9L.un ord1L.ad ord1L.os ord1L.un ord9U.ad ord9U.os ord9U.un
TAG=r2 ... replay.py --sets O V --variants ord9Lw.ad ord9Lw.os ord9Lw.un                      # (uoa-lab1)
TAG=r3 ... replay.py --sets O V --variants ckv.* ord9Lv.* ordf9L.* ordf9Lv.*                  # (uoa-lab1)
TAG=r4 ... replay.py --sets O V --variants ord9Ls.* tilt9L.* ck.*.k ord9L.*.k
TAG=full ... replay.py --sets O --splits test --max-budget full --variants ck.ad ck.ad.k ck.os ord9L.ad ord9L.ad.k ord9L.os
TAG=probe ... probe.py --specs ck ord9L --sets O
python tables.py screen --out <name>;  python diag.py split|pairs ...;  python fit_summary.py;  python explore.py
```

Variant name `<spec>.<ad|os|un>[.k]`: spec = `ck` (checkpoint table and weights = current HALT) or
`<ord|ordf|tilt><C><L|U>[t][s][w|v]`; `.k` = the `kish:0.5` likelihood discount of `m1` (weight 1 / (1 + (m_n - 1) / 2),
m_n = mean number of asked nodes covering the node's seconds). Trial sets: O = per seed the trial best by test
(AP + ROC) / 2 at K = 8 (test-selected checkpoints, as `adaptive_policy`), V = validation-selected. All numbers below:
test, x100, AP / ROC / W-AUC, mean of the 3 trials, from `hc.frame_metrics`. Full tables of every variant:
`runs/20261212_halt_revision/answer_model3/screen_lab3.md` (rounds 1 and 4) and `screen_lab1.md` (rounds 2 and 3).

## 4. Attempts and results

Every attempt, in order. "vs HALT" = adaptive under the variant minus `ck.ad`, O trials, K = 8.

| # | variant | what changes | HateMM vs HALT | HateClipSeg vs HALT | DeHate vs HALT | verdict |
|---|---|---|---|---|---|---|
| 1 | `ord1L` | three states + length slope per state, no shared component | -2.8 / -0.5 / +1.6 | -0.7 / -0.8 / +0.0 | -1.4 / +0.2 / -1.4 | no gain; AP below HALT |
| 2 | `ord9L` | + per-video offset (main model) | -4.9 / -2.6 / +0.3 | -3.1 / -2.7 / +2.9 | -2.0 / -1.6 / -1.5 | AP, ROC fall; AP falls further with K |
| 3 | `ord9U` | label-free stage 2 | -6.9 / -5.0 / -1.7 | -6.2 / -6.6 / -1.8 | -8.4 / -5.7 / -2.1 | worse than L; rows not recovered (section 2) |
| 4 | `ord9Lw` | (a, b, c) re-estimated label-free under the model | 2 trials (seed 234 O, V): AP 56.2 and 62.9 at K = 8 (HALT 71.0 and 66.1 on the same trials) | 2 trials: AP -7.9 and -5.4 | stopped before it ran | estimate degenerate: (a, b) = (.19, .73), (.09, .85), (250, -93), (1.04, 1.94) on four checkpoints; stopped |
| 5 | `ord9Lv`, `ckv` | (a, b) from validation video labels | `ord9Lv` -7.2 / -4.5 / +0.6; `ckv` -2.8 / -0.8 / +0.8 | `ord9Lv` -3.6 / -4.6 / +1.8; `ckv` -0.1 / -0.3 / -0.5 | `ord9Lv` -2.7 / -1.6 / -2.1; `ckv` -1.0 / -0.1 / -0.8 | calibrating the video logit does not help either model |
| 6 | `ordf9L` (`ordf9Lv`) | non-hateful videos get their own elevated runs | -4.5 / -2.7 / -1.3 | -3.2 / -2.6 / +1.1 | -8.3 / -6.0 / -0.3 | fits the negatives better (below), replay not better |
| 7 | `ord9Ls`, `tilt9L` | own scale sigma_2; free 8-level table per state | -4.2 / -2.2 / -0.1; -2.5 / -0.8 / +0.7 | -2.5 / -2.8 / +2.6; -3.0 / -3.2 / +2.1 | not run | same pattern |
| 8 | `ord9L.*.k`, `ck.*.k` | `kish:0.5` discount | `ord9L` -3.5 / -1.3 / +1.0; `ck` -0.1 / -0.2 / +0.7 | -3.2 / -2.8 / +2.6; -0.2 / -0.3 / -0.1 | `ord9L` -2.7 / -1.7 / -1.7; `ck` -1.6 / -1.0 / -0.5 | removes the fall with K, not the gap to HALT |

Not run, with reason: (i) a hybrid that takes P(G) from the checkpoint table and the within-video posterior from the
offset model — not one model, and its ceiling is the "hateful videos only" column below, which is not better than
HALT on HateClipSeg and DeHate; (ii) the 60-trial protocol (i) and its paired bootstrap — no variant passed the O / V
screen; (iii) the four hidden-tree emission models of `20261109_tree_within` and the 11 tables of
`20261110_answer_likelihood` were not repeated.

### 4.1 Main table (test, AP / ROC / W-AUC)

O trials:

| corpus | variant | K = 4 | K = 8 | K = 16 | K = 32 | full |
|---|---|---|---|---|---|---|
| HateMM | HALT `ck.ad` | 69.8 / 87.8 / 79.7 | 72.7 / 89.8 / 79.7 | 72.8 / 89.7 / 79.2 | 71.7 / 89.2 / 79.0 | 68.3 / 87.5 / 78.2 |
| | `ck.os` | 69.9 / 87.7 / 80.0 | 71.4 / 88.6 / 80.1 | 72.6 / 89.1 / 80.4 | 71.8 / 88.6 / 79.1 | |
| | `ck.un` | 70.8 / 89.1 / 81.9 | 71.7 / 89.6 / 82.4 | 71.4 / 89.4 / 80.0 | 71.9 / 89.0 / 80.5 | |
| | `ord9L.ad` | 69.5 / 88.6 / 80.5 | 67.8 / 87.2 / 80.0 | 66.3 / 86.6 / 81.0 | 62.2 / 84.7 / 80.8 | 47.5 / 78.0 / 79.9 |
| | `ord9L.os` | 70.8 / 89.3 / 80.7 | 70.8 / 89.9 / 81.6 | 69.4 / 89.3 / 81.0 | 64.0 / 86.0 / 80.5 | |
| | `ord9L.un` | 70.4 / 88.9 / 81.6 | 68.8 / 88.7 / 81.4 | 67.5 / 87.9 / 81.1 | 65.0 / 86.9 / 81.5 | |
| | `ord9L.ad.k` | 70.0 / 88.9 / 80.4 | 69.3 / 88.4 / 80.7 | 69.4 / 88.6 / 82.3 | 69.5 / 88.3 / 82.8 | 67.1 / 87.9 / 83.9 |
| | `ck.ad.k` | 70.0 / 87.8 / 80.0 | 72.6 / 89.6 / 80.4 | 73.4 / 89.9 / 80.9 | 72.5 / 89.7 / 81.4 | 72.3 / 89.9 / 83.9 |
| HateClipSeg | HALT `ck.ad` | 69.0 / 68.6 / 59.9 | 70.9 / 70.0 / 60.9 | 72.0 / 71.7 / 63.6 | 72.8 / 72.1 / 65.7 | 72.8 / 69.7 / 65.3 |
| | `ck.os` | 68.3 / 68.4 / 60.6 | 69.4 / 69.0 / 60.7 | 71.4 / 70.1 / 60.9 | 71.7 / 70.7 / 64.0 | |
| | `ck.un` | 67.0 / 66.5 / 58.6 | 67.3 / 66.1 / 60.2 | 69.5 / 67.8 / 63.4 | 72.6 / 70.6 / 66.2 | |
| | `ord9L.ad` | 67.5 / 66.5 / 61.9 | 67.8 / 67.3 / 63.8 | 67.9 / 66.6 / 64.9 | 67.4 / 66.0 / 65.7 | 65.0 / 61.9 / 66.6 |
| | `ord9L.os` | 67.5 / 67.2 / 60.8 | 67.6 / 67.1 / 60.7 | 67.8 / 67.0 / 61.6 | 67.4 / 66.9 / 64.7 | |
| | `ord9L.un` | 66.3 / 65.8 / 59.1 | 66.5 / 66.2 / 61.0 | 66.9 / 66.3 / 64.5 | 67.3 / 66.2 / 66.6 | |
| | `ord9L.ad.k` | 67.5 / 66.5 / 62.0 | 67.7 / 67.2 / 63.5 | 67.8 / 66.9 / 65.4 | 67.5 / 66.2 / 65.7 | 68.1 / 66.2 / 66.6 |
| | `ck.ad.k` | 69.0 / 68.4 / 59.9 | 70.7 / 69.7 / 60.8 | 71.9 / 71.3 / 63.6 | 72.6 / 71.8 / 65.5 | 73.1 / 71.1 / 66.4 |
| DeHate | HALT `ck.ad` | 29.7 / 77.1 / 67.3 | 30.5 / 78.6 / 69.2 | 29.2 / 79.5 / 71.1 | 27.8 / 79.5 / 72.2 | 27.0 / 79.4 / 73.2 |
| | `ck.os` | 29.6 / 77.1 / 67.4 | 29.7 / 78.5 / 68.7 | 28.9 / 79.4 / 70.8 | 28.2 / 79.7 / 72.5 | |
| | `ck.un` | 28.1 / 77.4 / 68.5 | 28.3 / 78.4 / 70.3 | 28.8 / 78.4 / 71.3 | 28.3 / 78.1 / 71.6 | |
| | `ord9L.ad` | 28.4 / 77.3 / 66.6 | 28.5 / 77.1 / 67.7 | 28.3 / 77.2 / 69.4 | 26.9 / 76.7 / 71.0 | 22.6 / 74.6 / 72.3 |
| | `ord9L.os` | 28.4 / 76.8 / 66.6 | 28.4 / 77.2 / 67.8 | 27.3 / 77.1 / 69.2 | 25.0 / 76.8 / 71.1 | |
| | `ord9L.un` | 27.1 / 76.7 / 68.1 | 27.2 / 76.5 / 69.2 | 26.4 / 76.2 / 71.3 | 24.2 / 75.6 / 72.2 | |
| | `ord9L.ad.k` | 28.2 / 76.7 / 66.4 | 27.9 / 76.9 / 67.5 | 27.8 / 76.9 / 68.9 | 28.1 / 77.3 / 70.7 | 29.1 / 77.7 / 71.4 |
| | `ck.ad.k` | 29.2 / 76.4 / 67.2 | 28.9 / 77.6 / 68.7 | 28.2 / 78.4 / 69.5 | 28.1 / 78.7 / 70.4 | 29.2 / 79.0 / 70.9 |

V trials (K = 4 / 8 / 16 / 32):

| corpus | variant | K = 4 | K = 8 | K = 16 | K = 32 |
|---|---|---|---|---|---|
| HateMM | `ck.ad` | 63.8 / 85.7 / 71.5 | 64.6 / 86.3 / 70.7 | 65.9 / 86.8 / 72.2 | 67.3 / 86.9 / 72.9 |
| | `ck.os` | 64.8 / 85.7 / 72.0 | 66.2 / 86.7 / 71.6 | 66.6 / 86.9 / 73.0 | 67.3 / 86.7 / 72.9 |
| | `ck.un` | 63.2 / 85.0 / 73.7 | 64.4 / 85.6 / 74.5 | 66.2 / 85.9 / 74.1 | 67.7 / 86.0 / 73.6 |
| | `ord9L.ad` | 63.1 / 85.1 / 72.8 | 63.3 / 85.3 / 72.1 | 62.9 / 84.7 / 72.8 | 63.2 / 84.8 / 73.8 |
| | `ord9L.os` | 63.3 / 85.0 / 72.7 | 63.3 / 85.4 / 72.8 | 63.8 / 86.1 / 73.7 | 64.2 / 86.1 / 74.4 |
| | `ord9L.un` | 62.7 / 84.5 / 73.4 | 62.8 / 84.7 / 74.1 | 63.3 / 84.7 / 74.5 | 63.1 / 84.3 / 74.5 |
| HateClipSeg | `ck.ad` | 68.6 / 67.7 / 60.9 | 70.1 / 67.8 / 62.1 | 71.6 / 69.3 / 62.7 | 73.8 / 70.8 / 65.4 |
| | `ck.os` | 67.2 / 66.3 / 62.2 | 68.7 / 66.9 / 60.9 | 69.9 / 68.1 / 61.4 | 72.3 / 69.8 / 64.1 |
| | `ck.un` | 65.5 / 64.8 / 60.6 | 67.4 / 65.4 / 61.7 | 70.6 / 67.6 / 64.0 | 73.5 / 70.4 / 66.4 |
| | `ord9L.ad` | 66.1 / 64.6 / 62.7 | 65.1 / 63.7 / 63.1 | 66.4 / 64.3 / 65.5 | 65.0 / 63.1 / 66.3 |
| | `ord9L.os` | 65.2 / 63.6 / 61.6 | 65.5 / 63.9 / 62.1 | 65.5 / 63.2 / 62.5 | 65.7 / 63.0 / 64.4 |
| | `ord9L.un` | 64.8 / 63.4 / 61.2 | 65.0 / 64.1 / 62.9 | 64.7 / 63.7 / 65.3 | 64.6 / 62.8 / 67.1 |
| DeHate | `ck.ad` | 25.4 / 77.7 / 67.2 | 26.5 / 79.0 / 68.9 | 25.5 / 79.6 / 70.9 | 25.3 / 79.6 / 71.9 |
| | `ck.os` | 25.4 / 77.8 / 67.1 | 25.5 / 78.9 / 68.8 | 25.6 / 79.7 / 70.6 | 25.5 / 79.8 / 72.8 |
| | `ck.un` | 26.2 / 78.3 / 68.2 | 26.3 / 79.0 / 70.0 | 27.0 / 78.9 / 71.1 | 26.4 / 78.7 / 71.2 |
| | `ord9L.ad` | 25.8 / 77.8 / 66.2 | 25.4 / 77.7 / 67.1 | 24.3 / 77.7 / 69.7 | 22.6 / 76.7 / 71.0 |
| | `ord9L.os` | 25.9 / 77.5 / 66.1 | 25.8 / 77.9 / 67.2 | 24.8 / 77.8 / 68.9 | 22.4 / 77.0 / 71.1 |
| | `ord9L.un` | 25.1 / 77.6 / 67.7 | 25.0 / 77.3 / 68.8 | 24.1 / 77.0 / 71.1 | 22.9 / 76.1 / 71.9 |

Uniform asks fewer than K questions on short videos (mean calls at K = 8: 7.14 / 8.00 / 6.56 against 7.63 / 8.00 /
7.26 for the adaptive order).

### 4.2 Target check at K = 8 (main model `ord9L`, adaptive minus baseline, dAP / dROC / dW-AUC, seeds positive of 3)

| corpus, set | minus Uniform | minus One-shot | minus current HALT | target |
|---|---|---|---|---|
| HateMM O | -1.0 (1) / -1.5 (0) / -1.4 (0) | -3.0 (0) / -2.7 (0) / -1.5 (0) | -4.9 / -2.6 / +0.3 | fails all |
| HateMM V | +0.5 (3) / +0.6 (3) / -2.0 (0) | +0.0 (1) / -0.1 (1) / -0.6 (0) | -1.2 / -1.0 / +1.5 | fails |
| HateClipSeg O | +1.3 (3) / +1.1 (3) / +2.8 (3) | +0.2 (2) / +0.2 (2) / +3.1 (2) | -3.1 / -2.7 / +2.9 | passes Uniform only |
| HateClipSeg V | +0.1 (2) / -0.4 (1) / +0.2 (2) | -0.5 (1) / -0.1 (2) / +1.0 (1) | -5.0 / -4.1 / +1.1 | fails |
| DeHate O | +1.3 (3) / +0.6 (2) / -1.5 (0) | +0.1 (2) / -0.2 (1) / -0.1 (1) | -2.0 / -1.6 / -1.5 | fails |
| DeHate V | +0.4 (1) / +0.4 (3) / -1.7 (0) | -0.4 (1) / -0.2 (0) / -0.2 (1) | -1.1 / -1.3 / -1.8 | fails |

For reference, current HALT (`ck`) against its own baselines, O trials, K = 8: HateMM +1.0 / +0.2 / -2.7 (Uniform),
+1.3 / +1.2 / -0.4 (One-shot); HateClipSeg +3.6 / +3.9 / +0.7, +1.5 / +1.0 / +0.2; DeHate +2.3 / +0.3 / -1.0,
+0.9 / +0.2 / +0.5. The only cell of the whole study where adaptive is above both baselines by 1.0 on all three
metrics with 3 of 3 seeds is `tilt9L` on HateClipSeg O (+2.0 / +1.4 / +2.1 and +1.2 / +1.4 / +2.8), and there adaptive
is 3.0 / 3.2 below current HALT in AP / ROC; it does not hold on V or on HateMM.

Not below current HALT by more than 0.3: fails for every new-model variant on AP on all three corpora.

### 4.3 Curve from K = 8 to higher K, without and with `kish:0.5` (O trials, adaptive)

| corpus | variant | K = 8 | K = 32 | full | AP change 8 -> full | W-AUC change 8 -> full |
|---|---|---|---|---|---|---|
| HateMM | `ck.ad` | 72.7 / 89.8 / 79.7 | 71.7 / 89.2 / 79.0 | 68.3 / 87.5 / 78.2 | -4.4 | -1.5 |
| | `ck.ad.k` | 72.6 / 89.6 / 80.4 | 72.5 / 89.7 / 81.4 | 72.3 / 89.9 / 83.9 | -0.3 | +3.5 |
| | `ord9L.ad` | 67.8 / 87.2 / 80.0 | 62.2 / 84.7 / 80.8 | 47.5 / 78.0 / 79.9 | -20.3 | -0.1 |
| | `ord9L.ad.k` | 69.3 / 88.4 / 80.7 | 69.5 / 88.3 / 82.8 | 67.1 / 87.9 / 83.9 | -2.2 | +3.2 |
| HateClipSeg | `ck.ad` | 70.9 / 70.0 / 60.9 | 72.8 / 72.1 / 65.7 | 72.8 / 69.7 / 65.3 | +1.9 | +4.4 |
| | `ck.ad.k` | 70.7 / 69.7 / 60.8 | 72.6 / 71.8 / 65.5 | 73.1 / 71.1 / 66.4 | +2.4 | +5.6 |
| | `ord9L.ad` | 67.8 / 67.3 / 63.8 | 67.4 / 66.0 / 65.7 | 65.0 / 61.9 / 66.6 | -2.8 | +2.8 |
| | `ord9L.ad.k` | 67.7 / 67.2 / 63.5 | 67.5 / 66.2 / 65.7 | 68.1 / 66.2 / 66.6 | +0.4 | +3.1 |
| DeHate | `ck.ad` | 30.5 / 78.6 / 69.2 | 27.8 / 79.5 / 72.2 | 27.0 / 79.4 / 73.2 | -3.5 | +4.0 |
| | `ck.ad.k` | 28.9 / 77.6 / 68.7 | 28.1 / 78.7 / 70.4 | 29.2 / 79.0 / 70.9 | +0.3 | +2.2 |
| | `ord9L.ad` | 28.5 / 77.1 / 67.7 | 26.9 / 76.7 / 71.0 | 22.6 / 74.6 / 72.3 | -5.9 | +4.6 |
| | `ord9L.ad.k` | 27.9 / 76.9 / 67.5 | 28.1 / 77.3 / 70.7 | 29.1 / 77.7 / 71.4 | +1.2 | +3.9 |

Without the discount AP falls with K under the new model on every corpus, faster than under the checkpoint table
(HateMM -5.6 from K = 8 to 32, and it falls on validation too and with disjoint equal windows: `ord9L.un` 68.8 -> 65.0).
With the discount AP is flat from K = 8 to 32 on all three corpora (`ord9L.ad.k`: +0.2 / -0.2 / +0.2) and W-AUC
rises, but the level stays below HALT (DeHate K = 8: -2.7 / -1.7 / -1.7), and at the full budget HateMM AP still falls
by 2.2. The target "AP and W-AUC do not fall by more than 0.3 from K = 8" is met at every budget by `ck.ad.k` (the
checkpoint table with the discount: -0.3 / +2.4 / +0.3 AP to full), by `ord9L.ad.k` on HateClipSeg and DeHate, and by
`ord9L.ad.k` on HateMM only up to K = 32; on DeHate `ck.ad.k` costs 1.6 AP at K = 8.

### 4.4 Where the loss is (diagnostics; sklearn on the stored test scores, not evaluator output)

Video-level ROC-AUC of P(G = 1 | answers) / pooled AP / pooled ROC over the seconds of hateful videos only; O trials.

| corpus | variant | K = 4 | K = 8 | K = 16 | K = 32 |
|---|---|---|---|---|---|
| HateMM | `ck.ad` | 93.0 / 77.0 / 70.5 | 94.1 / 77.8 / 71.3 | 94.2 / 77.7 / 71.0 | 93.7 / 76.8 / 70.4 |
| | `ord1L.ad` | 93.6 / 77.6 / 71.6 | 93.7 / 77.0 / 71.4 | 93.8 / 77.3 / 72.1 | 91.9 / 77.4 / 72.4 |
| | `ord9L.ad` | 92.4 / 77.9 / 71.8 | 92.2 / 77.8 / 71.4 | 92.0 / 78.5 / 72.4 | 91.2 / 78.4 / 72.7 |
| | `ord9L.un` | 91.1 / 78.8 / 73.5 | 91.2 / 78.4 / 73.3 | 90.9 / 78.7 / 73.7 | 90.7 / 79.0 / 73.6 |
| HateClipSeg | `ck.ad` | 78.9 / 70.5 / 62.6 | 82.0 / 72.3 / 64.3 | 86.3 / 73.2 / 65.7 | 88.6 / 74.0 / 66.5 |
| | `ord1L.ad` | 79.9 / 70.4 / 62.3 | 83.1 / 71.5 / 63.1 | 87.0 / 72.0 / 63.4 | 87.1 / 72.1 / 63.7 |
| | `ord9L.ad` | 71.5 / 69.6 / 61.6 | 74.5 / 70.1 / 62.8 | 75.1 / 70.9 / 63.3 | 73.2 / 71.5 / 63.8 |
| DeHate | `ck.ad` | 78.5 / 45.8 / 59.6 | 78.8 / 47.9 / 61.5 | 78.8 / 47.4 / 62.8 | 78.6 / 46.5 / 63.1 |
| | `ord1L.ad` | 78.3 / 46.4 / 60.2 | 78.4 / 46.8 / 61.3 | 78.2 / 46.6 / 62.1 | 77.3 / 45.9 / 62.4 |
| | `ord9L.ad` | 78.1 / 44.7 / 58.9 | 77.8 / 44.8 / 59.1 | 77.5 / 45.1 / 60.1 | 76.7 / 45.5 / 61.4 |

Under the checkpoint table the answers raise the video-level ROC (HateClipSeg 78.9 -> 88.6); under the offset model
they do not (71.5 -> 73.2, HateMM 92.4 -> 91.2). Inside hateful videos the offset model is equal or up to 2 points
better on HateMM (ROC 72.7 against 70.4 at K = 32), and 1.5 to 3 points worse on HateClipSeg and DeHate. The pooled AP
and ROC follow the video level.

Why the video level is lost. (a) With a shared offset the answers' evidence on G is bounded: once the video's offset
is known, further answers say little about G (offset distributions N(alpha_1, sigma_1^2) against N(0, sigma_0^2)
overlap: 2.0 against sd 1.6 to 2.0 on HateMM). The checkpoints' video logit g is used at full strength (saved a = 1,
b = 0) and was trained and selected together with a table under which every answer counts as independent evidence;
with the bounded evidence g dominates and its errors are no longer corrected. (b) Non-hateful videos have local
structure of their own: fitted on the non-hateful training videos, a chain of elevated runs with alpha_e = 3.8 / 4.1 /
4.3 (as high as a node with hate: alpha_2 = 3.6 / 2.7 / 1.9), 22 to 30 % of the seconds elevated, mean run 8 to 17
seconds, raises the held-out log-likelihood per answer of test negatives from -1.656 to -1.519 (HateMM), -1.877 to
-1.695 (HateClipSeg), -1.833 to -1.685 (DeHate) (`fit/bumps_<corpus>.json`). Under `ord` such a run in a non-hateful
video is evidence for G = 1 (mean P(G) of test negatives rises with K, .13 -> .17 on a HateMM O trial). Giving the
non-hateful videos these runs (`ordf`) removes that evidence, and then almost nothing in the answers separates G = 1
from G = 0, so the video level does not recover (attempt 6). (c) Re-weighting the video logit, without labels (attempt
4) or with validation video labels (attempt 5), does not help: the label-free estimate is degenerate and the
calibrated one lowers AP for the checkpoint table too (HateMM O 72.7 -> 69.9).

Per-video answer statistics (`explore.py`): video-level ROC-AUC of the mean answer level alone .87 / .83 / .91 (HateMM
train / val / test), .75 / .93 / .85 (HateClipSeg), .63 / .72 / .72 (DeHate); the correlation over hateful videos
between the video-mean residual of state-1 nodes and of state-2 nodes is only .34 to .67, so the video component is
only partly shared between the two states of a hateful video (the reason for option `s`).

### 4.5 Policy diagnostics (O trials, K = 8)

Spearman correlation over the candidate nodes between the policy score and the realised gain when the candidate's
cached answer is added (hateful test videos, first 8 steps; `probe.py`, reads test labels and unasked answers):

| corpus | model | score vs label log-likelihood gain | score vs video ROC-AUC gain | ROC-AUC gain chosen / mean / best candidate |
|---|---|---|---|---|
| HateMM | `ck` | .00 / .01 / .01 | .01 / .00 / .00 | .006 / .007 / .111 |
| | `ord9L` | .03 / .05 / .05 | .03 / .03 / -.01 | .006 / .004 / .082 |
| HateClipSeg | `ck` | .02 / .02 / .02 | .02 / .02 / .02 | .002 / .003 / .157 |
| | `ord9L` | .05 / .05 / .01 | .03 / .04 / .02 | .006 / .001 / .126 |
| DeHate | `ck` | -.02 / -.03 / -.05 | .02 / .02 / .04 | .004 / .005 / .097 |
| | `ord9L` | -.01 / -.01 / -.01 | -.01 / .00 / -.01 | .002 / .004 / .097 |

(three values = the three seeds; the last column is the mean over seeds.) The score does not predict the realised
localisation gain under either model (all correlations between -.05 and +.05); the chosen node's gain is at the
average candidate's, 14 to 80 times below the best candidate's.

Share of hateful test videos (both classes of seconds; video x trial pairs) whose ROC-AUC at K = 8 is higher under
adaptive / higher under the baseline (`diag.py pairs`):

| corpus, set | `ck`: adaptive / One-shot | `ck`: adaptive / Uniform | `ord9L`: adaptive / One-shot | `ord9L`: adaptive / Uniform |
|---|---|---|---|---|
| HateMM O | 33 / 37 | 33 / 47 | 33 / 44 | 36 / 52 |
| HateMM V | 30 / 32 | 28 / 49 | 30 / 42 | 33 / 49 |
| HateClipSeg O | 49 / 50 | 51 / 49 | 59 / 40 | 51 / 49 |
| HateClipSeg V | 50 / 49 | 48 / 52 | 51 / 49 | 47 / 53 |
| DeHate O | 30 / 25 | 34 / 46 | 38 / 38 | 37 / 45 |
| DeHate V | 31 / 30 | 36 / 44 | 37 / 40 | 36 / 49 |

## 5. Review

`REVIEW_RULE6.md` (independent agent, 2026-12-13): no blocker; no test label reaches any fit; the mixture inference,
the `ordf` branch and the score were checked against brute force and against `ctree.marginals_mix` /
`cpolicy._frame_eig_chain`. Its should-fix items (table glob, grid note, `fit_report.py` with `ordf`) are fixed.

## 6. Conclusion and what it says about joint training

1. Frozen-prior replay cannot reach the target with this family of answer models. Seven variants (three states;
   shared offset in ordered-logit and tilted form; state-specific scale; label-free and labelled stage 2; elevated runs
   in non-hateful videos; two re-estimates of the video-logit weight; the overlap discount) all end 1 to 5 points below
   current HALT in AP / ROC at K = 8, and none is above both baselines by 1.0 on three metrics on any corpus without
   being below HALT.
2. What the new model does give, consistently: W-AUC +0.3 to +2.9 at K = 8 on HateMM and HateClipSeg (not DeHate), a
   much better fit of the answers, and with the discount a curve that no longer falls after K = 8.
3. The loss is at the video level and comes from the mismatch between the frozen prior network and the new model
   (4.4 a): the checkpoints' g and s were trained under, and selected with, a two-state table that counts every answer
   as independent evidence. Whether the new model helps once the prior network is trained with it cannot be read from
   a replay; the replay shows only that the localisation inside hateful videos is not worse on HateMM (+0 to +2 ROC)
   and is worse on HateClipSeg and DeHate (-1.5 to -3) with the frozen s. So joint training is necessary to test the
   model at all, and the replay gives no evidence that it would be sufficient. Revision 6 already trained with a
   per-video offset (two states, tilted table, `answer_offset: true`) and revision 7 dropped it.
4. The adaptive-against-baselines part of the target is not an answer-model problem in these numbers: the policy score
   has no rank correlation with the realised gain under either model (4.5), and Uniform's W-AUC lead on HateMM and
   DeHate (-1.4 to -2.7) stays under every model.

Training change that would test the model (not started; no GPU run in this task):
- `src/qtl/train.py`, objective "tree", the branch that already exists for `answer_offset` (`A3` of shape (K, N, 3)
  and `ctree.log_evidence_mix(fo, s_tree, g_tree, A3, logw, chain, phi)`): fill `A3[k, node, s]` with
  `am3.rows("ord", P, u, z)[k, node, s, o]` (three states, C = 9 grid, `logw` = normalised normal weights) instead of
  `OffsetAnswerModel.loglik`. tau, beta_0, sigma_0 fixed from stage 1 (non-hateful training videos, before training,
  as `fit_offset` is now); alpha_1, alpha_2, beta_1, beta_2, sigma_1 as trainable parameters in the same optimiser
  (constraint alpha_2 >= alpha_1 >= 0 by softplus increments, which removes the label-free degeneracy of section 2:
  state 1 cannot go below state 0), learned through the marginal likelihood of the training answers given the video
  label — no per-second label.
- Validation / test: `mixpolicy.run_batch` semantics (= `opolicy.py` with three-state rows); prior weights by
  `prior_weight.fit` under the same rows; likelihood discount `kish:0.5` on, since without it AP falls with K under
  this model on all three corpora.
- Checkpoint selection and the 20-trial search unchanged. Acceptance = the target of this task, at K = 8, 3 seeds.
- Expected risk, from this study: with the offset the answers carry little video-level evidence, so the video logit
  must be right on its own; revision 6 is the nearest earlier run of that kind.
