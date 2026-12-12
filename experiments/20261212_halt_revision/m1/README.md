# [M1] Nested-answer correlation and the drop at high budgets (2026-12-12)

Checklist item: `research-wiki/REVISION_CHECKLIST.md` [M1]. Host of all replays: uoa-lab1 (sc474397), CPU.
Status: **Pass not reached after six rounds; the fallback criterion is met on test by one rule (`kish:0.5`)**.
Nothing here is adopted into the method yet (user decision pending).

## What was run

Stage A replays only (no retraining): the revision-7 checkpoints
`runs/20261110_prior_weight/search_first_level/<corpus>/seed<s>/trial<k>/`, official policy
(`cpolicy.run_batch`, `order="frame_eig_chain"`, `plan="wave"`), with each answered node's log-likelihood row
multiplied by a weight in [0, 1] (`ll_weight`, `ll_weight_scope`, `ll_weight_loc` in `src/qtl/cpolicy.py`;
default None = unchanged behaviour). Exact inside–outside inference is kept.

```
P=~/miniconda3/envs/HateVideo/bin/python
$P experiments/20261212_halt_revision/m1/stage_a.py --corpus <c> --device cpu --variants <v ...>   # O and V trials
$P experiments/20261212_halt_revision/m1/stage_a.py --corpus <c> --device cpu --splits test --all-trials \
    --seeds <s> --variants s_0.5_0.5 s_0.5_1x                                                        # all 60 trials
```

Outputs: `runs/20261212_halt_revision/m1/stage_a/<corpus>/seed<s>_trial<k>__<variant>.json`; all curves
(K = 1 … full, test and validation, O and V trials, every variant): `runs/20261212_halt_revision/m1/stage_a/curves.md`.
O = per seed best trial by test (AP+ROC)/2 at K=8; V = validation-selected trial.

## Variants (m_n = mean over the node's seconds of the number of asked nodes covering the second)

| name | weight of an answered node |
|---|---|
| `kish:r` | 1 / (1 + (m_n − 1) r) (equicorrelated answers, residual correlation r) |
| `pow:g` | m_n^−g (attempt 1) |
| `wave:x`, `wavegeo:x` | first wave 1, later waves x / x^j (attempt 2) |
| `fnorm` | every second's total answer weight is 1 (attempt 3) |
| `one` | total weight 1 over the video's answers |
| `replace` | a node keeps the fraction of its seconds not covered by an asked node inside it (attempt 4) |
| `g_<rule>` | the rule on the video-state posterior only |
| `s_<x>_<y>[x]` | `kish:x` on the video state, `kish:y` on the within-video posteriors (`x` suffix: whole-video node excluded from the within-video coverage) |
| `c_<rule>`, `conly_<rule>` | the prior weight c re-estimated under the weighted likelihood of the validation answers, with / without the rule in the posterior |

## Results (test, 3-trial means, AP / ROC / W-AUC)

Per seed best of 20 trials under each rule itself (round 5):

| corpus | K | base | `s_0.5_0.5` (= `kish:0.5`) | `s_0.5_1x` |
|---|---|---|---|---|
| HateMM | 8 | 72.7 / 89.8 / 79.7 | 72.9 / 89.5 / 79.4 | 73.1 / 89.6 / 79.4 |
| HateMM | 16 | 72.8 / 89.7 / 79.2 | 73.5 / 89.9 / 80.8 | 73.6 / 90.0 / 80.6 |
| HateMM | 32 | 71.7 / 89.2 / 79.0 | 72.8 / 89.8 / 81.7 | 73.0 / 89.9 / 81.7 |
| HateMM | full | 68.3 / 87.5 / 78.2 | 72.8 / 90.1 / 84.0 | 73.3 / 90.2 / 84.4 |
| HateClipSeg | 8 | 70.9 / 70.0 / 60.9 | 70.6 / 69.9 / 59.8 | 71.1 / 69.4 / 61.7 |
| HateClipSeg | 16 | 72.0 / 71.7 / 63.6 | 71.9 / 71.6 / 63.8 | 71.8 / 70.6 / 63.6 |
| HateClipSeg | 32 | 72.8 / 72.1 / 65.7 | 72.7 / 71.9 / 65.7 | 73.0 / 71.4 / 65.6 |
| HateClipSeg | full | 72.8 / 69.7 / 65.3 | 73.0 / 71.0 / 66.5 | 73.0 / 70.2 / 66.3 |
| DeHate | 8 | 30.5 / 78.6 / 69.2 | 28.4 / 78.6 / 70.2 | 28.4 / 78.6 / 70.2 |
| DeHate | 16 | 29.2 / 79.5 / 71.1 | 28.4 / 79.3 / 71.4 | 28.4 / 79.3 / 71.4 |
| DeHate | 32 | 27.8 / 79.5 / 72.2 | 28.9 / 79.6 / 72.4 | 29.0 / 79.5 / 71.9 |
| DeHate | full | 27.0 / 79.4 / 73.2 | 29.1 / 79.7 / 72.7 | 29.0 / 79.6 / 71.9 |

Validation-selected trials, pooled AP, K = 8 / 16 / 32 / full:

| corpus | split | base | `kish:0.5` |
|---|---|---|---|
| HateMM | test | 64.6 / 65.9 / 67.3 / 66.3 | 64.7 / 66.3 / 66.4 / 66.7 |
| HateMM | val | 76.8 / 75.0 / 72.3 / 68.2 | 78.2 / 78.8 / 77.7 / 75.5 |
| HateClipSeg | test | 70.1 / 71.6 / 73.8 / 73.4 | 70.1 / 71.4 / 73.7 / 74.5 |
| HateClipSeg | val | 69.7 / 70.5 / 73.3 / 73.4 | 69.7 / 70.4 / 73.2 / 73.2 |
| DeHate | test | 26.5 / 25.5 / 25.3 / 24.8 | 26.1 / 25.8 / 26.2 / 27.0 |
| DeHate | val | 21.1 / 21.3 / 19.9 / 18.5 | 20.8 / 21.0 / 19.8 / 19.8 |

## Against the criteria

- **Pass (K=8 within 0.2 of base on all three metrics; AP and W-AUC not more than 0.3 below K=8 at any higher K;
  no per-corpus setting): not reached.** `kish:0.5` removes the drop on HateMM (full tree AP 68.3 → 72.8) and DeHate
  (27.0 → 29.1) but its K=8 AP on DeHate is 2.1 below base (28.4 vs 30.5), also when the trial is selected under the
  rule itself. `kish:0.25` keeps more of K=8 on DeHate (29.7 on the base-selected trials) but leaves a drop of 1.2
  (HateMM) and 1.4 (DeHate) at high budgets. No tested rule meets both conditions on DeHate.
- **Fallback (validation-selected trials, AP from K=8 to 16 to 32 not falling more than 0.3): met on test by
  `kish:0.5`** (HateMM 64.7 / 66.3 / 66.4, HateClipSeg 70.1 / 71.4 / 73.7, DeHate 26.1 / 25.8 / 26.2; base fails on
  DeHate with 26.5 / 25.5 / 25.3). On the validation split the rule still falls at K=32 on DeHate (20.8 → 19.8) and by
  0.5 on HateMM.

## What each round showed

1. One weight for everything (`kish`, `pow`, `fnorm`, `wave`, `replace`): the stronger discounts (`kish:0.8`, `pow:1`,
   `fnorm`) flatten HateMM and DeHate but lose 1.8–2.3 AP at K=8 on DeHate; `replace` and `wave:0.3` do not remove
   the full-tree drop (HateMM 69.8 / 71.7); `g_one` loses 2–4 AP at K=8. `kish:0.5` is the best trade-off.
2. Video state only (`g_*`, `s_x_0`): does not remove the HateMM drop (full tree 69.1); HateMM needs the within-video
   discount.
3. Separate strengths (`s_x_y`): on DeHate the within-video discount lowers W-AUC (full tree 69.7–71.3 vs 73.2), the
   video-state discount lowers K=8 AP.
4. Whole-video node excluded from the within-video coverage (`…x`): DeHate W-AUC not recovered; hypothesis rejected.
5. All 60 trials replayed, trial selected under the rule itself: the DeHate K=8 gap stays (table above).
6. Prior weight c re-estimated under the weighted likelihood (`c_*`, `conly_*`): worse everywhere and unstable on
   DeHate (c from 0.02–0.25 to 3.5–39.8; K=8 AP 23.0). `conly_base` reproduces the saved c exactly (check of the
   re-estimation code).

Label-free choice of r: the prequential log predictive score of the validation answers (`log_pred` in the result
files) prefers no discount on every corpus, so it cannot select r.

## Reading

On DeHate the base model's K=8 AP is higher than at K=4 and K=16 on the test-selected trials (29.7 / 30.5 / 29.2) and
by less on the validation-selected ones (25.4 / 26.5 / 25.5). The discounted posteriors are flat over K (28–29). The
K=8 difference is in the per-second ranking inside hateful videos (positive-video AP 47.9 vs 45.6 at K=8); the video
ranking is unchanged (video ROC 78.8 vs 78.6–78.7).
