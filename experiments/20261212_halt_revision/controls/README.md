# Reviewer controls for HALT without retraining (2026-12-12)

CPU replays of the official revision-7 checkpoints on the cached VLM answers. No training, no GPU, no VLM call.
Mechanism hypothesis: none (measurement only). Host: uoa-lab3 (`sc474398`), 18 single-thread CPU processes, 2 h 5 min
wall clock (11:47–13:52 NZDT); results copied to uoa-lab2 with `rsync -a`.

- Checkpoints: per corpus and seed (234, 2025, 3407) the official checkpoint, tag O (`common.o_trials`, the rule of
  `m1/stage_a.py::select_trials`): `runs/20261110_prior_weight/search_first_level/<corpus>/seed<s>/trial<k>` =
  HateMM trial 2 / 16 / 15, HateClipSeg 2 / 17 / 16, DeHate 18 / 14 / 11. The replayed Full HALT row equals the
  paper's Table 1 numbers (72.7 / 89.8 / 79.7, 70.9 / 70.0 / 60.9, 30.5 / 78.6 / 69.2).
- **Selection caveat that applies to every "Δ vs HALT" below:** the O checkpoints were selected among 20 trials per seed
  by test (AP + ROC) / 2 of Full HALT at K = 8. Every variant is evaluated on checkpoints picked for HALT at K = 8,
  which favours HALT at K = 8 by an unknown amount (the search's best trial was earlier measured about .006 above its
  own random-stream mean).
- Split: test, all videos (HateMM 214, HateClipSeg 79, DeHate 1151). Numbers ×100, mean ± sd (n − 1) over the 3 seeds;
  "ΔAP vs HALT (paired)" = mean ± sd over seeds of HALT − variant on the same checkpoint.
- AP, ROC, W-AUC: the unified evaluator (`hc.frame_metrics`, scores rounded to 6 decimals). **Diagnostic, not
  evaluator** (numpy / sklearn in `common.py`): positive-video-only pooled AP, video ROC of P(G = 1 | answers), ECE
  (15 equal-width bins), NLL (probabilities clipped to [1e-6, 1 − 1e-6]), reliability bins. Test labels are used only to
  measure; nothing is selected with them here.
- Code: `common.py`, `run_controls.py` (experiments 1, 3, 4, 5), `enum_exp.py` (experiment 2), `summarize.py`,
  `launch/run_controls_lab3.sh`; review `REVIEW_RULE6.md`. `src/qtl/cpolicy.py` got two default-off additions:
  `_frame_eig_chain(count="chain")` and `run_batch(order=<function>)` (a function of the step's state that returns one
  value per candidate; masking, answering and inference stay the official code). `halt_callable` (HALT's score through
  that hook) and `temper_1.0` (the `ll_weight` hook with weight 1) reproduce `halt` to every printed digit.
- Results: `runs/20261212_halt_revision/controls/<corpus>/seed<s>_trial<k>__<variant>.json` (+ `.asked.json`),
  `runs/20261212_halt_revision/controls/enum/<corpus>/seed<s>_trial<k>__<drive>.json` (+ `.steps.npz`), `summary.json`,
  `e5_reliability.json`, `tables.md` (the tables of section 3, output of `summarize.py`), logs `log_*.log`.
- Rerun: `bash experiments/20261212_halt_revision/controls/launch/run_controls_lab3.sh` on uoa-lab3, then
  `python experiments/20261212_halt_revision/controls/summarize.py`.

## 1. Definitions of the variants

All variants use the same checkpoint, the same exact tree inference (`ctree.marginals`) and the fitted prior weights
(a, b, c*) unless stated. HALT = `cpolicy.run_batch(order="frame_eig_chain", plan="wave", prior_weight=(a, b, c*))`.
"Wave rule" = after a node is asked, every node containing it or inside it is masked; when all remaining candidates
are masked the mask is cleared. Videos with fewer queryable nodes (≥ 4 s) than K get fewer calls ("mean calls").

| name (file suffix) | what changes against HALT |
|---|---|
| K = 0 (`halt`, budget 0) | scores before any call: the backbone prior with the weights (a, b, c*) through the tree |
| Uniform + Tree (`uniform8`, `uniform16`) | fixed question set, no selection: the K = 2^d equal-length disjoint windows that are the tree's nodes of depth d = log2 K (lengths ⌊T/K⌋ or ⌈T/K⌉; the tree splits [a, b) at a + ⌊(b − a)/2⌋, so the windows are tree nodes and no further snapping is needed). If a window would be shorter than 4 s, the deepest shallower depth whose nodes are all ≥ 4 s is used (videos under 32 s get fewer than 8 questions). One exact posterior with all answers |
| Uniform + Tree, filled (`uniform8_fill`, …) | as above; when fewer than K windows, the nodes of the next shallower depths (deepest first, left to right) are added up to K |
| Random + Tree (`random_r0..4`) | at each step a uniformly random candidate among those the wave rule leaves; 5 draws per checkpoint (generator key: draw, seed), metrics averaged over the draws per seed |
| One-shot EIG + Tree, sequential (`oneshot`) | HALT's score of every queryable node is computed once from the posterior before any call and never updated. The K nodes are picked greedily by that fixed score; redundancy among picks is handled only by the wave rule (a node nested with a picked node is skipped until the wave ends). Then one exact posterior with all K answers. The first K′ < K picks are the same for every K |
| One-shot EIG + Tree, joint (`oneshot_joint8`, `oneshot_joint16`) | from the same initial scores, the set of at most K pairwise disjoint nodes with the largest total score (exact max-sum dynamic programme on the tree, `cpolicy._plan_disjoint`; it treats the scores of disjoint nodes as additive). The plan can hold fewer than K nodes (short videos; a parent scoring more than its children together); the remaining calls follow the sequential one-shot rule |
| Node EIG (`node_eig`) | `order="eig"`, no plan: greedy mutual information between the answer and the node state, posterior updated after every answer (the paper's Table 3 row, here on the same checkpoints) |
| w/o wave (`nowave`) | HALT's score, `plan=None`: pure greedy, nested nodes never masked |
| disjoint only (`disjoint_only`) | HALT's score, `no_nested=True`: a node nested with an asked node can never be asked; the policy stops when nothing is left, so the budget it reaches is limited |
| tempering α (`temper_0.5`, `temper_0.75`, `temper_1.0`) | every answer's log-likelihood row multiplied by α (`ll_weight` hook, constant weight, scope "all"). Tempered posterior; the predictive distribution inside the question score is not tempered |
| weight L / weight 1 (`count_length`, `count_one`) | in `_frame_eig_chain` the mean per-second entropy reduction of the inside region (L seconds) and of the outside region is multiplied by L (plain frame sum) or by 1 (plain frame mean) instead of 1 + (L − 1) r; everything else identical |
| c = 1 (`c1`) | `prior_weight=(a, b, 1)` at inference on the same checkpoint. All checkpoints have fitted a = 1, b = 0, so this equals no prior weight at all. HALT does not use the `first` (first-level depth) argument, so nothing else depends on c. "Before" = this switch; the network, answer table and chain are the same (c* was fitted after training on the validation answers, without labels) |
| enumerated scores (`enum_exp.py`) | for candidate n and each of the 8 answer bins o, log P(o \| s) is written into n's row and the exact inference is rerun: I_t(n) = H(p_t) − Σ_o P(o \| D) H(P(y_t = 1 \| D, o)). `enum_sum` = Σ_t I_t (the brief's definition). `enum_chain` = HALT's weighting applied to the enumerated inside and outside sums. HALT's closed form is exact for the seconds inside n; outside n it uses only the change of P(G = 1). `halt_len` = the closed form with the plain sum. Consistency check Σ_o P(o) P(y_t \| o) = p_t: largest deviation 1.4e-7 |

## 2. What each experiment shows

**1. Coupling.** Questions help against the prior (K = 8: AP +8.3 / +5.2 / +7.9 on HateMM / HateClipSeg / DeHate). The
adaptive part is small: One-shot EIG (no posterior update between picks) is 1.3 ± 2.0 / 1.5 ± 0.4 / 0.9 ± 0.6 AP below
Full HALT at K = 8 and 0.2 ± 1.1 / 0.6 ± 0.3 / 0.3 ± 0.4 at K = 16, with equal ROC and W-AUC within the seed spread; on
HateMM and DeHate it asks 73% / 87% of the same questions. Uniform windows are 1.0 ± 1.6 / 3.6 ± 0.5 / 2.3 ± 1.0 AP
below HALT at K = 8 and have higher W-AUC on HateMM (82.4 vs 79.7) and DeHate (70.3 vs 69.2); Random is 3.3 / 1.7 / 4.5
below. Positive-video-only AP (diagnostic): on HateMM no row differs from the prior (K = 0 77.9, HALT 77.8) — the
pooled-AP gain there comes from video ranking (video ROC 85.9 → 94.1); on HateClipSeg and DeHate it rises
(67.9 → 72.3, 41.5 → 47.9). This goes against a claim that sequential posterior updating is what drives the result;
what is supported is "score-based selection + tree inference", with a clear margin over uniform windows only on
HateClipSeg and DeHate.

**2. Closed form vs enumeration.** HALT's score ranks candidates almost like the enumerated score with the same
weighting (Spearman .96 / .99 / .97; HALT's choice reaches 98.5–99.3% of the best enumerated value; same top-1 in
68% / 65% / 82% of steps) and costs 0.5–2 ms per step against 0.3–1.4 s (about 400–650×). Choosing by the enumerated
score does not improve K = 8 results: AP −2.6 ± 2.3 / −0.3 ± 0.3 / −1.4 ± 2.1 (`enum_chain`) and −1.1 ± 2.4 / −1.3 ± 0.7 /
−1.2 ± 1.5 (`enum_sum`) relative to HALT. Against the plain frame sum the closed form agrees less (Spearman .83 / .80 /
.93, top-1 48% / 20% / 70%), which is the effect of the weighting, not of the approximation. The exact score being
no better (nominally worse on HateMM) also means better information estimates do not translate into better
metrics here; the selection caveat above applies.

**3. Correlated evidence.** The wave rule gives +1.5 ± 0.2 / +0.3 ± 0.1 / +1.1 ± 1.3 AP at K = 8 (HateClipSeg below the
project's .01 threshold). Disjoint-only cannot spend the budget (mean reachable calls 9.7 / 43.2 / 2.4; on DeHate
most videos stop after 1–2 calls) and is 2.6 AP below HALT on DeHate. Calibration gets worse with more calls:
per-second NLL is lowest at K = 4 / 4 / 1 and rises to the full tree (HateMM .467 → .814, HateClipSeg .787 → 1.700,
DeHate .269 → .386); on DeHate the posterior at K = 8 is already less calibrated than the prior (per-second ECE
5.1 → 8.4, video ECE 9.9 → 16.4, video NLL .519 → .629). AP also falls beyond K = 8–16 on HateMM (72.7 → 68.3) and
DeHate (30.5 → 27.0). Tempering does not help at K = 8 (α = 0.5: AP 0.0 / −0.7 / −1.4) but reduces the decline at
large budgets (full tree, α = 0.5: AP +2.7 / +0.5 / +1.4, per-second NLL .652 / 1.232 / .334) without removing it; W-AUC
with α = 0.5 is higher on HateMM (+1.2 to +4.0) and lower on DeHate (−1.2 to −1.8). So answers are treated as more
independent than they are, the wave rule is a partial remedy at small budgets, and a constant temperature is not a fix.

**4. Effective count.** HALT's 1 + (L − 1) r is the best or tied AP on every corpus at both budgets, but neither
alternative loses clearly everywhere: frame sum (weight L) is 1.5 ± 1.8 / 2.7 ± 0.6 / 1.1 ± 1.1 below at K = 8 (0.2 on
DeHate at K = 16) and has higher W-AUC on HateMM (82.0 vs 79.7); frame mean (weight 1) is 3.4 ± 2.3 / 0.6 ± 0.5 /
1.3 ± 1.1 below. The two plain weights fail on different corpora (sum asks long intervals: 36 s vs 10 s on
HateClipSeg; mean asks short ones: 8.7 s vs 31 s on HateMM); the chain count sits between them. Only the HateClipSeg
difference to the frame sum exceeds the seed spread by a wide margin.

**5. Prior weight c\*.** Fitted c* is far below 1 (HateMM .178 / .171 / .108, HateClipSeg .150 / .211 / .104, DeHate
.113 / .015 / .251). Against c = 1 on the same checkpoint it improves per-second calibration before any call (ECE
12.6 → 10.7, 28.9 → 20.2, 10.1 → 5.1; NLL .633 → .523, 1.152 → .820, .392 → .271) and at K = 8 (ECE 12.4 → 9.7,
28.6 → 19.7, 14.3 → 8.4), and K = 8 AP by 3.8 ± 0.9 / 3.2 ± 0.1 / 5.3 ± 1.9. It does not touch the video prior
(a = 1, b = 0), so video-level calibration at K = 0 is identical and at K = 8 nearly so (video ECE 10.8 → 9.4,
12.0 → 10.9, 16.3 → 16.4). After c*, per-second ECE is still 10–20 on HateMM and HateClipSeg: the scores are better
calibrated, not calibrated. Reliability bins: `runs/20261212_halt_revision/controls/e5_reliability.json`.

## 3. Tables

Source of every number: the per-variant json files listed above, aggregated by `summarize.py`
(`runs/20261212_halt_revision/controls/tables.md`, `summary.json`).

### Experiment 1: coupling table

**E1, K = 8**

| corpus | variant | AP | ROC | W-AUC | pos-only AP (diag.) | video ROC of P(G) (diag.) | mean calls | ΔAP vs HALT (paired) |
|---|---|---|---|---|---|---|---|---|
| HateMM | K = 0 (prior) | 64.4 ± 1.5 | 83.3 ± 0.8 | 76.0 ± 0.4 | 77.9 ± 1.5 | 85.9 ± 0.5 | 0.00 ± 0.00 | 8.3 ± 3.4 |
| HateMM | Uniform + Tree | 71.7 ± 0.7 | 89.6 ± 0.4 | 82.4 ± 0.2 | 77.2 ± 0.7 | 93.3 ± 0.2 | 7.14 ± 0.00 | 1.0 ± 1.6 |
| HateMM | Uniform + Tree, filled | 71.8 ± 0.8 | 89.5 ± 0.4 | 82.2 ± 0.3 | 77.2 ± 0.7 | 93.5 ± 0.1 | 7.55 ± 0.00 | 1.0 ± 1.6 |
| HateMM | Random + Tree (5 draws) | 69.5 ± 1.1 | 86.9 ± 1.0 | 79.5 ± 0.3 | 77.1 ± 0.6 | 91.4 ± 0.1 | 7.63 ± 0.00 | 3.3 ± 1.6 |
| HateMM | One-shot EIG + Tree (sequential) | 71.4 ± 2.2 | 88.6 ± 1.2 | 80.1 ± 0.7 | 78.2 ± 1.5 | 94.0 ± 0.1 | 7.63 ± 0.00 | 1.3 ± 2.0 |
| HateMM | One-shot EIG + Tree (joint disjoint plan) | 69.9 ± 1.8 | 87.9 ± 1.1 | 79.2 ± 0.4 | 77.1 ± 0.9 | 93.1 ± 0.3 | 7.63 ± 0.00 | 2.8 ± 3.1 |
| HateMM | Node EIG (greedy, sequential) | 69.3 ± 1.4 | 88.8 ± 1.0 | 79.5 ± 1.1 | 75.6 ± 1.3 | 93.3 ± 0.1 | 7.63 ± 0.00 | 3.5 ± 0.7 |
| HateMM | Full HALT | 72.7 ± 2.0 | 89.8 ± 0.6 | 79.7 ± 1.4 | 77.8 ± 1.5 | 94.1 ± 0.3 | 7.63 ± 0.00 | 0.0 ± 0.0 |
| HateClipSeg | K = 0 (prior) | 65.7 ± 0.1 | 64.9 ± 0.2 | 59.2 ± 0.6 | 67.9 ± 0.3 | 68.1 ± 3.2 | 0.00 ± 0.00 | 5.2 ± 0.5 |
| HateClipSeg | Uniform + Tree | 67.3 ± 0.4 | 66.1 ± 0.5 | 60.2 ± 0.3 | 69.0 ± 0.4 | 83.9 ± 0.5 | 8.00 ± 0.00 | 3.6 ± 0.5 |
| HateClipSeg | Uniform + Tree, filled | 67.3 ± 0.4 | 66.1 ± 0.5 | 60.2 ± 0.3 | 69.0 ± 0.4 | 83.9 ± 0.5 | 8.00 ± 0.00 | 3.6 ± 0.5 |
| HateClipSeg | Random + Tree (5 draws) | 69.2 ± 0.3 | 68.2 ± 0.5 | 60.6 ± 0.7 | 70.8 ± 0.3 | 82.2 ± 3.5 | 8.00 ± 0.00 | 1.7 ± 0.4 |
| HateClipSeg | One-shot EIG + Tree (sequential) | 69.4 ± 0.8 | 69.0 ± 1.2 | 60.7 ± 1.6 | 70.9 ± 0.8 | 80.2 ± 3.9 | 8.00 ± 0.00 | 1.5 ± 0.4 |
| HateClipSeg | One-shot EIG + Tree (joint disjoint plan) | 69.0 ± 0.9 | 68.5 ± 1.3 | 60.8 ± 1.6 | 70.7 ± 0.9 | 79.7 ± 4.1 | 8.00 ± 0.00 | 1.8 ± 0.4 |
| HateClipSeg | Node EIG (greedy, sequential) | 69.8 ± 0.3 | 68.2 ± 0.3 | 60.3 ± 0.9 | 71.5 ± 0.4 | 78.1 ± 4.6 | 8.00 ± 0.00 | 1.1 ± 0.4 |
| HateClipSeg | Full HALT | 70.9 ± 0.6 | 70.0 ± 0.3 | 60.9 ± 0.5 | 72.3 ± 0.5 | 82.0 ± 2.3 | 8.00 ± 0.00 | 0.0 ± 0.0 |
| DeHate | K = 0 (prior) | 22.7 ± 1.3 | 71.2 ± 0.8 | 65.9 ± 2.5 | 41.5 ± 2.0 | 71.3 ± 1.2 | 0.00 ± 0.00 | 7.9 ± 1.2 |
| DeHate | Uniform + Tree | 28.3 ± 1.5 | 78.4 ± 0.3 | 70.3 ± 1.9 | 45.4 ± 0.6 | 78.2 ± 1.1 | 6.56 ± 0.00 | 2.3 ± 1.0 |
| DeHate | Uniform + Tree, filled | 28.2 ± 1.5 | 78.4 ± 0.3 | 70.2 ± 1.9 | 45.5 ± 0.6 | 78.1 ± 0.9 | 7.13 ± 0.00 | 2.3 ± 1.0 |
| DeHate | Random + Tree (5 draws) | 26.0 ± 1.1 | 76.1 ± 0.2 | 68.9 ± 2.0 | 44.5 ± 0.8 | 76.7 ± 1.1 | 7.26 ± 0.00 | 4.5 ± 1.3 |
| DeHate | One-shot EIG + Tree (sequential) | 29.7 ± 1.7 | 78.5 ± 0.4 | 68.7 ± 1.9 | 46.7 ± 0.3 | 79.0 ± 0.5 | 7.26 ± 0.00 | 0.9 ± 0.6 |
| DeHate | One-shot EIG + Tree (joint disjoint plan) | 28.5 ± 1.5 | 78.2 ± 0.4 | 70.2 ± 1.9 | 45.6 ± 0.5 | 78.4 ± 0.8 | 7.26 ± 0.00 | 2.1 ± 0.7 |
| DeHate | Node EIG (greedy, sequential) | 28.1 ± 1.3 | 78.7 ± 0.4 | 69.2 ± 2.2 | 46.1 ± 0.9 | 78.2 ± 0.2 | 7.26 ± 0.00 | 2.4 ± 1.8 |
| DeHate | Full HALT | 30.5 ± 1.6 | 78.6 ± 0.5 | 69.2 ± 1.5 | 47.9 ± 0.9 | 78.8 ± 0.4 | 7.26 ± 0.00 | 0.0 ± 0.0 |

**E1, K = 16**

| corpus | variant | AP | ROC | W-AUC | pos-only AP (diag.) | video ROC of P(G) (diag.) | mean calls | ΔAP vs HALT (paired) |
|---|---|---|---|---|---|---|---|---|
| HateMM | K = 0 (prior) | 64.4 ± 1.5 | 83.3 ± 0.8 | 76.0 ± 0.4 | 77.9 ± 1.5 | 85.9 ± 0.5 | 0.00 ± 0.00 | 8.4 ± 2.2 |
| HateMM | Uniform + Tree | 71.4 ± 1.0 | 89.4 ± 0.5 | 80.0 ± 0.1 | 77.1 ± 0.6 | 92.9 ± 0.4 | 12.52 ± 0.00 | 1.4 ± 0.3 |
| HateMM | Uniform + Tree, filled | 71.4 ± 1.0 | 89.4 ± 0.5 | 80.0 ± 0.3 | 77.1 ± 0.6 | 93.0 ± 0.3 | 13.94 ± 0.00 | 1.4 ± 0.3 |
| HateMM | Random + Tree (5 draws) | 70.7 ± 1.1 | 88.1 ± 0.9 | 79.5 ± 0.3 | 77.0 ± 0.6 | 92.2 ± 0.2 | 14.11 ± 0.00 | 2.1 ± 0.5 |
| HateMM | One-shot EIG + Tree (sequential) | 72.6 ± 1.7 | 89.1 ± 1.2 | 80.4 ± 0.3 | 78.6 ± 0.5 | 94.5 ± 0.2 | 14.11 ± 0.00 | 0.2 ± 1.1 |
| HateMM | One-shot EIG + Tree (joint disjoint plan) | 70.0 ± 1.8 | 87.9 ± 1.7 | 78.8 ± 0.5 | 76.9 ± 0.6 | 92.8 ± 0.3 | 14.11 ± 0.00 | 2.8 ± 1.4 |
| HateMM | Node EIG (greedy, sequential) | 70.6 ± 0.9 | 89.0 ± 0.3 | 79.9 ± 0.8 | 76.7 ± 0.7 | 93.7 ± 0.1 | 14.11 ± 0.00 | 2.2 ± 0.5 |
| HateMM | Full HALT | 72.8 ± 0.7 | 89.7 ± 0.4 | 79.2 ± 0.8 | 77.7 ± 0.1 | 94.2 ± 0.4 | 14.11 ± 0.00 | 0.0 ± 0.0 |
| HateClipSeg | K = 0 (prior) | 65.7 ± 0.1 | 64.9 ± 0.2 | 59.2 ± 0.6 | 67.9 ± 0.3 | 68.1 ± 3.2 | 0.00 ± 0.00 | 6.3 ± 0.7 |
| HateClipSeg | Uniform + Tree | 69.5 ± 0.5 | 67.8 ± 0.5 | 63.4 ± 0.3 | 71.1 ± 0.4 | 85.8 ± 0.7 | 16.00 ± 0.00 | 2.6 ± 0.6 |
| HateClipSeg | Uniform + Tree, filled | 69.5 ± 0.5 | 67.8 ± 0.5 | 63.4 ± 0.3 | 71.1 ± 0.4 | 85.8 ± 0.7 | 16.00 ± 0.00 | 2.6 ± 0.6 |
| HateClipSeg | Random + Tree (5 draws) | 70.9 ± 0.5 | 69.6 ± 0.4 | 63.2 ± 0.4 | 72.4 ± 0.5 | 85.5 ± 2.3 | 16.00 ± 0.00 | 1.2 ± 0.4 |
| HateClipSeg | One-shot EIG + Tree (sequential) | 71.4 ± 0.5 | 70.1 ± 0.5 | 60.9 ± 0.5 | 72.9 ± 0.5 | 84.6 ± 4.7 | 16.00 ± 0.00 | 0.6 ± 0.3 |
| HateClipSeg | One-shot EIG + Tree (joint disjoint plan) | 71.2 ± 0.6 | 69.8 ± 0.7 | 60.8 ± 0.6 | 72.8 ± 0.5 | 84.6 ± 4.6 | 16.00 ± 0.00 | 0.8 ± 0.2 |
| HateClipSeg | Node EIG (greedy, sequential) | 70.6 ± 0.4 | 68.9 ± 0.2 | 60.4 ± 1.2 | 72.2 ± 0.2 | 83.0 ± 1.9 | 16.00 ± 0.00 | 1.4 ± 0.5 |
| HateClipSeg | Full HALT | 72.0 ± 0.7 | 71.7 ± 0.2 | 63.6 ± 0.9 | 73.2 ± 0.8 | 86.3 ± 2.0 | 16.00 ± 0.00 | 0.0 ± 0.0 |
| DeHate | K = 0 (prior) | 22.7 ± 1.3 | 71.2 ± 0.8 | 65.9 ± 2.5 | 41.5 ± 2.0 | 71.3 ± 1.2 | 0.00 ± 0.00 | 6.6 ± 0.6 |
| DeHate | Uniform + Tree | 28.8 ± 1.5 | 78.4 ± 0.1 | 71.3 ± 1.9 | 45.7 ± 0.6 | 78.0 ± 0.9 | 10.66 ± 0.00 | 0.4 ± 0.6 |
| DeHate | Uniform + Tree, filled | 28.8 ± 1.7 | 78.6 ± 0.1 | 71.2 ± 1.6 | 46.5 ± 0.6 | 78.4 ± 0.7 | 12.63 ± 0.00 | 0.5 ± 0.4 |
| DeHate | Random + Tree (5 draws) | 27.3 ± 1.8 | 77.6 ± 0.4 | 70.4 ± 1.8 | 46.2 ± 0.8 | 77.8 ± 0.7 | 13.00 ± 0.00 | 1.9 ± 0.5 |
| DeHate | One-shot EIG + Tree (sequential) | 28.9 ± 2.1 | 79.4 ± 0.4 | 70.8 ± 1.3 | 47.3 ± 1.0 | 79.1 ± 0.2 | 13.00 ± 0.00 | 0.3 ± 0.4 |
| DeHate | One-shot EIG + Tree (joint disjoint plan) | 27.8 ± 1.7 | 78.7 ± 0.2 | 70.7 ± 2.1 | 46.1 ± 0.3 | 78.7 ± 0.8 | 13.00 ± 0.00 | 1.4 ± 0.4 |
| DeHate | Node EIG (greedy, sequential) | 27.3 ± 1.5 | 79.0 ± 0.4 | 71.3 ± 1.6 | 45.6 ± 0.5 | 78.2 ± 0.1 | 13.00 ± 0.00 | 2.0 ± 0.4 |
| DeHate | Full HALT | 29.2 ± 1.8 | 79.5 ± 0.4 | 71.1 ± 1.6 | 47.4 ± 0.8 | 78.8 ± 0.1 | 13.00 ± 0.00 | 0.0 ± 0.0 |

**E1: share of HALT's first 8 questions also asked by the variant (mean over videos, then seeds), and mean length of the first 8 asked intervals**

| corpus | variant | overlap with HALT ×100 | mean interval length |
|---|---|---|---|
| HateMM | halt | 100.0 ± 0.0 | 31.3 s |
| HateMM | oneshot | 73.1 ± 2.0 | 33.7 s |
| HateMM | oneshot_joint8 | 49.8 ± 0.6 | 13.3 s |
| HateMM | uniform8_fill | 31.7 ± 1.1 | 18.2 s |
| HateMM | random_r0 | 32.8 ± 1.2 | 9.1 s |
| HateMM | node_eig | 59.1 ± 3.5 | 38.6 s |
| HateMM | nowave | 87.8 ± 3.1 | 33.0 s |
| HateMM | count_length | 58.4 ± 4.4 | 41.4 s |
| HateMM | count_one | 56.7 ± 1.2 | 8.7 s |
| HateClipSeg | halt | 100.0 ± 0.0 | 10.0 s |
| HateClipSeg | oneshot | 48.0 ± 3.4 | 10.8 s |
| HateClipSeg | oneshot_joint8 | 43.6 ± 3.5 | 6.7 s |
| HateClipSeg | uniform8_fill | 1.5 ± 0.2 | 29.8 s |
| HateClipSeg | random_r0 | 8.9 ± 0.8 | 10.8 s |
| HateClipSeg | node_eig | 28.0 ± 1.4 | 16.4 s |
| HateClipSeg | nowave | 95.0 ± 1.4 | 10.7 s |
| HateClipSeg | count_length | 6.2 ± 3.9 | 36.0 s |
| HateClipSeg | count_one | 83.9 ± 4.4 | 4.6 s |
| DeHate | halt | 100.0 ± 0.0 | 33.7 s |
| DeHate | oneshot | 87.0 ± 3.6 | 36.0 s |
| DeHate | oneshot_joint8 | 43.7 ± 3.4 | 13.5 s |
| DeHate | uniform8_fill | 37.9 ± 3.0 | 13.9 s |
| DeHate | random_r0 | 38.7 ± 1.3 | 8.4 s |
| DeHate | node_eig | 85.2 ± 4.7 | 35.4 s |
| DeHate | nowave | 89.8 ± 5.0 | 33.8 s |
| DeHate | count_length | 88.0 ± 5.3 | 36.7 s |
| DeHate | count_one | 66.2 ± 9.4 | 18.7 s |

### Experiment 2: closed-form versus enumerated frame-level EIG

**E2, K = 8 metrics by the score that chooses the question (all test videos)**

| corpus | variant | AP | ROC | W-AUC | pos-only AP (diag.) | video ROC of P(G) (diag.) | mean calls | ΔAP vs HALT (paired) |
|---|---|---|---|---|---|---|---|---|
| HateMM | HALT closed form | 72.7 ± 2.0 | 89.8 ± 0.6 | 79.7 ± 1.4 | 77.8 ± 1.5 | 94.1 ± 0.3 | 7.63 ± 0.00 | 0.0 ± 0.0 |
| HateMM | enumerated, HALT weighting (enum_chain) | 70.1 ± 1.1 | 88.8 ± 0.6 | 78.8 ± 0.9 | 76.1 ± 0.3 | 93.6 ± 0.6 | 7.63 ± 0.00 | 2.6 ± 2.3 |
| HateMM | enumerated, plain frame sum (enum_sum) | 71.6 ± 2.7 | 89.7 ± 1.1 | 80.3 ± 0.5 | 76.6 ± 2.2 | 94.3 ± 0.1 | 7.63 ± 0.00 | 1.1 ± 2.4 |
| HateClipSeg | HALT closed form | 70.9 ± 0.6 | 70.0 ± 0.3 | 60.9 ± 0.5 | 72.3 ± 0.5 | 82.0 ± 2.3 | 8.00 ± 0.00 | 0.0 ± 0.0 |
| HateClipSeg | enumerated, HALT weighting (enum_chain) | 70.5 ± 0.4 | 69.6 ± 0.6 | 60.6 ± 1.2 | 72.0 ± 0.3 | 81.1 ± 3.9 | 8.00 ± 0.00 | 0.3 ± 0.3 |
| HateClipSeg | enumerated, plain frame sum (enum_sum) | 69.5 ± 0.5 | 68.6 ± 0.5 | 59.5 ± 2.3 | 71.0 ± 0.6 | 83.0 ± 3.1 | 8.00 ± 0.00 | 1.3 ± 0.7 |
| DeHate | HALT closed form | 30.5 ± 1.6 | 78.6 ± 0.5 | 69.2 ± 1.5 | 47.9 ± 0.9 | 78.8 ± 0.4 | 7.26 ± 0.00 | 0.0 ± 0.0 |
| DeHate | enumerated, HALT weighting (enum_chain) | 29.2 ± 1.8 | 78.4 ± 0.6 | 68.8 ± 1.5 | 46.6 ± 1.2 | 78.6 ± 0.4 | 7.26 ± 0.00 | 1.4 ± 2.1 |
| DeHate | enumerated, plain frame sum (enum_sum) | 29.4 ± 1.3 | 78.6 ± 0.5 | 68.8 ± 1.7 | 46.5 ± 1.1 | 78.8 ± 0.5 | 7.26 ± 0.00 | 1.2 ± 1.5 |

**E2: agreement on the same candidates along HALT's trajectory (steps 0–7), mean over steps, then seeds. Spearman on steps with ≥ 3 candidates, top-1 on ≥ 2, top-3 overlap on ≥ 4**

| corpus | pair (first ~ reference) | Spearman | top-1 same | top-3 overlap | first's choice in reference top-3 | reference value reached by first's choice | steps (≥ 2 cand.) |
|---|---|---|---|---|---|---|---|
| HateMM | halt ~ enum_chain | 0.959 ± 0.002 | 0.682 ± 0.046 | 0.811 ± 0.021 | 0.886 ± 0.025 | 0.985 ± 0.002 | 1507 |
| HateMM | halt_len ~ enum_sum | 0.809 ± 0.005 | 0.642 ± 0.013 | 0.652 ± 0.018 | 0.708 ± 0.017 | 0.952 ± 0.003 | 1507 |
| HateMM | halt ~ enum_sum | 0.831 ± 0.020 | 0.476 ± 0.056 | 0.645 ± 0.027 | 0.717 ± 0.015 | 0.937 ± 0.008 | 1507 |
| HateMM | node_eig ~ enum_sum | 0.886 ± 0.007 | 0.630 ± 0.033 | 0.665 ± 0.020 | 0.703 ± 0.026 | 0.944 ± 0.002 | 1507 |
| HateMM | enum_chain ~ enum_sum | 0.799 ± 0.021 | 0.390 ± 0.079 | 0.583 ± 0.037 | 0.686 ± 0.027 | 0.917 ± 0.012 | 1507 |
| HateClipSeg | halt ~ enum_chain | 0.988 ± 0.001 | 0.646 ± 0.019 | 0.764 ± 0.021 | 0.837 ± 0.019 | 0.992 ± 0.001 | 632 |
| HateClipSeg | halt_len ~ enum_sum | 0.502 ± 0.058 | 0.098 ± 0.042 | 0.142 ± 0.029 | 0.149 ± 0.030 | 0.819 ± 0.015 | 632 |
| HateClipSeg | halt ~ enum_sum | 0.803 ± 0.033 | 0.204 ± 0.032 | 0.348 ± 0.041 | 0.392 ± 0.056 | 0.942 ± 0.016 | 632 |
| HateClipSeg | node_eig ~ enum_sum | 0.863 ± 0.016 | 0.207 ± 0.029 | 0.328 ± 0.048 | 0.372 ± 0.044 | 0.922 ± 0.016 | 632 |
| HateClipSeg | enum_chain ~ enum_sum | 0.800 ± 0.043 | 0.295 ± 0.049 | 0.441 ± 0.037 | 0.536 ± 0.057 | 0.958 ± 0.012 | 632 |
| DeHate | halt ~ enum_chain | 0.966 ± 0.009 | 0.819 ± 0.084 | 0.897 ± 0.047 | 0.956 ± 0.023 | 0.993 ± 0.004 | 7808 |
| DeHate | halt_len ~ enum_sum | 0.946 ± 0.021 | 0.878 ± 0.034 | 0.898 ± 0.042 | 0.956 ± 0.015 | 0.991 ± 0.004 | 7808 |
| DeHate | halt ~ enum_sum | 0.926 ± 0.030 | 0.696 ± 0.100 | 0.874 ± 0.047 | 0.940 ± 0.015 | 0.962 ± 0.020 | 7808 |
| DeHate | node_eig ~ enum_sum | 0.926 ± 0.007 | 0.828 ± 0.011 | 0.863 ± 0.024 | 0.919 ± 0.007 | 0.979 ± 0.003 | 7808 |
| DeHate | enum_chain ~ enum_sum | 0.900 ± 0.040 | 0.668 ± 0.156 | 0.826 ± 0.075 | 0.900 ± 0.043 | 0.950 ± 0.033 | 7808 |

**E2: HALT ~ enum_chain by step (Spearman / top-1 same), mean over seeds**

| corpus | step 0 | step 1 | step 2 | step 3 | step 4 | step 5 | step 6 | step 7 |
|---|---|---|---|---|---|---|---|---|
| HateMM | 0.967 / 0.638 | 0.950 / 0.688 | 0.961 / 0.740 | 0.957 / 0.678 | 0.961 / 0.679 | 0.956 / 0.662 | 0.950 / 0.668 | 0.966 / 0.703 |
| HateClipSeg | 0.990 / 0.654 | 0.987 / 0.662 | 0.987 / 0.574 | 0.986 / 0.633 | 0.989 / 0.608 | 0.989 / 0.709 | 0.986 / 0.696 | 0.988 / 0.633 |
| DeHate | 0.961 / 0.735 | 0.964 / 0.822 | 0.969 / 0.843 | 0.969 / 0.852 | 0.966 / 0.820 | 0.964 / 0.828 | 0.965 / 0.847 | 0.972 / 0.822 |

**E2: time to score all candidates of one video at one step (ms, mean over videos and steps, 1 CPU thread, machine shared with the other control runs), mean over seeds**

| corpus | Node EIG | HALT closed form | enumerated | exact posterior (needed once per step by all) | median enumerated / HALT | mean candidates |
|---|---|---|---|---|---|---|
| HateMM | 0.051 | 1.06 | 709 | 6.5 | 513× | 40.8 |
| HateClipSeg | 0.071 | 2.19 | 1444 | 9.6 | 656× | 83.9 |
| DeHate | 0.039 | 0.49 | 284 | 5.0 | 403× | 29.7 |

HateMM: largest |Σ_o P(o) P(y_t | o) − p_t| over all enumerations 1.4e-07

HateClipSeg: largest |Σ_o P(o) P(y_t | o) − p_t| over all enumerations 1.1e-07

DeHate: largest |Σ_o P(o) P(y_t | o) − p_t| over all enumerations 1.0e-07

### Experiment 3: correlated evidence

**E3 (a, b), K = 8**

| corpus | variant | AP | ROC | W-AUC | pos-only AP (diag.) | video ROC of P(G) (diag.) | mean calls | ΔAP vs HALT (paired) |
|---|---|---|---|---|---|---|---|---|
| HateMM | Full HALT (wave) | 72.7 ± 2.0 | 89.8 ± 0.6 | 79.7 ± 1.4 | 77.8 ± 1.5 | 94.1 ± 0.3 | 7.63 ± 0.00 | 0.0 ± 0.0 |
| HateMM | w/o wave (pure greedy) | 71.2 ± 2.1 | 89.2 ± 1.0 | 77.4 ± 1.0 | 76.4 ± 1.4 | 94.2 ± 0.1 | 7.63 ± 0.00 | 1.5 ± 0.2 |
| HateMM | disjoint only | 72.2 ± 2.0 | 88.9 ± 0.7 | 79.2 ± 1.1 | 78.3 ± 1.3 | 92.3 ± 0.1 | 4.36 ± 0.41 | 0.6 ± 0.4 |
| HateClipSeg | Full HALT (wave) | 70.9 ± 0.6 | 70.0 ± 0.3 | 60.9 ± 0.5 | 72.3 ± 0.5 | 82.0 ± 2.3 | 8.00 ± 0.00 | 0.0 ± 0.0 |
| HateClipSeg | w/o wave (pure greedy) | 70.6 ± 0.5 | 70.0 ± 0.3 | 60.4 ± 0.7 | 72.0 ± 0.4 | 80.4 ± 3.5 | 8.00 ± 0.00 | 0.3 ± 0.1 |
| HateClipSeg | disjoint only | 70.5 ± 1.0 | 69.3 ± 1.3 | 60.6 ± 0.7 | 72.0 ± 0.8 | 81.6 ± 2.6 | 7.63 ± 0.26 | 0.4 ± 0.6 |
| DeHate | Full HALT (wave) | 30.5 ± 1.6 | 78.6 ± 0.5 | 69.2 ± 1.5 | 47.9 ± 0.9 | 78.8 ± 0.4 | 7.26 ± 0.00 | 0.0 ± 0.0 |
| DeHate | w/o wave (pure greedy) | 29.4 ± 1.4 | 78.4 ± 0.6 | 68.3 ± 1.9 | 47.1 ± 0.4 | 78.5 ± 0.3 | 7.26 ± 0.00 | 1.1 ± 1.3 |
| DeHate | disjoint only | 27.9 ± 1.3 | 75.7 ± 0.5 | 67.4 ± 1.4 | 44.2 ± 1.2 | 77.2 ± 1.4 | 2.18 ± 0.49 | 2.6 ± 1.4 |

**E3 (a, b), K = 16**

| corpus | variant | AP | ROC | W-AUC | pos-only AP (diag.) | video ROC of P(G) (diag.) | mean calls | ΔAP vs HALT (paired) |
|---|---|---|---|---|---|---|---|---|
| HateMM | Full HALT (wave) | 72.8 ± 0.7 | 89.7 ± 0.4 | 79.2 ± 0.8 | 77.7 ± 0.1 | 94.2 ± 0.4 | 14.11 ± 0.00 | 0.0 ± 0.0 |
| HateMM | w/o wave (pure greedy) | 72.0 ± 0.8 | 89.4 ± 0.5 | 77.3 ± 0.6 | 76.9 ± 0.2 | 94.1 ± 0.4 | 14.11 ± 0.00 | 0.8 ± 0.4 |
| HateMM | disjoint only | 72.4 ± 1.5 | 88.7 ± 0.8 | 78.3 ± 0.6 | 78.6 ± 0.9 | 92.3 ± 0.2 | 6.46 ± 0.56 | 0.5 ± 0.8 |
| HateClipSeg | Full HALT (wave) | 72.0 ± 0.7 | 71.7 ± 0.2 | 63.6 ± 0.9 | 73.2 ± 0.8 | 86.3 ± 2.0 | 16.00 ± 0.00 | 0.0 ± 0.0 |
| HateClipSeg | w/o wave (pure greedy) | 71.8 ± 0.5 | 70.5 ± 0.1 | 63.3 ± 0.6 | 73.4 ± 0.4 | 83.9 ± 3.0 | 16.00 ± 0.00 | 0.2 ± 0.3 |
| HateClipSeg | disjoint only | 71.7 ± 0.9 | 71.1 ± 0.9 | 63.6 ± 1.5 | 73.0 ± 0.8 | 85.3 ± 2.6 | 15.06 ± 0.63 | 0.3 ± 0.3 |
| DeHate | Full HALT (wave) | 29.2 ± 1.8 | 79.5 ± 0.4 | 71.1 ± 1.6 | 47.4 ± 0.8 | 78.8 ± 0.1 | 13.00 ± 0.00 | 0.0 ± 0.0 |
| DeHate | w/o wave (pure greedy) | 28.4 ± 2.2 | 78.9 ± 0.3 | 70.7 ± 1.4 | 46.9 ± 1.1 | 78.3 ± 0.2 | 13.00 ± 0.00 | 0.9 ± 0.6 |
| DeHate | disjoint only | 26.5 ± 2.4 | 75.7 ± 0.5 | 67.4 ± 1.4 | 43.0 ± 2.1 | 77.2 ± 1.4 | 2.30 ± 0.58 | 2.7 ± 0.9 |

**E3 (b) disjoint only at its largest reachable budget**

| corpus | variant | AP | ROC | W-AUC | pos-only AP (diag.) | video ROC of P(G) (diag.) | mean calls | max calls of a video |
|---|---|---|---|---|---|---|---|---|
| HateMM | disjoint only, all it can ask | 72.0 ± 2.3 | 88.3 ± 1.2 | 78.5 ± 1.3 | 78.2 ± 1.6 | 92.4 ± 0.1 | 9.67 ± 0.71 | 64 ± 0 |
| HateClipSeg | disjoint only, all it can ask | 74.1 ± 0.6 | 71.8 ± 0.8 | 66.1 ± 0.2 | 75.6 ± 0.6 | 88.8 ± 0.9 | 43.20 ± 2.28 | 64 ± 0 |
| DeHate | disjoint only, all it can ask | 26.0 ± 2.9 | 75.7 ± 0.5 | 67.3 ± 1.4 | 42.9 ± 2.1 | 77.2 ± 1.4 | 2.36 ± 0.62 | 25 ± 12 |

**E3 (c) likelihood tempering, AP by budget**

| corpus | α | K = 8 | K = 16 | K = 32 | K = 64 | K = full |
|---|---|---|---|---|---|---|
| HateMM | 0.5 | 72.7 ± 2.0 | 73.7 ± 1.3 | 73.3 ± 1.5 | 72.2 ± 1.1 | 71.0 ± 1.1 |
| HateMM | 0.75 | 72.8 ± 2.0 | 73.8 ± 0.6 | 72.5 ± 1.7 | 70.7 ± 1.0 | 69.5 ± 0.9 |
| HateMM | 1.0 (hook) | 72.7 ± 2.0 | 72.8 ± 0.7 | 71.7 ± 1.3 | 69.7 ± 1.0 | 68.3 ± 0.6 |
| HateMM | HALT (no hook) | 72.7 ± 2.0 | 72.8 ± 0.7 | 71.7 ± 1.3 | 69.7 ± 1.0 | 68.3 ± 0.6 |
| HateClipSeg | 0.5 | 70.2 ± 0.4 | 71.7 ± 0.3 | 72.8 ± 0.6 | 73.8 ± 0.5 | 73.3 ± 0.5 |
| HateClipSeg | 0.75 | 70.3 ± 0.4 | 71.6 ± 0.5 | 72.8 ± 0.7 | 73.8 ± 0.6 | 73.1 ± 0.5 |
| HateClipSeg | 1.0 (hook) | 70.9 ± 0.6 | 72.0 ± 0.7 | 72.8 ± 0.6 | 73.7 ± 0.5 | 72.8 ± 0.4 |
| HateClipSeg | HALT (no hook) | 70.9 ± 0.6 | 72.0 ± 0.7 | 72.8 ± 0.6 | 73.7 ± 0.5 | 72.8 ± 0.4 |
| DeHate | 0.5 | 29.1 ± 1.9 | 28.7 ± 1.7 | 28.7 ± 2.1 | 28.6 ± 1.8 | 28.4 ± 1.8 |
| DeHate | 0.75 | 29.5 ± 1.3 | 28.8 ± 2.0 | 28.2 ± 2.2 | 28.0 ± 2.0 | 27.6 ± 2.0 |
| DeHate | 1.0 (hook) | 30.5 ± 1.6 | 29.2 ± 1.8 | 27.8 ± 2.6 | 27.2 ± 2.3 | 27.0 ± 2.3 |
| DeHate | HALT (no hook) | 30.5 ± 1.6 | 29.2 ± 1.8 | 27.8 ± 2.6 | 27.2 ± 2.3 | 27.0 ± 2.3 |

**E3 (c) likelihood tempering, W-AUC by budget**

| corpus | α | K = 8 | K = 16 | K = 32 | K = 64 | K = full |
|---|---|---|---|---|---|---|
| HateMM | 0.5 | 80.9 ± 0.9 | 82.2 ± 0.3 | 83.0 ± 1.0 | 82.2 ± 0.5 | 82.2 ± 0.6 |
| HateMM | 0.75 | 80.8 ± 1.2 | 81.1 ± 0.5 | 80.7 ± 1.0 | 80.0 ± 0.8 | 79.8 ± 0.7 |
| HateMM | 1.0 (hook) | 79.7 ± 1.4 | 79.2 ± 0.8 | 79.0 ± 0.8 | 78.2 ± 0.7 | 78.2 ± 0.4 |
| HateMM | HALT (no hook) | 79.7 ± 1.4 | 79.2 ± 0.8 | 79.0 ± 0.8 | 78.2 ± 0.7 | 78.2 ± 0.4 |
| HateClipSeg | 0.5 | 60.7 ± 0.0 | 64.4 ± 0.6 | 66.6 ± 1.0 | 67.4 ± 0.3 | 66.0 ± 0.2 |
| HateClipSeg | 0.75 | 60.0 ± 1.1 | 63.2 ± 0.6 | 66.4 ± 0.9 | 67.3 ± 0.4 | 65.6 ± 0.2 |
| HateClipSeg | 1.0 (hook) | 60.9 ± 0.5 | 63.6 ± 0.9 | 65.7 ± 0.7 | 66.6 ± 0.3 | 65.3 ± 0.1 |
| HateClipSeg | HALT (no hook) | 60.9 ± 0.5 | 63.6 ± 0.9 | 65.7 ± 0.7 | 66.6 ± 0.3 | 65.3 ± 0.1 |
| DeHate | 0.5 | 67.7 ± 2.4 | 69.3 ± 2.0 | 70.6 ± 2.2 | 71.7 ± 1.8 | 72.0 ± 1.9 |
| DeHate | 0.75 | 68.4 ± 2.1 | 70.0 ± 1.5 | 71.4 ± 1.5 | 72.5 ± 1.4 | 72.8 ± 1.5 |
| DeHate | 1.0 (hook) | 69.2 ± 1.5 | 71.1 ± 1.6 | 72.2 ± 1.1 | 72.9 ± 1.2 | 73.2 ± 1.1 |
| DeHate | HALT (no hook) | 69.2 ± 1.5 | 71.1 ± 1.6 | 72.2 ± 1.1 | 72.9 ± 1.2 | 73.2 ± 1.1 |

**E3 (c) likelihood tempering, ROC by budget**

| corpus | α | K = 8 | K = 16 | K = 32 | K = 64 | K = full |
|---|---|---|---|---|---|---|
| HateMM | 0.5 | 89.4 ± 0.8 | 90.0 ± 0.6 | 90.0 ± 0.8 | 89.7 ± 0.6 | 89.4 ± 0.7 |
| HateMM | 0.75 | 89.7 ± 0.7 | 90.2 ± 0.5 | 89.7 ± 0.8 | 88.7 ± 0.6 | 88.3 ± 0.4 |
| HateMM | 1.0 (hook) | 89.8 ± 0.6 | 89.7 ± 0.4 | 89.2 ± 0.6 | 88.0 ± 0.4 | 87.5 ± 0.2 |
| HateMM | HALT (no hook) | 89.8 ± 0.6 | 89.7 ± 0.4 | 89.2 ± 0.6 | 88.0 ± 0.4 | 87.5 ± 0.2 |
| HateClipSeg | 0.5 | 69.5 ± 0.1 | 71.2 ± 0.2 | 72.5 ± 0.5 | 72.3 ± 0.5 | 70.7 ± 0.6 |
| HateClipSeg | 0.75 | 69.9 ± 0.3 | 71.2 ± 0.2 | 72.0 ± 0.6 | 71.8 ± 0.7 | 70.2 ± 0.7 |
| HateClipSeg | 1.0 (hook) | 70.0 ± 0.3 | 71.7 ± 0.2 | 72.1 ± 0.8 | 71.6 ± 0.7 | 69.7 ± 0.6 |
| HateClipSeg | HALT (no hook) | 70.0 ± 0.3 | 71.7 ± 0.2 | 72.1 ± 0.8 | 71.6 ± 0.7 | 69.7 ± 0.6 |
| DeHate | 0.5 | 77.4 ± 0.5 | 78.6 ± 0.4 | 79.3 ± 0.3 | 79.7 ± 0.3 | 79.6 ± 0.4 |
| DeHate | 0.75 | 78.2 ± 0.4 | 79.3 ± 0.4 | 79.5 ± 0.3 | 79.9 ± 0.3 | 79.6 ± 0.6 |
| DeHate | 1.0 (hook) | 78.6 ± 0.5 | 79.5 ± 0.4 | 79.5 ± 0.3 | 79.7 ± 0.3 | 79.4 ± 0.6 |
| DeHate | HALT (no hook) | 78.6 ± 0.5 | 79.5 ± 0.4 | 79.5 ± 0.3 | 79.7 ± 0.3 | 79.4 ± 0.6 |

**E3 (d) HALT: per-second ECE ×100 by budget (diagnostic, not evaluator)**

| corpus | K = 0 | K = 1 | K = 2 | K = 4 | K = 8 | K = 16 | K = 32 | K = 64 | K = full |
|---|---|---|---|---|---|---|---|---|---|
| HateMM | 10.7 ± 1.4 | 10.3 ± 2.0 | 10.1 ± 1.8 | 9.7 ± 1.1 | 9.7 ± 0.9 | 9.7 ± 0.4 | 10.1 ± 0.2 | 10.9 ± 0.5 | 11.5 ± 0.5 |
| HateClipSeg | 20.2 ± 5.7 | 19.7 ± 6.0 | 20.0 ± 5.6 | 19.5 ± 5.0 | 19.7 ± 3.7 | 21.5 ± 2.9 | 23.6 ± 1.3 | 24.6 ± 0.8 | 25.8 ± 0.7 |
| DeHate | 5.1 ± 1.4 | 5.5 ± 1.6 | 6.2 ± 1.7 | 7.4 ± 2.0 | 8.4 ± 2.0 | 9.7 ± 2.0 | 10.7 ± 2.2 | 11.4 ± 2.3 | 11.6 ± 2.4 |

**E3 (d) HALT: per-second NLL by budget (diagnostic, not evaluator)**

| corpus | K = 0 | K = 1 | K = 2 | K = 4 | K = 8 | K = 16 | K = 32 | K = 64 | K = full |
|---|---|---|---|---|---|---|---|---|---|
| HateMM | 0.523 ± 0.025 | 0.493 ± 0.016 | 0.474 ± 0.012 | 0.467 ± 0.006 | 0.473 ± 0.009 | 0.536 ± 0.003 | 0.609 ± 0.006 | 0.726 ± 0.020 | 0.814 ± 0.011 |
| HateClipSeg | 0.820 ± 0.105 | 0.800 ± 0.098 | 0.788 ± 0.080 | 0.787 ± 0.056 | 0.806 ± 0.044 | 0.865 ± 0.052 | 0.981 ± 0.033 | 1.223 ± 0.015 | 1.700 ± 0.016 |
| DeHate | 0.271 ± 0.009 | 0.269 ± 0.012 | 0.272 ± 0.012 | 0.285 ± 0.016 | 0.299 ± 0.022 | 0.323 ± 0.030 | 0.352 ± 0.040 | 0.374 ± 0.049 | 0.386 ± 0.053 |

**E3 (d) HALT: video ECE ×100 by budget (diagnostic, not evaluator)**

| corpus | K = 0 | K = 1 | K = 2 | K = 4 | K = 8 | K = 16 | K = 32 | K = 64 | K = full |
|---|---|---|---|---|---|---|---|---|---|
| HateMM | 14.3 ± 1.0 | 11.1 ± 1.0 | 10.9 ± 0.6 | 9.5 ± 1.4 | 9.4 ± 1.4 | 9.8 ± 1.1 | 10.4 ± 1.6 | 11.1 ± 1.0 | 11.3 ± 0.5 |
| HateClipSeg | 14.2 ± 1.2 | 13.1 ± 2.0 | 12.7 ± 1.5 | 11.7 ± 0.4 | 10.9 ± 0.6 | 11.9 ± 1.1 | 11.7 ± 1.4 | 14.4 ± 1.4 | 16.8 ± 0.8 |
| DeHate | 9.9 ± 4.7 | 10.0 ± 4.8 | 11.3 ± 4.3 | 14.1 ± 2.6 | 16.4 ± 2.1 | 18.7 ± 1.8 | 20.1 ± 2.2 | 21.0 ± 2.1 | 21.4 ± 2.1 |

**E3 (d) HALT: video NLL by budget (diagnostic, not evaluator)**

| corpus | K = 0 | K = 1 | K = 2 | K = 4 | K = 8 | K = 16 | K = 32 | K = 64 | K = full |
|---|---|---|---|---|---|---|---|---|---|
| HateMM | 0.711 ± 0.113 | 0.624 ± 0.090 | 0.573 ± 0.079 | 0.510 ± 0.035 | 0.509 ± 0.006 | 0.595 ± 0.010 | 0.727 ± 0.042 | 0.842 ± 0.050 | 0.911 ± 0.044 |
| HateClipSeg | 0.580 ± 0.067 | 0.539 ± 0.059 | 0.514 ± 0.044 | 0.483 ± 0.012 | 0.466 ± 0.016 | 0.435 ± 0.033 | 0.425 ± 0.039 | 0.590 ± 0.063 | 1.056 ± 0.066 |
| DeHate | 0.519 ± 0.049 | 0.502 ± 0.048 | 0.503 ± 0.049 | 0.543 ± 0.033 | 0.629 ± 0.018 | 0.798 ± 0.032 | 1.021 ± 0.048 | 1.228 ± 0.062 | 1.306 ± 0.071 |

**E3 (d) α = 0.5: per-second ECE ×100 by budget (diagnostic, not evaluator)**

| corpus | K = 8 | K = 16 | K = 32 | K = 64 | K = full |
|---|---|---|---|---|---|
| HateMM | 10.1 ± 1.2 | 9.7 ± 1.1 | 9.6 ± 0.4 | 10.1 ± 0.4 | 10.5 ± 0.6 |
| HateClipSeg | 19.7 ± 4.9 | 20.0 ± 4.4 | 20.7 ± 3.1 | 22.2 ± 1.1 | 23.4 ± 0.9 |
| DeHate | 6.9 ± 1.8 | 7.9 ± 2.0 | 9.1 ± 2.1 | 9.8 ± 2.1 | 10.0 ± 2.2 |

**E3 (d) α = 0.5: per-second NLL by budget (diagnostic, not evaluator)**

| corpus | K = 8 | K = 16 | K = 32 | K = 64 | K = full |
|---|---|---|---|---|---|
| HateMM | 0.448 ± 0.010 | 0.471 ± 0.007 | 0.521 ± 0.022 | 0.593 ± 0.016 | 0.652 ± 0.010 |
| HateClipSeg | 0.779 ± 0.054 | 0.795 ± 0.057 | 0.843 ± 0.057 | 0.975 ± 0.049 | 1.232 ± 0.012 |
| DeHate | 0.277 ± 0.015 | 0.291 ± 0.021 | 0.310 ± 0.029 | 0.327 ± 0.037 | 0.334 ± 0.041 |

**E3 (d) α = 0.5: video ECE ×100 by budget (diagnostic, not evaluator)**

| corpus | K = 8 | K = 16 | K = 32 | K = 64 | K = full |
|---|---|---|---|---|---|
| HateMM | 9.6 ± 0.5 | 9.7 ± 0.5 | 10.1 ± 0.8 | 9.8 ± 0.7 | 10.0 ± 0.7 |
| HateClipSeg | 12.1 ± 1.2 | 12.0 ± 0.5 | 12.9 ± 1.1 | 12.2 ± 2.2 | 16.6 ± 0.8 |
| DeHate | 12.2 ± 3.3 | 13.7 ± 3.1 | 15.1 ± 3.0 | 15.8 ± 2.9 | 16.0 ± 2.8 |

**E3 (d) α = 0.5: video NLL by budget (diagnostic, not evaluator)**

| corpus | K = 8 | K = 16 | K = 32 | K = 64 | K = full |
|---|---|---|---|---|---|
| HateMM | 0.507 ± 0.048 | 0.518 ± 0.036 | 0.620 ± 0.013 | 0.671 ± 0.007 | 0.736 ± 0.004 |
| HateClipSeg | 0.477 ± 0.021 | 0.441 ± 0.021 | 0.414 ± 0.053 | 0.450 ± 0.078 | 0.647 ± 0.057 |
| DeHate | 0.511 ± 0.040 | 0.564 ± 0.037 | 0.654 ± 0.042 | 0.739 ± 0.052 | 0.785 ± 0.051 |

### Experiment 4: effective-count control

**E4, K = 8**

| corpus | variant | AP | ROC | W-AUC | pos-only AP (diag.) | video ROC of P(G) (diag.) | mean calls | ΔAP vs HALT (paired) |
|---|---|---|---|---|---|---|---|---|
| HateMM | weight L (frame sum) | 71.2 ± 1.4 | 89.5 ± 0.7 | 82.0 ± 0.4 | 77.0 ± 0.7 | 93.7 ± 0.2 | 7.63 ± 0.00 | 1.5 ± 1.8 |
| HateMM | weight 1 (frame mean) | 69.3 ± 2.3 | 86.5 ± 1.8 | 78.0 ± 0.9 | 77.3 ± 1.5 | 91.9 ± 0.5 | 7.63 ± 0.00 | 3.4 ± 2.3 |
| HateMM | 1 + (L − 1) r (HALT) | 72.7 ± 2.0 | 89.8 ± 0.6 | 79.7 ± 1.4 | 77.8 ± 1.5 | 94.1 ± 0.3 | 7.63 ± 0.00 | 0.0 ± 0.0 |
| HateMM | HALT through the callable hook (check) | 72.7 ± 2.0 | 89.8 ± 0.6 | 79.7 ± 1.4 | 77.8 ± 1.5 | 94.1 ± 0.3 | 7.63 ± 0.00 | 0.0 ± 0.0 |
| HateClipSeg | weight L (frame sum) | 68.2 ± 0.3 | 67.1 ± 0.0 | 60.4 ± 0.5 | 69.6 ± 0.3 | 85.4 ± 1.5 | 8.00 ± 0.00 | 2.7 ± 0.6 |
| HateClipSeg | weight 1 (frame mean) | 70.2 ± 0.8 | 69.2 ± 0.9 | 60.8 ± 0.7 | 72.0 ± 0.4 | 80.2 ± 2.4 | 8.00 ± 0.00 | 0.6 ± 0.5 |
| HateClipSeg | 1 + (L − 1) r (HALT) | 70.9 ± 0.6 | 70.0 ± 0.3 | 60.9 ± 0.5 | 72.3 ± 0.5 | 82.0 ± 2.3 | 8.00 ± 0.00 | 0.0 ± 0.0 |
| HateClipSeg | HALT through the callable hook (check) | 70.9 ± 0.6 | 70.0 ± 0.3 | 60.9 ± 0.5 | 72.3 ± 0.5 | 82.0 ± 2.3 | 8.00 ± 0.00 | 0.0 ± 0.0 |
| DeHate | weight L (frame sum) | 29.4 ± 1.8 | 78.7 ± 0.4 | 69.0 ± 2.6 | 46.4 ± 0.8 | 79.0 ± 0.5 | 7.26 ± 0.00 | 1.1 ± 1.1 |
| DeHate | weight 1 (frame mean) | 29.3 ± 1.4 | 78.0 ± 0.4 | 69.0 ± 1.3 | 46.7 ± 0.6 | 77.8 ± 0.6 | 7.26 ± 0.00 | 1.3 ± 1.1 |
| DeHate | 1 + (L − 1) r (HALT) | 30.5 ± 1.6 | 78.6 ± 0.5 | 69.2 ± 1.5 | 47.9 ± 0.9 | 78.8 ± 0.4 | 7.26 ± 0.00 | 0.0 ± 0.0 |
| DeHate | HALT through the callable hook (check) | 30.5 ± 1.6 | 78.6 ± 0.5 | 69.2 ± 1.5 | 47.9 ± 0.9 | 78.8 ± 0.4 | 7.26 ± 0.00 | 0.0 ± 0.0 |

**E4, K = 16**

| corpus | variant | AP | ROC | W-AUC | pos-only AP (diag.) | video ROC of P(G) (diag.) | mean calls | ΔAP vs HALT (paired) |
|---|---|---|---|---|---|---|---|---|
| HateMM | weight L (frame sum) | 71.3 ± 1.4 | 89.3 ± 0.7 | 81.6 ± 0.5 | 76.9 ± 0.8 | 94.2 ± 0.1 | 14.11 ± 0.00 | 1.5 ± 0.7 |
| HateMM | weight 1 (frame mean) | 70.7 ± 1.5 | 87.4 ± 1.3 | 78.6 ± 0.3 | 77.2 ± 0.9 | 92.5 ± 0.3 | 14.11 ± 0.00 | 2.1 ± 1.2 |
| HateMM | 1 + (L − 1) r (HALT) | 72.8 ± 0.7 | 89.7 ± 0.4 | 79.2 ± 0.8 | 77.7 ± 0.1 | 94.2 ± 0.4 | 14.11 ± 0.00 | 0.0 ± 0.0 |
| HateMM | HALT through the callable hook (check) | 72.8 ± 0.7 | 89.7 ± 0.4 | 79.2 ± 0.8 | 77.7 ± 0.1 | 94.2 ± 0.4 | 14.11 ± 0.00 | 0.0 ± 0.0 |
| HateClipSeg | weight L (frame sum) | 68.4 ± 0.1 | 66.4 ± 0.6 | 61.9 ± 0.3 | 70.0 ± 0.1 | 85.3 ± 1.1 | 16.00 ± 0.00 | 3.6 ± 0.8 |
| HateClipSeg | weight 1 (frame mean) | 71.6 ± 0.9 | 70.7 ± 0.7 | 62.2 ± 0.9 | 73.1 ± 0.8 | 85.7 ± 3.9 | 16.00 ± 0.00 | 0.4 ± 0.5 |
| HateClipSeg | 1 + (L − 1) r (HALT) | 72.0 ± 0.7 | 71.7 ± 0.2 | 63.6 ± 0.9 | 73.2 ± 0.8 | 86.3 ± 2.0 | 16.00 ± 0.00 | 0.0 ± 0.0 |
| HateClipSeg | HALT through the callable hook (check) | 72.0 ± 0.7 | 71.7 ± 0.2 | 63.6 ± 0.9 | 73.2 ± 0.8 | 86.3 ± 2.0 | 16.00 ± 0.00 | 0.0 ± 0.0 |
| DeHate | weight L (frame sum) | 29.1 ± 2.1 | 79.5 ± 0.4 | 71.1 ± 1.5 | 47.3 ± 1.0 | 79.0 ± 0.3 | 13.00 ± 0.00 | 0.2 ± 0.2 |
| DeHate | weight 1 (frame mean) | 28.3 ± 2.2 | 79.4 ± 0.4 | 70.7 ± 1.5 | 46.6 ± 1.3 | 78.3 ± 0.4 | 13.00 ± 0.00 | 0.9 ± 0.8 |
| DeHate | 1 + (L − 1) r (HALT) | 29.2 ± 1.8 | 79.5 ± 0.4 | 71.1 ± 1.6 | 47.4 ± 0.8 | 78.8 ± 0.1 | 13.00 ± 0.00 | 0.0 ± 0.0 |
| DeHate | HALT through the callable hook (check) | 29.2 ± 1.8 | 79.5 ± 0.4 | 71.1 ± 1.6 | 47.4 ± 0.8 | 78.8 ± 0.1 | 13.00 ± 0.00 | 0.0 ± 0.0 |

switch rate r per corpus / seed: HateMM 0.0398, 0.0221, 0.0321; HateClipSeg 0.0264, 0.0194, 0.0311; DeHate 0.0262, 0.0419, 0.0905

### Experiment 5: label-free prior weight c*

fitted (a, b, c*) per corpus / seed: HateMM (1, 0, 0.1784), (1, 0, 0.1705), (1, 0, 0.1084); HateClipSeg (1, 0, 0.1498), (1, 0, 0.2107), (1, 0, 0.1042); DeHate (1, 0, 0.1129), (1, 0, 0.0149), (1, 0, 0.2510)

**E5, K = 0 (calibration columns: diagnostic, not evaluator)**

| corpus | variant | AP | ROC | W-AUC | sec ECE ×100 | sec NLL | sec mean p | sec base rate | video ECE ×100 | video NLL | ΔAP vs HALT (paired) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| HateMM | c = 1 | 63.1 ± 0.2 | 83.4 ± 1.0 | 76.7 ± 1.1 | 12.6 ± 1.7 | 0.633 ± 0.082 | 13.6 ± 2.4 | 24.2 ± 0.0 | 14.3 ± 1.0 | 0.711 ± 0.113 | 1.3 ± 1.7 |
| HateMM | c = c* | 64.4 ± 1.5 | 83.3 ± 0.8 | 76.0 ± 0.4 | 10.7 ± 1.4 | 0.523 ± 0.025 | 13.7 ± 1.7 | 24.2 ± 0.0 | 14.3 ± 1.0 | 0.711 ± 0.113 | 0.0 ± 0.0 |
| HateClipSeg | c = 1 | 64.9 ± 0.6 | 64.4 ± 0.8 | 54.7 ± 0.9 | 28.9 ± 7.1 | 1.152 ± 0.252 | 35.0 ± 12.8 | 52.6 ± 0.0 | 14.2 ± 1.2 | 0.580 ± 0.067 | 0.8 ± 0.6 |
| HateClipSeg | c = c* | 65.7 ± 0.1 | 64.9 ± 0.2 | 59.2 ± 0.6 | 20.2 ± 5.7 | 0.820 ± 0.105 | 34.1 ± 7.1 | 52.6 ± 0.0 | 14.2 ± 1.2 | 0.580 ± 0.067 | 0.0 ± 0.0 |
| DeHate | c = 1 | 19.0 ± 1.6 | 70.2 ± 1.1 | 65.4 ± 1.8 | 10.1 ± 2.6 | 0.392 ± 0.086 | 12.4 ± 3.6 | 7.6 ± 0.0 | 9.9 ± 4.7 | 0.519 ± 0.049 | 3.7 ± 0.9 |
| DeHate | c = c* | 22.7 ± 1.3 | 71.2 ± 0.8 | 65.9 ± 2.5 | 5.1 ± 1.4 | 0.271 ± 0.009 | 10.2 ± 3.3 | 7.6 ± 0.0 | 9.9 ± 4.7 | 0.519 ± 0.049 | 0.0 ± 0.0 |

**E5, K = 8 (calibration columns: diagnostic, not evaluator)**

| corpus | variant | AP | ROC | W-AUC | sec ECE ×100 | sec NLL | sec mean p | sec base rate | video ECE ×100 | video NLL | ΔAP vs HALT (paired) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| HateMM | c = 1 | 68.9 ± 1.9 | 87.4 ± 0.8 | 77.7 ± 1.0 | 12.4 ± 0.6 | 0.640 ± 0.062 | 14.7 ± 2.0 | 24.2 ± 0.0 | 10.8 ± 1.0 | 0.601 ± 0.077 | 3.8 ± 0.9 |
| HateMM | c = c* | 72.7 ± 2.0 | 89.8 ± 0.6 | 79.7 ± 1.4 | 9.7 ± 0.9 | 0.473 ± 0.009 | 14.6 ± 1.0 | 24.2 ± 0.0 | 9.4 ± 1.4 | 0.509 ± 0.006 | 0.0 ± 0.0 |
| HateClipSeg | c = 1 | 67.7 ± 0.6 | 67.0 ± 0.3 | 56.4 ± 0.4 | 28.6 ± 5.4 | 1.149 ± 0.194 | 35.4 ± 11.3 | 52.6 ± 0.0 | 12.0 ± 0.4 | 0.494 ± 0.028 | 3.2 ± 0.1 |
| HateClipSeg | c = c* | 70.9 ± 0.6 | 70.0 ± 0.3 | 60.9 ± 0.5 | 19.7 ± 3.7 | 0.806 ± 0.044 | 34.6 ± 4.4 | 52.6 ± 0.0 | 10.9 ± 0.6 | 0.466 ± 0.016 | 0.0 ± 0.0 |
| DeHate | c = 1 | 25.2 ± 2.6 | 75.1 ± 1.7 | 67.1 ± 2.8 | 14.3 ± 1.8 | 0.603 ± 0.122 | 17.2 ± 3.0 | 7.6 ± 0.0 | 16.3 ± 2.5 | 0.671 ± 0.046 | 5.3 ± 1.9 |
| DeHate | c = c* | 30.5 ± 1.6 | 78.6 ± 0.5 | 69.2 ± 1.5 | 8.4 ± 2.0 | 0.299 ± 0.022 | 13.9 ± 2.6 | 7.6 ± 0.0 | 16.4 ± 2.1 | 0.629 ± 0.018 | 0.0 ± 0.0 |

written: runs/20261212_halt_revision/controls/summary.json, runs/20261212_halt_revision/controls/e5_reliability.json
