# Adaptive querying policy against Uniform and One-shot (2026-12-12)

Goal set by the user: with the same probabilistic tree, backbone and call budget, the adaptive policy should beat
Uniform + Tree and One-shot EIG clearly and consistently on pooled AP, pooled ROC and within-video AUC (W-AUC) on
HateMM, HateClipSeg and DeHate. Target: at K = 8 on every corpus above both baselines on all three metrics by >= 1.0
(3-seed mean, three seeds agreeing or bootstrap interval excluding 0), not below them at K = 4 and 16, and not more
than 0.3 below current HALT at K = 8.

**Result: the target is not met, and the diagnosis says a change of the question policy alone cannot meet it.** No
retraining, no GPU, no VLM call was made; everything is a CPU replay of the revision-7 checkpoints on the cached
answers (`runs/20261110_prior_weight/search_first_level/<corpus>/seed<s>/trial<k>`), test split. Host: uoa-lab1
(`sc474397`), single-thread processes, at most 8 at a time. Mechanism hypothesis: none (measurement and policy replays).
Test labels are used to measure and, in the rows marked "labels", by diagnostic oracles; no candidate policy reads them.

## 1. Files and how to rerun

- `ap_common.py` trial sets (O, V, all 60), score storage; `policies.py` every policy (registry `REG`); `replay.py`
  one (trial, policy) replay; `diagnose.py` Phase 1; `ap_tables.py` screen / final tables and bootstrap;
  `ap_tables_diag.py` diagnosis tables; `launch/run_lab1.sh`; `REVIEW_RULE6.md`.
- Checkpoint loading, `cpolicy.run_batch` batching and the evaluation (`hc.frame_metrics`, scores rounded to 6
  decimals) are imported from `../controls/common.py`; Uniform and One-shot are the controls' definitions
  (`../controls/run_controls.py`). `src/qtl/cpolicy.py` was not changed. The replayed HALT row equals the controls' and
  the paper's numbers (72.7 / 89.8 / 79.7, 70.9 / 70.0 / 60.9, 30.5 / 78.6 / 69.2 on the O trials).
- Rerun on uoa-lab1 from the repository root (`R=runs/20261212_halt_revision/adaptive_policy`,
  `L=experiments/20261212_halt_revision/adaptive_policy/launch/run_lab1.sh`):
  - `TAG=diag JOBS="hatemm:234,2025,3407 hateclipseg:234,2025,3407 dehate:234,2025,3407" setsid nohup bash $L diagnose.py > $R/launch_diag.out 2>&1 &`
  - `TAG=oracle setsid nohup bash $L replay.py --sets O --policies oracle_state oracle_state_wave oracle_state_emp oracle_part halt_probe oracle_ll oracle_auc oracle_ll_wave > $R/launch_oracle.out 2>&1 &`
  - `TAG=screen setsid nohup bash $L replay.py --sets O V --policies <names> > $R/launch_screen.out 2>&1 &`
  - `TAG=all60 setsid nohup bash $L replay.py --sets ALL --policies halt oneshot uniform switch_post2 halt_stop oneshot_stop > $R/launch_all60.out 2>&1 &`
  - tables: `python .../ap_tables_diag.py`, `python .../ap_tables.py screen`, `python .../ap_tables.py final --cand <policy> --boot 1000`.
- Outputs: `runs/20261212_halt_revision/adaptive_policy/<corpus>/seed<s>_trial<k>__<policy>.json` (evaluator metrics at
  K = 4, 8, 16, mean calls), `.npz` (stored scores; on uoa-lab1 only), `diag/<corpus>.json`, `tables_diag.md`,
  `tables_screen.md`, `tables_final_<policy>.md` / `.json`, logs and pid files `log_*.log`, `run_*.pid`, `launch_*.pid`.

## 2. Phase 1: diagnosis (O trials, test, K = 8, 3-seed means; full tables in `tables_diag.md`)

Corpora: HateMM 214 test videos (85 hateful, mean length 137 s, hateful share of a hateful video .61); HateClipSeg 79
(69 hateful, 238 s, .60); DeHate 1151 (234 hateful, 96 s, .40, median .25).

**A. Which nodes are asked.**

| corpus | videos | policy | node length (s) | coverage of the video | asked nodes per covered second | nested share | asks the whole video |
|---|---|---|---|---|---|---|---|
| HateMM | hateful | HALT / One-shot / Uniform | 16.1 / 23.8 / 18.3 | .62 / .64 / 1.00 | 1.45 / 1.68 / 1.00 | .32 / .37 / 0 | .21 / .32 / 0 |
| HateMM | non-hateful | HALT / One-shot / Uniform | 41.2 / 40.1 / 17.3 | .95 / .94 / 1.00 | 2.44 / 2.45 / 1.00 | .85 / .84 / 0 | .64 / .64 / .02 |
| HateClipSeg | hateful | HALT / One-shot / Uniform | 7.7 / 9.1 / 29.9 | .20 / .21 / 1.00 | 1.05 / 1.08 / 1.00 | .04 / .04 / 0 | .02 / .03 / 0 |
| DeHate | hateful | HALT / One-shot / Uniform | 33.9 / 41.4 / 15.0 | .97 / .99 / 1.00 | 2.33 / 2.75 / 1.00 | .88 / .92 / 0 | .58 / .79 / 0 |
| DeHate | non-hateful | HALT / One-shot / Uniform | 33.7 / 34.6 / 12.6 | 1.00 / 1.00 / 1.00 | 2.75 / 2.80 / 1.00 | .96 / .96 / 0 | .86 / .89 / .02 |

HALT and One-shot ask almost the same kind of nodes. In hateful HateMM videos HALT leaves 38% of the seconds without
any answer and spends a third of its calls on nested nodes; in hateful HateClipSeg videos its eight nodes of about 8 s
cover 20% of a 4-minute video; on DeHate it asks the whole video and large nested nodes (88-96% nested). Uniform
covers every second exactly once.

**B. Where Uniform wins W-AUC.** Per-video AUC of hateful videos, HALT - Uniform: HateMM by length tercile
-0.9 / -1.4 / -5.7 (longest videos), by hateful fraction -5.1 (fraction .20) / -0.6 / -2.4; DeHate by length
-1.9 / +0.7 / -2.0, by fraction -1.9 (fraction .07) / +0.1 / -1.4; HateClipSeg by length -5.5 / +2.9 / +4.6. Uniform
is better in 47% / 46% of the hateful HateMM / DeHate videos, HALT in 33% / 34%. The loss is where the video is long
or the hate is a small part of it, i.e. where uncovered or coarsely covered seconds matter.

**C. How often feedback changes the choice.** The share of videos whose question differs from One-shot's grows from
0 at the first call to .85 / .97 / .62 at the eighth (HateMM / HateClipSeg / DeHate); set overlap .73 / .48 / .87. On
the videos with a different set (150 of 214, 77 of 79, 551 of 1151): HALT 74.2 / 89.3 / 78.6 vs One-shot
72.8 / 88.0 / 79.1; 71.1 / 69.4 / 61.0 vs 69.7 / 68.4 / 60.9; 34.7 / 78.6 / 67.7 vs 33.8 / 78.3 / 67.0. Per hateful
video the AUC is better with HALT in 45% / 50% / 45% and with One-shot in 51% / 50% / 38%; P(G = 1) is closer to the
video label with HALT in 50% / 49% / 51% of the differing videos. The different choices are a coin flip per video.

**D. How informative the answers are.**
- Label-based (all cached answers of test videos): the answer level separates nodes with and without hate inside a
  hateful video with AUC .68 / .78 / .77 / .85 for nodes of 4-8 / 8-16 / 16-32 / 32-64 s on HateMM, .62 / .64 / .66 /
  .60 on HateClipSeg, .65 / .64 / .64 / .60 on DeHate. 51-87% (HateMM), 28-78% (HateClipSeg), 37-79% (DeHate) of the
  level variance lies between videos: the answers of one video move together.
- The checkpoints' answer table has two states (a hate-free node of a hateful video answers like a node of a
  non-hateful video). The real answers have three: mean level at 16-32 s for non-hateful video / hateful video
  hate-free node / node with hate = 2.62 / 4.06 / 5.97 (HateMM), 2.81 / 3.76 / 4.92 (HateClipSeg), 3.77 / 4.88 / 5.79
  (DeHate), against the model's 2.66 / 2.66 / 6.16, 2.48 / 2.48 / 5.25, 3.60 / 3.60 / 4.49.
- Model-based: one answer moves logit P(G = 1) by 1.08 falling to 0.40 (HateMM, calls 1 to 8), about 0.46
  (HateClipSeg), 0.43 to 0.23 (DeHate); the within-video posterior inside the asked node by 1.04 / 0.93 / 0.16 logits
  and outside it by 0.26 / 0.10 / 0.04. On DeHate an answer hardly moves the within-video posterior at all.

**E. What the score rewards.** When P(G = 1) < .5, 27-43% of the chosen node's score comes from the seconds outside
the node (the video-state term) and the node is long (.30-.41 of the video); when P(G = 1) > .8 the outside share is
.01 and the node is short (.08 of the video on HateMM, .02 on HateClipSeg). The chain count 1 + (L - 1) r (r = .03-.05)
values a 32 s node only about 1.8 times a 4 s node, so in a video believed hateful the policy asks short nodes and
does not cover the video.

**F. Probe and oracle references (labels).**

Probe on HALT's trajectory: for every candidate at every step the cached answer was added and the change of the label
log-likelihood and of the per-video AUC measured.

| corpus | videos | Spearman(HALT score, realised gain) | AUC change x100: HALT's choice / mean over all candidates / best candidate |
|---|---|---|---|
| HateMM | hateful / non-hateful | .01 / .51 | +0.6 / +0.7 / +11.1 |
| HateClipSeg | hateful / non-hateful | .02 / .21 | +0.2 / +0.3 / +15.7 |
| DeHate | hateful / non-hateful | -.03 / .34 | +0.4 / +0.5 / +9.7 |

In hateful videos the score has no rank relation with what an answer does to the localisation, and HALT's question
improves the per-video AUC as much as the average candidate. The score predicts realised gains only in non-hateful
videos (video state).

Oracle rows, K = 8, AP / ROC / W-AUC (K = 4 and 16 in `tables_diag.md`):

| policy (all read labels) | HateMM | HateClipSeg | DeHate |
|---|---|---|---|
| Uniform (no labels) | 71.7 / 89.6 / 82.4 | 67.3 / 66.1 / 60.2 | 28.3 / 78.4 / 70.3 |
| One-shot (no labels) | 71.4 / 88.6 / 80.1 | 69.4 / 69.0 / 60.7 | 29.7 / 78.5 / 68.7 |
| HALT (no labels) | 72.7 / 89.8 / 79.7 | 70.9 / 70.0 / 60.9 | 30.5 / 78.6 / 69.2 |
| `oracle_state`: knows every node's true state, plans with the checkpoint's answer table (expected label log-likelihood), greedy | 70.9 / 88.6 / 77.4 | 66.2 / 66.4 / 58.0 | 24.3 / 77.8 / 65.8 |
| `oracle_state_wave`: the same with the wave rule | 72.7 / 89.7 / 80.3 | 67.3 / 66.8 / 59.3 | 25.8 / 78.6 / 71.3 |
| `oracle_state_emp`: the same, answers expected from the empirical three-state test distribution | 71.8 / 88.8 / 80.8 | 65.3 / 65.8 / 59.6 | 28.0 / 78.8 / 69.6 |
| `oracle_part`: hateful videos get the K disjoint windows that are most label-pure (borders on the label borders), others HALT | 71.1 / 89.9 / 79.6 | 66.8 / 66.7 / 60.0 | 26.7 / 78.5 / 72.7 |
| `oracle_ll`: greedy on the realised label log-likelihood (reads unasked answers) | 93.1 / 97.3 / 91.9 | 88.9 / 88.9 / 84.6 | 68.8 / 94.0 / 80.3 |
| `oracle_auc`: greedy on the realised per-video AUC | 87.5 / 95.4 / 95.8 | 80.1 / 81.6 / 91.7 | 53.5 / 90.2 / 88.8 |

Reading: (1) an adaptive policy can at best learn the node states from the answers. A designer that already knows
them and plans with the model does not beat HALT on AP or ROC on any corpus and gains W-AUC only on DeHate (+2.1) at
the price of 4.7 AP; with the empirically correct answer distribution it is no better. (2) Knowing where the label
borders are and asking label-pure windows is below Uniform's equal windows on HateMM (W 79.6 vs 82.4) and equal on
HateClipSeg; it gains W-AUC on DeHate (72.7) and loses 3.8 AP there. (3) The only oracles with large gains are the
ones that read the answers before choosing, i.e. that pick the favourable noise. The headroom of adaptivity at K = 8
that does not require foreseeing the answers is about zero for AP / ROC and, for W-AUC, only what covering the video
gives (Uniform). Largest ROC of any answer-blind design at K = 8: HateMM 89.9, DeHate 78.8; the target needs 90.6 and
79.5.

**Why Uniform wins W-AUC and why feedback adds little, in short.** W-AUC is decided by how many seconds of a hateful
video receive an answer of comparable scale: Uniform gives every second one answer from an equal window; HALT, once it
believes the video hateful, asks short nodes that leave 38% (HateMM) of the seconds at the prior, and on DeHate asks
nested large nodes whose answers barely move the within-video posterior. Feedback adds little because the realised
effect of an answer on localisation is unrelated to its expected information (Spearman about 0): the answers carry a
video-wide component (half or more of their variance) and a hate-free-node behaviour that the two-state table does not
describe, so the posterior after a few answers is not a better guide to the next question than the prior was. Feedback
helps where the model is right, the video state: that is the 0.9-1.5 AP over One-shot.

## 3. Phase 2: candidate policies (all replays; tree, backbone, checkpoints, answers, posterior unchanged)

Screen on the O and V trials (6 checkpoints per corpus), K = 4 / 8 / 16; full table with calls and seed signs:
`tables_screen.md`. K = 8, O trials, AP / ROC / W-AUC; mean calls equal HALT's (7.63 / 8.00 / 7.26) unless given;
Uniform 7.14 / 8.00 / 6.56.

| policy (`policies.py` name) | definition | HateMM | HateClipSeg | DeHate |
|---|---|---|---|---|
| Uniform | | 71.7 / 89.6 / 82.4 | 67.3 / 66.1 / 60.2 | 28.3 / 78.4 / 70.3 |
| One-shot | | 71.4 / 88.6 / 80.1 | 69.4 / 69.0 / 60.7 | 29.7 / 78.5 / 68.7 |
| HALT | | 72.7 / 89.8 / 79.7 | 70.9 / 70.0 / 60.9 | 30.5 / 78.6 / 69.2 |
| `u_state` | video-state information I(o; G) only | 70.6 / 89.4 / 81.7 | 67.3 / 66.6 / 59.7 | 29.8 / 78.6 / 68.4 |
| `u_loc_sum` | localisation given G = 1, sum over the node's seconds | 71.0 / 88.5 / 81.9 | 67.9 / 66.5 / 60.1 | 26.1 / 77.6 / 69.7 |
| `u_loc_neff` | the same with the chain count | 67.9 / 85.8 / 76.7 | 69.5 / 68.1 / 60.0 | 25.2 / 75.8 / 69.9 |
| `u_sep_sum` | I(o; G) x T + P(G) x localisation sum | 71.5 / 89.5 / 81.5 | 68.1 / 67.2 / 60.7 | 29.5 / 78.6 / 68.5 |
| `u_sep_neff` | the same with chain counts | 71.6 / 89.6 / 80.0 | 69.6 / 68.0 / 60.7 | 30.2 / 78.7 / 68.6 |
| `u_halt_sum` | HALT's entropies, plain sum (count L) | 71.2 / 89.5 / 82.0 | 68.2 / 67.1 / 60.4 | 29.4 / 78.7 / 69.0 |
| `u_pow50`, `u_pow75` | count L^0.5, L^0.75 | 72.0 / 89.8 / 80.2, 71.5 / 89.6 / 81.0 | 69.5 / 68.1 / 61.0, 68.6 / 67.3 / 61.3 | not run |
| `spread_wave` | expected ranking gain (`order="spread"`) | 71.6 / 89.7 / 81.3 | 68.4 / 67.6 / 61.2 | not run |
| `halt_plan` | non-myopic: remaining calls planned as the best disjoint set (`plan="disjoint"`) | 71.9 / 89.3 / 78.7 | 70.3 / 69.1 / 60.6 | 28.3 / 78.2 / 70.4 |
| `u_*_disjoint` | the sum utilities with the same plan | 71.0-71.4 / 88.7-89.1 / 79.7-81.8 | 67.5-68.3 / 66.4-66.8 / 60.3-61.2 | 25.4-28.4 / 77.2-78.0 / 69.7-70.2 |
| `look2` | two-step lookahead on the 4 best candidates, exact posterior per answer bin (K = 4, 8 only) | 71.1 / 88.5 / 78.9 | 70.3 / 69.1 / 61.0 | not run |
| `cover_halt`, `cover_loc` | K disjoint nodes that cover the video, chosen with feedback | 71.9 / 89.0 / 80.4, 70.3 / 88.7 / 80.6 | 68.0 / 66.7 / 58.2, 67.7 / 66.4 / 60.6 | 27.1 / 77.6 / 69.5, 27.8 / 77.9 / 70.3 |
| `halfcover` | K/2 equal windows, then HALT | 71.2 / 89.7 / 81.3 | 68.7 / 67.6 / 58.9 | 30.1 / 78.6 / 68.8 |
| `switch_prior` | equal windows if prior P(G) >= .5, else HALT | 71.6 / 89.2 / 81.8 | 67.9 / 66.8 / 60.0 | 28.6 / 78.4 / 69.4 |
| `switch_post1/2/3` | HALT for 1 / 2 / 3 calls; then, if P(G given answers) >= .5, the equal windows the remaining calls can cover, else HALT | 72.1 / 89.6 / 80.1, 72.6 / 89.8 / 81.2, 72.2 / 89.7 / 80.4 | 69.4 / 68.2 / 60.2, 69.2 / 68.4 / 59.4, 69.5 / 68.7 / 59.9 | 29.5 / 78.6 / 68.8, 29.8 / 78.6 / 68.4, not run |
| `halt_kish`, `oneshot_kish` | inference side: m1's `kish:0.5` discount | 72.6 / 89.6 / 80.4, 71.3 / 88.5 / 80.6 | 70.7 / 69.7 / 60.8, 69.2 / 68.7 / 60.6 | 28.9 / 77.6 / 68.7, 28.6 / 77.4 / 68.3 |
| `halt_stop` (per-video calls vary) | stop when the asked question's score < tau; tau from validation videos (no labels) so that their mean is K; calls 7.62 / 7.35 / see table | 72.9 / 89.5 / 78.7 | 69.9 / 68.0 / 61.2 | 30.8 / 79.3 / 69.9 |
| `oneshot_stop` (per-video calls vary) | the same rule on One-shot's initial scores; calls 8.53 / 6.82 / see table | 72.2 / 88.2 / 79.9 | 70.1 / 68.1 / 61.6 | 28.8 / 78.7 / 69.4 |

DeHate V-trial rows of round 1 are incomplete (the run was stopped to keep within 8 CPU threads); `u_pow*`,
`spread_wave`, `switch_post3`, `look2` were not run on DeHate after they failed on the other two corpora.

Findings of the screen:
- No candidate is above both baselines on all three metrics on all corpora, on the O or on the V trials. On
  HateClipSeg HALT itself is the best row on AP and ROC and nothing exceeds its W-AUC by more than 0.7.
- The candidates lie on one trade-off: every change that raises W-AUC on HateMM toward Uniform's (sum counts, covers,
  switches: 80.4-82.0) lowers AP / ROC there by 0.1-1.7 and lowers AP / ROC on HateClipSeg by 1.4-3.6, because the
  long windows that cover a HateMM video are uninformative on HateClipSeg (88% of 32-64 s windows of a hateful video
  contain hate). The earlier study on revision 6 (`experiments/20261109_tree_within/README.md`, fifteen policies)
  found the same line.
- Non-myopic selection (`halt_plan`, `look2`) is not better than greedy; consistent with the probe (the expected
  values that planning optimises do not predict realised gains).
- The closest to "not worse than HALT anywhere" on HateMM is `switch_post2` (-0.1 / 0.0 / +1.5 vs HALT on O;
  +0.2 / +0.2 / +1.8 on V) but it is -1.6 / -1.6 / -1.5 on HateClipSeg (O).
- Reallocation (`halt_stop`): DeHate O +0.3 / +0.7 / +0.6 vs HALT, HateMM +0.2 / -0.3 / -1.0, HateClipSeg
  -1.0 / -2.0 / +0.2: not consistent.
- On the validation-selected HateMM trials HALT is below One-shot on AP (64.6 vs 66.2) and ROC (86.3 vs 86.7): the
  lead over One-shot on the O trials is partly the selection of the O trials for HALT.

## 4. Final comparison under the three protocols

See section 5 of this file (tables pasted from `tables_final_*.md`).

FINAL_TABLES_PLACEHOLDER

## 6. Conclusion, what blocks the target, caveats

- Target check and the best policy: see the end of section 5.
- What blocks it (numbers above): (a) in hateful videos HALT's score has rank correlation .01 / .02 / -.03 with the
  realised localisation gain of an answer, and a designer who knows every node's true state and plans with the model
  does not beat HALT (section 2 F); (b) answer-blind designs top out at ROC 89.9 (HateMM) and 78.8 (DeHate) at K = 8,
  below the 90.6 and 79.5 the target needs, and at W-AUC 60.0-61.3 on HateClipSeg against the needed 61.9; (c) the
  window scale that buys W-AUC on HateMM costs AP / ROC on HateClipSeg, and the model's information values do not tell
  the two cases apart.
- What kind of change would be needed (not started): an answer model that describes the real answers - three states
  (hate-free nodes of hateful videos answer between the two current states) and a per-video component shared by a
  video's answers - so that expected gains predict realised ones; training the prior and the answer table with the
  policy in the loop; or questions whose answers carry location (which part of the window) instead of "any hate in
  this window", since with 60% hateful seconds most covering windows contain hate.
- Caveats: all numbers are test numbers on checkpoints from a test-targeted search (developmental evidence). O and V
  trials were selected under HALT. Uniform asks fewer calls on short videos (HateMM 7.14 vs 7.63, DeHate 6.56 vs
  7.26). `halt_stop` / `oneshot_stop` have varying per-video calls and a test mean that is not exactly K. Protocol (i)
  bootstrap intervals are conditional on the selected trials. `look2` uses its lookahead also at the last call of a
  budget. Table E would mis-average if a P(G) bin were empty for a seed (review note 5). During an import check
  `controls/summarize.py` was executed once by mistake on uoa-lab2 and rewrote
  `runs/20261212_halt_revision/controls/summary.json` and `e5_reliability.json`; a `diff` against the uoa-lab3
  originals shows no difference.
