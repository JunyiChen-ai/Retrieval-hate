# Learned value of a query (2026-12-13)

Question (user): instead of valuing a candidate question through the hand-designed probabilistic model (expected
entropy reduction), can a small scorer learn how much a question improves the final localisation, from the VLM answers
already cached for the training videos, without per-second supervision?

## 0. Proposal (written before any run; reviewed under rule 4, `REVIEW_RULE4.md`)

**What stays fixed.** Tree, revision-7 checkpoints (`runs/20261110_prior_weight/search_first_level`), cached
`soft_both` answers, prior network, answer table, exact tree posterior (`ctree.marginals`), fitted prior weights, the
wave plan of `cpolicy.run_batch(plan="wave")`, budget K. No VLM call, no GPU, no retraining of the prior network.
Only the per-candidate score that decides which node is asked next changes (`order=` callable).

**Mechanism hypothesis.** HALT's score is the expected entropy reduction under the answer model. The adaptive-policy
study measured that in hateful videos this expectation has rank correlation about 0 with what the real answer does to
the localisation, because real answers deviate from the model (a clean node of a hateful video answers between the
two modelled states; half of the answer variance is shared by the video). A scorer fitted to what real cached answers
did on training videos can absorb these deviations as far as they are predictable from the state (posterior, node
geometry, answers of asked ancestors / siblings / descendants, the mean level of the video's answers so far). It can
only help if (i) there is a label-free quantity, computable on training videos, whose ranking of candidates agrees with
the realised localisation gain, and (ii) the expectation of that quantity given the state is predictable beyond HALT's
score.

**Source.** Learned acquisition functions / learning-to-search for active learning and active feature acquisition
(regress the realised reduction of a loss after an acquisition on simulated acquisition histories: Konyushkova et al.,
"Learning Active Learning from Data", NeurIPS 2017; non-myopic learned acquisition by imitation of a look-ahead expert
with dataset aggregation, Ross et al. 2011 / Liu et al. 2018 "Learning how to actively learn"). Not from hateful-video
detection or localisation.

**Steps.**
1. Upper bounds on test (diagnostic): greedy with the wave plan on (a) the realised per-second label log-likelihood
   (reads labels and unasked answers), (b) each label-free target below evaluated with the real cached answer (reads
   unasked answers, not labels). K = 4 / 8 / 16 against HALT, Uniform + Tree, One-shot on the same checkpoints. (a)
   bounds any selection rule; (b) bounds a scorer that predicted its target perfectly.
2. Label-free targets for "value of asking node n in state h" (h = answers read so far), all computed with the
   unchanged posterior, p = posterior before, p' = posterior after adding n's cached answer:
   - `ref_kish`: gain in expected log-likelihood of a reference posterior q, sum over seconds of
     q log(p'/p) + (1 - q) log((1 - p')/(1 - p)); q = the posterior from ALL cached answers of the video with the
     dependence discount `kish:0.5` (m1);
   - `ref_fine`: the same with q from the answers of the finest disjoint cover only (deepest tree depth whose nodes
     are all queryable);
   - `ref_rank`: gain in Spearman correlation over the seconds between the posterior and the `ref_kish` reference;
   - `held_all` / `held_fine`: gain in the predictive log-probability of the cached answers of the nodes not yet
     asked (mean over all unasked nodes / sum over unasked nodes of the finest cover);
   - `vid`: gain in the log-likelihood of the video-level label under P(G = 1 | answers); `held_vid` = `held_fine` +
     `vid`.
   Agreement with the realised gain (per-second label log-likelihood gain and within-video AUC gain) is measured on
   validation videos along HALT's and a random trajectory: rank correlation within (video, step) and the realised
   gain of the target's best candidate. A target is kept only if clearly above HALT's score.
3. Scorer: gradient-boosted regression trees (sklearn `HistGradientBoostingRegressor`) and a ridge regression, on
   about 50 state / candidate features, target = kept label-free target (per second, and standardised within the
   candidate set). Training rows: training videos, trajectories of HALT, of a random policy (wave plan) and, in a
   second round, of the scorer itself (dataset aggregation). One scorer per checkpoint, the same recipe, features and
   hyperparameters on every corpus. Video-level labels of training videos enter only through `vid`. Validation
   per-second labels select the variant (target, normalisation, model class, round) by validation metrics at K = 8
   summed over the three corpora; they never enter a fit.
4. Evaluation as in `../adaptive_policy`: O and V trials at K = 4 / 8 / 16 / 32; all 60 trials with the own-selection
   protocol and paired bootstrap only if the screen is promising. Acceptance: at K = 8 on all three corpora at least
   +1.0 over both Uniform + Tree and One-shot on AP, ROC and W-AUC, not below them at K = 4 / 16, not more than 0.3
   below HALT on AP / ROC.

**Known risks, stated before the run.** The prior network was trained on the training videos, so their priors are
sharper than on test (distribution shift of the scorer's inputs). The full-tree posterior is not reliable (W2), which
is why the references use the discount or a disjoint cover; their own test quality bounds what `ref_*` can reach. The
scorer cannot foresee an answer: it can reach the expectation of the target given the state, not the answer-reading
bounds of step 1.

**Cost.** CPU only. One exact inference per candidate per step when rows are generated (about 2-6 minutes per
checkpoint and split for 8 calls on the test split in the earlier probe); nothing at test time besides the scorer's
prediction per candidate.

## 1. Result in short (2026-12-13)

**The acceptance criteria are not met on any corpus, and the learned scorer is not better than HALT.** The
validation-selected scorer (`gb.ref_kish.z.r1`) at K = 8 on the O trials is 72.1 / 90.0 / 81.3 (HateMM), 68.3 / 67.3 /
61.8 (HateClipSeg), 27.6 / 78.5 / 68.8 (DeHate) against HALT 72.7 / 89.8 / 79.7, 70.9 / 70.0 / 60.9, 30.5 / 78.6 / 69.2.
No variant of 14 (seven targets, two model classes, two rounds) is above both Uniform + Tree and One-shot by 1.0 on the
three metrics on any corpus. Why: the label-free targets do agree with the realised localisation gain (section 3) and
greedy selection that reads the cached answer through them would meet the margin on HateMM and HateClipSeg (section
2), but the value of a question is decided by its answer, and the part of it that can be predicted from the state
before asking is small: on unseen videos the scorer's prediction has a within-candidate-set rank correlation of
0.05-0.2 with its own target in hateful videos and about 0 with the realised gain (section 4). This holds when the
scorer is fitted on validation videos as well, so it is not caused by the training / test shift of the prior.

Runs: CPU only, no Slurm, no GPU, no VLM call, no retraining of the prior network. HateMM and HateClipSeg on uoa-lab3
(`sc474398`), DeHate on uoa-lab1 (`sc474397`; uoa-lab3 lacks the DeHate seed-3407 checkpoints), single-thread
processes, at most 11 at a time per machine, 2026-12-13 02:25-06:10 NZDT. Outputs:
`runs/20261212_halt_revision/learned_value/` (`test/`, `val/` per-trial JSON; tables `*.md`; logs; rows, models and
score `.npz` files stay on the run hosts). Tables there carry the host suffix (`_uoa-lab1` = DeHate, `_uoa-lab3` =
HateMM and HateClipSeg). All numbers below are transcriptions of these files; metrics are `hc.frame_metrics` on scores
rounded to 6 decimals (through `controls/common.py`), AP / ROC / W-AUC x100, 3-seed means, test split.
The baselines replayed here equal the adaptive-policy study's (HALT 72.7 / 89.8 / 79.7, 70.9 / 70.0 / 60.9,
30.5 / 78.6 / 69.2 on the O trials).

How to rerun (repository root on the run host; `L=experiments/20261212_halt_revision/learned_value/launch`,
`R=runs/20261212_halt_revision/learned_value`):
- step 1: `TAG=orc setsid nohup bash $L/run_cpu.sh lv_run.py --split test --sets O --policies halt oneshot uniform orc_dll orc_ref_kish orc_ref_fine orc_held_fine orc_held_vid orc_ref_rank orc_held_all orc_vid orc_vid_rank > $R/launch_orc.out 2>&1 &`
- step 2: `TAG=val ... lv_run.py --split val --sets O V --policies halt oneshot uniform rec_halt rec_random`, then `python .../lv_agree.py --split val`
- step 3: `TAG=train ... lv_run.py --split train --sets O V --policies rec_halt rec_random`, then
  `CH=r1 VARIANTS="gb.ref_kish.z.r1 ..." setsid nohup bash $L/chain_lv.sh > $R/chain_r1.out 2>&1 &` (fit, validation
  replay, test replay); round 2: `CH=r2 BASES="gb.held_vid.z gb.ref_kish.z" ... bash $L/chain_r2.sh`
- tables: `lv_tables.py select | screen | accept --cand lv:<variant> | terciles --cand lv:<variant>`;
  `lv_predict_diag.py`. `JOBS="corpus:seeds ..."` and `--corpora` restrict the corpora.
Files: `lv.py` (lookahead, references, targets, features, recording order, scorer), `lv_run.py`, `lv_fit.py`,
`lv_agree.py`, `lv_predict_diag.py`, `lv_tables.py`, `launch/`. Same-experiment imports: `../controls/common.py`,
`../controls/run_controls.py`, `../adaptive_policy/ap_common.py`, `../adaptive_policy/policies.py`;
`src/qtl/cpolicy.py` unchanged. Reviews: `REVIEW_RULE4.md` (GO), `REVIEW_RULE6.md` (PASS with notes).

Scorer settings, fixed before the first fit and identical on every corpus and checkpoint: 55 features (`lv.FEATS`);
`HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=50,
l2_regularization=1.0)` or `StandardScaler + Ridge(alpha=1)`; rows = every candidate of the wave plan at each of the
first 16 calls along HALT's and a random trajectory, training videos (HateMM 743, HateClipSeg 251, DeHate a fixed
random 1000 of 4679); 0.4-1.6 million rows per checkpoint; one scorer per checkpoint (6 per corpus: O and V trials).

## 2. Step 1: upper bounds (test, O trials, diagnostic)

All rows use the wave plan and the unchanged posterior. `orc_dll` reads the per-second labels and the unasked
answers. The other `orc_*` rows read the unasked answers but no per-second label: at each step they ask the node
whose cached answer gives the largest value of the named label-free target (`vid`, `held_vid`, `vid_rank` use the
video-level label of the test video; `vid_rank` = `vid` + `ref_rank`, each standardised within the candidate set,
added after the single targets were seen). They bound a scorer that predicted its target perfectly.

| policy | HateMM K = 4 | K = 8 | K = 16 | HateClipSeg K = 4 | K = 8 | K = 16 | DeHate K = 4 | K = 8 | K = 16 |
|---|---|---|---|---|---|---|---|---|---|
| Uniform + Tree | 70.8 / 89.1 / 81.9 | 71.7 / 89.6 / 82.4 | 71.4 / 89.4 / 80.0 | 67.0 / 66.5 / 58.6 | 67.3 / 66.1 / 60.2 | 69.5 / 67.8 / 63.4 | 28.1 / 77.4 / 68.5 | 28.3 / 78.4 / 70.3 | 28.8 / 78.4 / 71.3 |
| One-shot | 69.9 / 87.7 / 80.0 | 71.4 / 88.6 / 80.1 | 72.6 / 89.1 / 80.4 | 68.3 / 68.4 / 60.6 | 69.4 / 69.0 / 60.7 | 71.4 / 70.1 / 60.9 | 29.6 / 77.1 / 67.4 | 29.7 / 78.5 / 68.7 | 28.9 / 79.4 / 70.8 |
| HALT | 69.8 / 87.8 / 79.7 | 72.7 / 89.8 / 79.7 | 72.8 / 89.7 / 79.2 | 69.0 / 68.6 / 59.9 | 70.9 / 70.0 / 60.9 | 72.0 / 71.7 / 63.6 | 29.7 / 77.1 / 67.3 | 30.5 / 78.6 / 69.2 | 29.2 / 79.5 / 71.1 |
| `orc_dll` (labels + answers) | 90.4 / 96.1 / 90.6 | 91.4 / 96.6 / 89.9 | 89.9 / 96.0 / 88.7 | 84.4 / 84.7 / 79.8 | 88.3 / 88.4 / 84.1 | 90.1 / 89.9 / 86.8 | 57.7 / 90.0 / 76.1 | 57.7 / 91.2 / 77.3 | 47.9 / 90.3 / 77.6 |
| `orc_ref_kish` | 72.0 / 89.6 / 81.5 | 72.0 / 89.7 / 81.3 | 71.9 / 89.7 / 81.1 | 70.7 / 69.9 / 64.5 | 71.9 / 70.4 / 65.5 | 72.8 / 70.6 / 66.4 | 29.6 / 78.2 / 69.1 | 28.9 / 78.8 / 69.7 | 28.4 / 79.1 / 70.5 |
| `orc_ref_fine` | 71.2 / 89.2 / 78.7 | 71.2 / 89.2 / 78.5 | 71.4 / 89.3 / 78.7 | 70.8 / 71.0 / 64.8 | 71.6 / 71.2 / 65.2 | 73.2 / 71.6 / 66.5 | 29.1 / 77.4 / 69.5 | 28.1 / 77.5 / 70.4 | 27.6 / 77.2 / 70.7 |
| `orc_ref_rank` | 67.8 / 87.8 / 85.0 | 70.0 / 88.6 / 84.1 | 69.7 / 88.4 / 82.7 | 69.4 / 68.8 / 65.8 | 69.6 / 68.8 / 65.5 | 69.8 / 69.0 / 65.7 | 23.5 / 73.3 / 70.4 | 23.8 / 74.7 / 70.9 | 24.6 / 76.2 / 71.2 |
| `orc_held_all` | 71.6 / 89.5 / 81.5 | 70.9 / 89.2 / 81.1 | 70.1 / 89.0 / 80.0 | 70.5 / 69.3 / 65.1 | 71.1 / 69.5 / 65.5 | 72.2 / 69.9 / 65.6 | 28.7 / 78.0 / 69.8 | 27.8 / 78.7 / 70.6 | 27.6 / 78.9 / 71.6 |
| `orc_held_fine` | 71.7 / 89.5 / 80.9 | 70.1 / 88.9 / 79.5 | 69.3 / 88.9 / 79.2 | 71.2 / 70.4 / 64.4 | 71.4 / 69.8 / 64.4 | 72.0 / 69.8 / 65.5 | 28.4 / 77.1 / 69.6 | 27.4 / 77.2 / 70.1 | 26.8 / 77.5 / 71.0 |
| `orc_vid` (video label) | 74.9 / 92.2 / 79.1 | 75.2 / 92.4 / 79.9 | 75.5 / 92.3 / 81.0 | 69.3 / 70.6 / 61.7 | 69.5 / 70.5 / 62.0 | 70.5 / 71.5 / 62.1 | 39.2 / 87.1 / 67.9 | 39.1 / 88.0 / 69.3 | 37.3 / 87.7 / 70.4 |
| `orc_held_vid` (video label) | 74.1 / 91.2 / 81.1 | 73.1 / 91.1 / 79.6 | 72.0 / 90.9 / 79.9 | 71.4 / 71.0 / 64.3 | 71.7 / 70.5 / 64.7 | 72.5 / 70.9 / 65.6 | 36.0 / 83.7 / 69.0 | 35.8 / 84.5 / 69.7 | 33.2 / 84.5 / 71.0 |
| `orc_vid_rank` (video label) | 76.7 / 92.4 / 84.7 | 76.4 / 92.6 / 83.7 | 75.2 / 92.1 / 82.6 | 70.7 / 71.7 / 65.2 | 71.0 / 72.0 / 65.8 | 71.8 / 72.5 / 66.9 | 38.8 / 85.9 / 69.7 | 38.2 / 87.0 / 70.4 | 35.5 / 86.8 / 71.1 |

Margin at K = 8 over the better of Uniform and One-shot per metric (AP / ROC / W-AUC):

| policy | HateMM | HateClipSeg | DeHate |
|---|---|---|---|
| HALT | +1.0 / +0.2 / -2.7 | +1.5 / +1.0 / +0.2 | +0.9 / +0.2 / -1.0 |
| `orc_dll` | +19.7 / +7.0 / +7.5 | +18.9 / +19.5 / +23.4 | +28.0 / +12.8 / +7.0 |
| `orc_ref_kish` | +0.3 / +0.1 / -1.1 | +2.5 / +1.4 / +4.7 | -0.8 / +0.3 / -0.6 |
| `orc_ref_fine` | -0.5 / -0.4 / -3.9 | +2.2 / +2.3 / +4.4 | -1.5 / -1.0 / +0.2 |
| `orc_ref_rank` | -1.7 / -1.0 / +1.7 | +0.2 / -0.2 / +4.8 | -5.9 / -3.7 / +0.7 |
| `orc_held_all` | -0.9 / -0.4 / -1.3 | +1.7 / +0.5 / +4.7 | -1.9 / +0.2 / +0.4 |
| `orc_held_fine` | -1.7 / -0.6 / -2.9 | +2.0 / +0.8 / +3.6 | -2.3 / -1.3 / -0.2 |
| `orc_vid` | +3.4 / +2.8 / -2.5 | +0.1 / +1.5 / +1.2 | +9.4 / +9.6 / -1.0 |
| `orc_held_vid` | +1.4 / +1.5 / -2.8 | +2.3 / +1.5 / +3.9 | +6.2 / +6.0 / -0.6 |
| `orc_vid_rank` | +4.6 / +3.0 / +1.2 | +1.7 / +3.1 / +5.0 | +8.5 / +8.5 / +0.2 |

Reading. (1) The label oracle is far above both baselines on every corpus and metric, so the stop condition of step 1
does not apply (this row picks answers by their agreement with the labels; `oracle_ll_wave` of the adaptive-policy
study gave the same K = 4 / 8 numbers). (2) Without per-second labels but with the answer known in advance, no single
target reaches +1.0 on the three metrics on HateMM or DeHate: the reference-posterior and held-out-answer targets end
at the level of the reference (the `kish:0.5` full-tree posterior is 72.3 / 89.9 / 83.9, 73.1 / 71.1 / 66.4,
29.2 / 79.0 / 70.9), which is not above the baselines on HateMM and DeHate; the video-label target raises AP / ROC
(+3 to +9) and not W-AUC; the rank target raises W-AUC and lowers AP / ROC. HateClipSeg is the exception
(`orc_ref_kish` +2.5 / +1.4 / +4.7, `orc_ref_fine`, `orc_held_vid`). (3) The composite `vid_rank` reaches the margin on
HateMM and HateClipSeg and misses it on DeHate W-AUC (+0.2). So even a scorer that foresaw its target exactly would
not meet the criteria on DeHate with these targets.

## 3. Step 2: agreement of the label-free targets with the realised gain (validation, diagnostic)

Validation videos, 6 checkpoints per corpus (O and V), first 8 calls along HALT's trajectory, all candidates of the
wave plan. rho = mean Spearman correlation within a candidate set between the score and the realised gain (dll =
gain of the per-second label log-likelihood, dauc = gain of the within-video AUC); "chosen" = realised gain of the
score's best candidate. Targets are computed with the candidate's cached answer. Random-trajectory rows, non-hateful
"chosen" values and JSON: `agree_val_lab3.md`, `agree_val_lab1.md`.

| score | HateMM hateful: rho dll / rho dauc / chosen dll / chosen dauc x100 | non-hateful rho dll | HateClipSeg hateful | non-hateful | DeHate hateful | non-hateful |
|---|---|---|---|---|---|---|
| HALT's expected information | -.01 / -.02 / +0.97 / -0.0 | +.31 | +.01 / +.04 / -1.22 / +1.1 | +.34 | -.05 / -.00 / +1.16 / +0.3 | +.32 |
| `ref_kish` | +.14 / +.06 / +2.85 / +1.4 | +.38 | +.28 / +.14 / +3.97 / +4.5 | +.87 | +.04 / -.02 / +2.24 / +1.6 | +.09 |
| `ref_fine` | +.12 / +.03 / +2.58 / +1.0 | +.32 | +.31 / +.16 / +5.36 / +4.2 | +.74 | +.06 / +.00 / +2.13 / +1.9 | -.04 |
| `ref_rank` | +.03 / +.16 / -0.62 / +2.6 | +.04 | +.10 / +.25 / -1.40 / +5.9 | +.04 | +.05 / +.08 / +3.44 / +2.5 | -.05 |
| `held_all` | +.21 / +.06 / +6.66 / +1.5 | +.30 | +.27 / +.16 / +3.90 / +5.4 | +.89 | -.01 / -.03 / +2.43 / +1.8 | +.34 |
| `held_fine` | +.16 / -.00 / +5.05 / +1.0 | +.34 | +.30 / +.18 / +4.16 / +6.2 | +.86 | -.02 / +.01 / +2.54 / +1.9 | +.37 |
| `vid` | +.73 / +.15 / +17.89 / +0.8 | +.94 | +.19 / -.00 / +4.40 / +2.7 | +.98 | +.24 / -.06 / +5.37 / +1.6 | +.98 |
| `held_vid` | +.34 / +.02 / +10.58 / +0.6 | +.56 | +.36 / +.17 / +8.13 / +6.3 | +.93 | +.26 / -.04 / +5.43 / +2.1 | +.77 |
| `vid_rank` | +.47 / +.21 / +19.13 / +2.4 | +.55 | +.19 / +.15 / +9.97 / +6.7 | +.63 | +.16 / +.02 / +5.09 / +2.7 | +.53 |
| candidate-set mean / best (dll; dauc x100) | -0.97 / +24.65; +0.2 / +10.9 | | -0.02 / +24.49; +0.9 / +18.1 | | +0.60 / +11.90; +0.5 / +12.1 | |

Reading. HALT's score reproduces the earlier finding (rho about 0 in hateful videos). Every label-free target, when
evaluated with the real answer, is above it on HateMM and HateClipSeg (rho dll .12-.73, chosen dAUC +1 to +7 against
+0 to +1); on DeHate only the targets that contain the video label are clearly above (rho dll .16-.26), the reference
and held-out targets are at .04-.06. `ref_rank` is the only one that follows the AUC gain rather than the
log-likelihood gain. All targets were carried into step 3 (kept by the rule "clearly above HALT's score" on at least
two corpora); none is close to the best candidate of the set (chosen dll 3-19 against 12-25).

## 4. Steps 3-4: the learned scorer

Validation selection (K = 8, mean of (AP + ROC + W-AUC) / 3 over the O and V checkpoints, averaged over the three
corpora; `tables_select_*.md`, `tables_screen_val_*.md`): `gb.ref_kish.z.r1` 67.43 (HateMM 75.7 / 90.2 / 76.5,
HateClipSeg 64.2 / 71.2 / 60.9, DeHate 18.9 / 78.0 / 71.1), `gb.held_vid.z.r1` 67.27, `gb.ref_rank.z.r1` 67.15,
`ridge.held_vid.z.r1` 67.13, the other eight round-1 variants 66.2-67.1; for reference HALT 67.53, Uniform 67.38,
One-shot 66.65. The selected variant is `gb.ref_kish.z.r1`; on validation it is already below HALT.

Test, AP / ROC / W-AUC (all 14 variants, calls, V trials at every K: `tables_screen_test_uoa-lab3.md`,
`tables_screen_test_uoa-lab1.md`). K = 32 of a learned scorer is outside the range of calls it was fitted on (16).

| corpus | trials | policy | K = 4 | K = 8 | K = 16 | K = 32 |
|---|---|---|---|---|---|---|
| HateMM | O | Uniform | 70.8 / 89.1 / 81.9 | 71.7 / 89.6 / 82.4 | 71.4 / 89.4 / 80.0 | 71.9 / 89.0 / 80.5 |
| HateMM | O | One-shot | 69.9 / 87.7 / 80.0 | 71.4 / 88.6 / 80.1 | 72.6 / 89.1 / 80.4 | 71.8 / 88.6 / 79.1 |
| HateMM | O | HALT | 69.8 / 87.8 / 79.7 | 72.7 / 89.8 / 79.7 | 72.8 / 89.7 / 79.2 | 71.7 / 89.2 / 79.0 |
| HateMM | O | `gb.ref_kish.z.r1` (selected) | 71.2 / 89.4 / 81.0 | 72.1 / 90.0 / 81.3 | 71.9 / 89.8 / 80.6 | 71.3 / 89.3 / 80.0 |
| HateMM | O | `gb.held_vid.z.r1` | 72.7 / 89.5 / 80.2 | 73.0 / 90.0 / 81.4 | 71.7 / 89.8 / 80.7 | 71.0 / 89.0 / 79.6 |
| HateMM | O | `gb.vid_rank.raw.r1` | 70.5 / 89.2 / 82.5 | 71.5 / 89.5 / 82.5 | 71.4 / 89.6 / 81.4 | 70.6 / 89.0 / 79.6 |
| HateMM | V | Uniform / One-shot / HALT at K = 8 | | 64.4 / 85.6 / 74.5, 66.2 / 86.7 / 71.6, 64.6 / 86.3 / 70.7 | | |
| HateMM | V | `gb.ref_kish.z.r1` | 63.4 / 84.8 / 72.6 | 64.5 / 85.7 / 73.6 | 65.5 / 86.3 / 74.0 | 68.3 / 87.1 / 73.8 |
| HateClipSeg | O | Uniform | 67.0 / 66.5 / 58.6 | 67.3 / 66.1 / 60.2 | 69.5 / 67.8 / 63.4 | 72.6 / 70.6 / 66.2 |
| HateClipSeg | O | One-shot | 68.3 / 68.4 / 60.6 | 69.4 / 69.0 / 60.7 | 71.4 / 70.1 / 60.9 | 71.7 / 70.7 / 64.0 |
| HateClipSeg | O | HALT | 69.0 / 68.6 / 59.9 | 70.9 / 70.0 / 60.9 | 72.0 / 71.7 / 63.6 | 72.8 / 72.1 / 65.7 |
| HateClipSeg | O | `gb.ref_kish.z.r1` (selected) | 67.8 / 66.5 / 60.8 | 68.3 / 67.3 / 61.8 | 69.3 / 67.6 / 62.3 | 70.8 / 68.4 / 64.1 |
| HateClipSeg | O | `gb.ref_kish.z.r2` (round 2) | 67.4 / 66.4 / 60.6 | 68.7 / 67.7 / 62.3 | 69.5 / 68.1 / 62.5 | 71.0 / 68.9 / 65.4 |
| HateClipSeg | O | `gb.held_vid.z.r1` | 67.5 / 66.4 / 59.8 | 68.5 / 67.4 / 60.7 | 69.5 / 68.0 / 63.4 | 70.4 / 68.3 / 64.9 |
| HateClipSeg | V | Uniform / One-shot / HALT at K = 8 | | 67.4 / 65.4 / 61.7, 68.7 / 66.9 / 60.9, 70.1 / 67.8 / 62.1 | | |
| HateClipSeg | V | `gb.ref_kish.z.r1` | 66.9 / 65.9 / 62.4 | 67.7 / 66.2 / 62.0 | 69.6 / 67.3 / 62.9 | 71.7 / 68.7 / 65.2 |
| DeHate | O | Uniform | 28.1 / 77.4 / 68.5 | 28.3 / 78.4 / 70.3 | 28.8 / 78.4 / 71.3 | 28.3 / 78.1 / 71.6 |
| DeHate | O | One-shot | 29.6 / 77.1 / 67.4 | 29.7 / 78.5 / 68.7 | 28.9 / 79.4 / 70.8 | 28.2 / 79.7 / 72.5 |
| DeHate | O | HALT | 29.7 / 77.1 / 67.3 | 30.5 / 78.6 / 69.2 | 29.2 / 79.5 / 71.1 | 27.8 / 79.5 / 72.2 |
| DeHate | O | `gb.ref_kish.z.r1` (selected) | 27.4 / 77.7 / 67.8 | 27.6 / 78.5 / 68.8 | 27.4 / 78.8 / 70.5 | 27.3 / 79.1 / 72.1 |
| DeHate | O | `gb.ref_kish.z.r2` (round 2) | 27.7 / 77.3 / 67.3 | 27.6 / 78.2 / 68.6 | 27.5 / 78.7 / 70.4 | 27.5 / 78.8 / 72.0 |
| DeHate | O | `ridge.held_vid.z.r1` (best DeHate row) | 29.6 / 77.5 / 67.5 | 29.4 / 78.8 / 69.1 | 28.7 / 79.4 / 71.1 | 28.0 / 79.6 / 72.5 |
| DeHate | V | Uniform / One-shot / HALT at K = 8 | | 26.3 / 79.0 / 70.0, 25.5 / 78.9 / 68.8, 26.5 / 79.0 / 68.9 | | |
| DeHate | V | `gb.ref_kish.z.r1` | 25.4 / 77.8 / 67.3 | 25.1 / 78.8 / 68.8 | 25.6 / 79.4 / 70.5 | 25.2 / 79.2 / 71.6 |

Acceptance check of the selected variant (`tables_accept_lv-gb.ref_kish.z.r1_*.md`), K = 8, candidate minus baseline,
AP / ROC / W-AUC (seeds with a positive difference in brackets in the files):

| corpus | trials | vs Uniform | vs One-shot | vs HALT | K = 8 criterion | K = 4 / 16 not below baselines |
|---|---|---|---|---|---|---|
| HateMM | O | +0.3 / +0.4 / -1.1 | +0.6 / +1.3 / +1.2 | -0.6 / +0.2 / +1.5 | not met | not met (W-AUC -0.8 vs Uniform at K = 4; AP -0.7 vs One-shot at K = 16) |
| HateMM | V | +0.1 / +0.1 / -0.9 | -1.7 / -1.1 / +2.1 | -0.0 / -0.6 / +3.0 | not met | not met |
| HateClipSeg | O | +1.0 / +1.2 / +1.7 | -1.0 / -1.6 / +1.1 | -2.5 / -2.7 / +0.9 | not met | not met |
| HateClipSeg | V | +0.3 / +0.8 / +0.3 | -1.0 / -0.7 / +1.1 | -2.4 / -1.6 / -0.1 | not met | not met |
| DeHate | O | -0.6 / +0.2 / -1.5 | -2.0 / +0.1 / +0.1 | -2.9 / -0.1 / -0.4 | not met | not met |
| DeHate | V | -1.2 / -0.2 / -1.2 | -0.4 / -0.1 / +0.0 | -1.4 / -0.2 / -0.1 | not met | not met |

No other variant passes either: the largest minimum margin over the two baselines at K = 8 on the O trials is
+1.2 / +0.5 / -1.0 (HateMM, `gb.held_vid.z.r1`), -0.5 / -1.5 / +1.4 (HateClipSeg, `gb.held_all.z.r1`),
-0.2 / +0.3 / -1.1 (DeHate, `ridge.held_vid.z.r1`). Round 2 (rows along the scorer's own trajectory added; run on
HateClipSeg and DeHate for `gb.ref_kish.z` and `gb.held_vid.z`) changes K = 8 by -1.2 to +1.1 on single metrics, with no consistent sign. Because the screen
failed on every corpus, the all-60-trial replay with own-trial selection and the paired bootstrap were not run, and
round 2 was not run on HateMM.

**Why the scorer does not reach its targets' upper bounds.** Within-candidate-set Spearman correlation between the
scorer's prediction and its own target (target computed with the cached answer), first 8 calls, hateful /
non-hateful videos (`predict_diag_*.md`):

| corpus | target | training rows, in-sample (all videos) | fitted on training rows, on validation rows | fitted on half of the validation videos, on the other half (diagnosis) |
|---|---|---|---|---|
| HateMM | `ref_kish` / `held_vid` / `vid` / `ref_rank` / `vid_rank` | .43 / .42 / .48 / .36 / .36 | .20 / .38, .21 / .43, .09 / .27, .12 / .15, .10 / .22 | .10 / .29, .10 / .16, -.02 / .24, .02 / .01, .01 / .09 |
| HateClipSeg | the same | .49 / .49 / .49 / .49 / .48 | .15 / .21, .15 / .24, .10 / -.06, .08 / .04, .11 / .08 | .08 / .11, .08 / .04, .05 / -.08, .05 / .04, .06 / .02 |
| DeHate | the same | .38 / .40 / .42 / .32 / .34 | .15 / .29, .05 / .31, -.02 / .24, .07 / .11, .05 / .15 | .13 / .25, .00 / .31, -.06 / .26, .05 / .06, .01 / .14 |

The scorer's prediction against the realised gain on validation (hateful videos, rho dll / rho dauc, HALT's
trajectory; `agree_val_lv_*.md`): `gb.ref_kish.z.r1` +.03 / -.01 (HateMM), -.01 / +.00 (HateClipSeg), -.06 / -.00
(DeHate); the other variants between -.09 and +.06. HALT's score: -.01 / -.02, +.01 / +.04, -.05 / -.00.

Reading. In hateful videos the state before the question predicts 0.05-0.2 of the ranking of the targets, with
training rows or with validation rows of other videos alike, so the low value is not a consequence of the prior
network having seen the training videos; the in-sample .4-.5 is fitting. What remains predictable is mostly the
video-state part (non-hateful videos .2-.4), which HALT's score already captures (.31-.34 there). The realised
effect of an answer on the within-video posterior is dominated by which answer the VLM returns, and the state
(posterior, geometry, the answers of asked ancestors / siblings / descendants, the video's mean answer level) carries
almost no information about that beyond the model's own predictive distribution.

## 5. Where the selected scorer differs from the baselines (test, O trials, K = 8)

Terciles (`tables_terciles_lv-gb.ref_kish.z.r1_*.md`; metrics of `hc.frame_metrics` on the tercile's videos;
hateful-fraction terciles over hateful videos only, AP / ROC there are pooled over those videos' seconds).
HALT / Uniform / One-shot / scorer:

| corpus | tercile | HALT | Uniform | One-shot | `gb.ref_kish.z.r1` |
|---|---|---|---|---|---|
| HateMM | length 4-64 s (71 videos) | 79.3 / 92.7 / 80.8 | 80.5 / 93.6 / 81.5 | 80.0 / 93.0 / 81.8 | 82.8 / 93.8 / 84.0 |
| HateMM | length 65-157 s (71) | 73.6 / 90.4 / 77.6 | 76.0 / 91.2 / 79.4 | 72.3 / 89.9 / 75.2 | 74.2 / 91.2 / 78.7 |
| HateMM | length 161-1000 s (72) | 72.2 / 89.3 / 80.7 | 69.3 / 88.4 / 85.3 | 70.7 / 87.7 / 82.8 | 69.7 / 88.9 / 81.5 |
| HateMM | hateful fraction .06-.42 (28) | 33.7 / 64.3 / 70.6 | 32.8 / 67.9 / 75.7 | 34.7 / 67.7 / 72.7 | 32.2 / 65.7 / 73.7 |
| HateMM | hateful fraction .43-.88 (28) | 82.6 / 67.2 / 79.4 | 82.2 / 66.6 / 80.0 | 83.0 / 66.9 / 77.4 | 82.4 / 66.9 / 78.2 |
| HateMM | hateful fraction .88-.99 (29) | 98.0 / 77.0 / 88.9 | 97.8 / 71.5 / 91.3 | 98.3 / 78.4 / 89.9 | 98.1 / 76.8 / 91.5 |
| HateClipSeg | length 181-213 s (26) | 67.2 / 66.4 / 59.0 | 66.5 / 67.3 / 61.5 | 66.0 / 66.5 / 59.8 | 67.6 / 67.4 / 61.1 |
| HateClipSeg | length 217-259 s (26) | 68.9 / 68.7 / 56.8 | 65.9 / 65.8 / 57.5 | 67.3 / 67.1 / 57.1 | 67.1 / 67.1 / 59.4 |
| HateClipSeg | length 260-322 s (27) | 77.3 / 73.5 / 66.5 | 72.0 / 65.0 / 61.6 | 75.6 / 72.1 / 65.1 | 72.6 / 67.6 / 64.7 |
| HateClipSeg | hateful fraction .05-.44 (23) | 41.8 / 62.0 / 60.4 | 40.3 / 61.5 / 60.7 | 40.0 / 61.6 / 58.5 | 40.0 / 62.1 / 59.0 |
| HateClipSeg | hateful fraction .44-.74 (23) | 67.5 / 55.4 / 57.1 | 65.1 / 52.7 / 59.1 | 66.3 / 54.6 / 58.2 | 66.8 / 56.2 / 61.1 |
| HateClipSeg | hateful fraction .75-1.00 (23) | 91.6 / 60.6 / 65.6 | 90.5 / 57.3 / 60.8 | 92.4 / 63.9 / 66.0 | 91.2 / 60.5 / 65.7 |
| DeHate | length 4-40 s (384) | 26.1 / 78.5 / 82.1 | 26.1 / 77.6 / 83.0 | 26.1 / 78.4 / 82.4 | 27.1 / 78.8 / 82.5 |
| DeHate | length 41-120 s (381) | 20.7 / 73.8 / 68.3 | 20.3 / 73.7 / 68.4 | 20.4 / 73.6 / 68.2 | 20.1 / 73.8 / 67.5 |
| DeHate | length 121-300 s (386) | 39.6 / 80.3 / 63.3 | 37.8 / 80.2 / 65.2 | 38.8 / 80.1 / 62.0 | 35.8 / 80.1 / 62.8 |
| DeHate | hateful fraction .01-.14 (78) | 7.3 / 51.7 / 53.2 | 7.1 / 52.2 / 55.1 | 6.9 / 51.0 / 51.2 | 7.1 / 51.6 / 52.1 |
| DeHate | hateful fraction .14-.54 (78) | 31.1 / 53.9 / 62.5 | 32.3 / 54.7 / 62.4 | 31.6 / 53.9 / 62.9 | 31.3 / 54.0 / 62.0 |
| DeHate | hateful fraction .56-1.00 (78) | 90.5 / 64.8 / 92.5 | 90.5 / 65.2 / 93.8 | 90.6 / 64.8 / 92.5 | 90.4 / 64.9 / 93.0 |

Bad cases of the scorer: the long videos of every corpus (HateClipSeg 260-322 s: -4.7 AP, -5.9 ROC against HALT;
DeHate 121-300 s: -3.8 AP; HateMM 161-1000 s: -2.5 AP against HALT and -3.8 W-AUC against Uniform) and the
low-hateful-fraction hateful videos (W-AUC below Uniform by 2.0 on HateMM, 1.7 on HateClipSeg, 3.0 on DeHate). Its
gains are on short videos (HateMM up to 64 s: +3.5 AP, +3.2 W-AUC over HALT) and the middle hateful-fraction tercile
of HateClipSeg. The scorer moves towards a covering behaviour: on HateClipSeg it lands between Uniform and HALT on AP /
ROC, on the trade-off line the adaptive-policy study described.

## 6. Conclusion, not done, caveats

- A query's value learned from cached training answers with label-free targets does not give a selection rule that
  beats Uniform + Tree and One-shot by the required margin; it does not beat HALT either (K = 8, O trials:
  -0.6 / +0.2 / +1.5, -2.5 / -2.7 / +0.9, -2.9 / -0.1 / -0.4). Acceptance criteria: not met on any corpus, trial set or
  variant.
- The limiting factor is measured, not assumed: usable label-free targets exist (section 3) and an answer-reading
  selection on the composite target would pass on two corpora (section 2), but what a question will do is not
  predictable from the state before asking (section 4). With the present question type ("is there any hate in this
  window") and answer behaviour, a better selection score, hand-designed or learned, has little to work with; the
  same conclusion as the adaptive-policy study, now with a learned score.
- Not done: all-60-trial replay, own-trial-selection protocol and paired bootstrap (the screen failed); round 2 on
  HateMM; other model classes (a small MLP), per-candidate-set ranking losses, features from the raw video or the
  backbone embeddings (the scorer sees only the posterior, the tree geometry and the answers read so far; content
  features of the candidate window could predict its answer better, and would be a different, larger study: this is
  the one untested route by which the conclusion could change); K = 16 / 32 rows of the label oracle beyond 16 calls.
- Not verified: the rule-4 reviewer did not read the full text of TANDEM (reinforcement learning in a hateful-video
  grounding paper; from the abstract not a query-selection rule). Rule-6 notes N1 (K = 32 of a learned scorer is
  extrapolation), N3 (answers that are None would be mishandled; there are none in the caches), N5 (criteria tested on
  unrounded differences) stand; N2 and N4 were fixed.
- Caveats: all numbers are test numbers on checkpoints from a test-targeted search (developmental evidence); O and V
  trials were selected under HALT; Uniform asks fewer calls on short videos (HateMM 7.14 vs 7.63, DeHate 6.56 vs 7.26
  at K = 8); DeHate scorers use 1000 of 4679 training videos; the validation-half diagnosis fits on validation answers
  (label-free, diagnosis only, not a method variant); `vid_rank` was added after the single-target oracles had been
  seen on test; the `ref_*` and `held_*` targets read all cached answers of a training video, which a deployment on
  new training data would have to pay for in VLM calls (here they were already cached).
