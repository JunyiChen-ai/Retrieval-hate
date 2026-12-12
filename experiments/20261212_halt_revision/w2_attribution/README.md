# W2 attribution: why accuracy falls at high query budgets (2026-12-12)

Question: HALT's pooled AP falls from K = 8 to the full tree on HateMM and DeHate (m1). Four readings were to be
separated: (1) dependence between answers, (2) posterior over-confidence, (3) clean segments of hateful videos
answering differently from normal videos, (4) the wave plan already covering the practical budget range.
Mechanism hypothesis: none fixed in advance (measurement); no method change is made here.

## What was run

CPU replays on uoa-lab3 (`sc474398`), 2026-12-12 21:25–23:00 NZDT, 21 single-thread processes, no Slurm, no GPU, no
VLM call, no retraining. Results copied to uoa-lab2 with `rsync -a`.

- Checkpoints: revision-7 trials `runs/20261110_prior_weight/search_first_level/<corpus>/seed<s>/trial<k>`; O = per
  seed the trial with the largest test (AP + ROC) at K = 8, V = the same on validation (`common.select_trials`, copy of
  `m1/stage_a.py`). All have a two-state answer table (`n_state = 2`: a clean node of a hateful video uses the
  "no hate" row), `soft_both` answers in 8 levels.
- Policy and posterior: `cpolicy.run_batch(order="frame_eig_chain", plan="wave", prior_weight=(a, b, c))`, one
  trajectory to the full tree, budgets K = 1 … 64, full, as `m1/stage_a.py`. Metrics: `hc.frame_metrics`, scores
  rounded to 6 decimals. Everything else (calibration, correlations, coverage, node-separation AUCs) is a numpy /
  sklearn diagnostic, not evaluator output.
- Per-second labels are used only to build the resampled answer sets of experiment A and for the diagnostic
  statistics. Node state: 0 = node of a non-hateful video, 1 = node of a hateful video with no hateful second,
  2 = node with at least one hateful second. Every hateful validation / test video has at least one hateful second.
- Code: `common.py`, `run_replay.py` (A, B, D), `answer_dists.py` (C), `summarize.py`, `launch/run_w2_lab3.sh`;
  review before the run: `REVIEW_RULE6.md`.
- Output: `runs/20261212_halt_revision/w2_attribution/replay/<corpus>/seed<s>_trial<k>__<variant>.json` (168 files
  per corpus), `answer_dists/<corpus>.json`, all tables `tables.md` (output of `summarize.py`; the tables below are
  transcriptions of it), logs `log_*.log`.
- Rerun: on uoa-lab3 `cd ~/Retrieval-hate && setsid nohup bash experiments/20261212_halt_revision/w2_attribution/launch/run_w2_lab3.sh > runs/20261212_halt_revision/w2_attribution/launch.out 2>&1 &`,
  rsync back, then `python experiments/20261212_halt_revision/w2_attribution/summarize.py`.

Variants (`run_replay.py`):

| name | answers the policy reads | keeps | removes |
|---|---|---|---|
| `real` | cached answers, base inference | everything | – |
| `kish` | cached answers, m1 weight rule `kish:0.5` | – | – |
| `nowave` | cached answers, `plan=None` | – | – |
| A1 | real answers permuted across videos within test × state × length bin (× hateful-fraction bin for state 2) | the empirical answer distribution of every state / length stratum exactly, including its mismatch with the table | all dependence between answers of one video beyond the stratum: nested-node dependence, per-video effects, and the dependence between a video's answers and its own prior |
| A5 | A1 with strata also split by the tercile of the video's prior P(G) within its label class | as A1, plus the coarse answer–prior dependence | as A1 otherwise |
| A4 | A1, but state-1 nodes draw from the state-0 answers of the same length bin (states 0 and 2 get the same permutation as A1) | as A1 for states 0 and 2 | as A1, plus the difference between state-1 and state-0 answers |
| A2 | answers sampled independently from the checkpoint's own table given true state and length | nothing of the real answers | all dependence and all mismatch with the table |
| A3 (partial) | real answers permuted inside each video among nodes of the same state, length bin and fraction bin | per-video effects, per-video answer multisets, answer–prior dependence | which node of the group got which answer: the dependence of an answer on its own parent / children beyond the video effect (also position information inside the group) |

Each arm has 5 resamples; tables give the mean over resamples of the 3-trial mean, ± sd over resamples. 81–87% of
the answers change in A1 / A2 / A4, 63–68% in A3 (95% of nodes are in groups of two or more).

Reproduction of m1: `real` / `kish` against m1 `base` / `kish:0.5` over all trials, budgets, splits and the three
metrics: largest absolute difference 2.5e-5 / 9.7e-4 (HateMM), 1.5e-6 / 5.2e-5 (HateClipSeg), 4.5e-4 / 4.5e-4
(DeHate). **Not bit-exact**: m1 ran on GPU, this run on CPU (float32 prior network; single question choices flip).
All 3-trial means at one decimal equal the m1 base curves (HateMM 72.7 / 72.8 / 71.7 / 68.3, HateClipSeg 70.9 / 72.0 /
72.8 / 72.8, DeHate 30.5 / 29.2 / 27.8 / 27.0 at K = 8 / 16 / 32 / full). `kish` on DeHate K = 8 is 28.9 here; the 28.4
of the m1 README is the round-5 number on trials selected under the rule itself.

## A. Correlation removal

Test, pooled AP / ROC / W-AUC (%), O trials (V trials and all budgets: `tables.md`).

| corpus | answers | K=4 | K=8 | K=16 | K=32 | K=full | ΔAP 8→full | ΔW-AUC 8→full |
|---|---|---|---|---|---|---|---|---|
| HateMM | real | 69.8 / 87.8 / 79.7 | 72.7 / 89.8 / 79.7 | 72.8 / 89.7 / 79.2 | 71.7 / 89.2 / 79.0 | 68.3 / 87.5 / 78.2 | −4.4 | −1.6 |
| | `kish:0.5` | 70.0 / 87.8 / 80.0 | 72.6 / 89.6 / 80.4 | 73.4 / 89.9 / 80.9 | 72.5 / 89.7 / 81.4 | 72.3 / 89.9 / 83.9 | −0.3 | +3.5 |
| | A3 inside video | 69.4 / 87.8 / 77.8 | 71.6 / 89.3 / 79.5 | 72.2 / 89.8 / 80.2 | 72.7 / 89.7 / 80.7 | 72.1 / 89.5 / 82.3 | +0.5 ± 0.6 | +2.8 ± 0.7 |
| | A1 across videos | 74.5 / 91.0 / 75.6 | 77.7 / 92.7 / 76.3 | 80.6 / 93.9 / 77.2 | 83.6 / 95.0 / 79.4 | 87.9 / 96.8 / 83.5 | +10.2 ± 0.5 | +7.2 ± 1.0 |
| | A5 (A1 in prior tercile) | 72.5 / 89.5 / 76.1 | 76.0 / 91.5 / 77.1 | 79.0 / 92.9 / 78.3 | 81.9 / 94.1 / 79.3 | 86.1 / 95.8 / 82.6 | +10.1 ± 0.8 | +5.5 ± 0.8 |
| | A4 (state 1 as state 0) | 76.7 / 91.6 / 79.0 | 81.9 / 93.8 / 82.1 | 86.2 / 95.5 / 83.7 | 90.6 / 97.1 / 86.8 | 93.8 / 98.4 / 89.9 | +11.9 ± 0.7 | +7.8 ± 0.6 |
| | A2 from the table | 81.7 / 93.4 / 83.6 | 88.5 / 96.2 / 88.0 | 93.0 / 97.9 / 92.0 | 95.9 / 98.9 / 94.6 | 97.0 / 99.3 / 95.9 | +8.5 ± 0.4 | +7.9 ± 0.4 |
| HateClipSeg | real | 69.0 / 68.6 / 59.9 | 70.9 / 70.0 / 60.9 | 72.0 / 71.7 / 63.6 | 72.8 / 72.1 / 65.7 | 72.8 / 69.7 / 65.3 | +1.9 | +4.4 |
| | `kish:0.5` | 69.0 / 68.4 / 59.9 | 70.7 / 69.7 / 60.8 | 71.9 / 71.3 / 63.6 | 72.6 / 71.8 / 65.5 | 73.1 / 71.1 / 66.4 | +2.4 | +5.6 |
| | A3 inside video | 69.3 / 69.2 / 59.1 | 70.2 / 70.0 / 59.5 | 70.9 / 71.3 / 62.4 | 72.8 / 72.4 / 65.3 | 74.5 / 72.0 / 68.0 | +4.3 ± 0.5 | +8.5 ± 1.0 |
| | A1 across videos | 69.3 / 68.9 / 61.5 | 71.6 / 71.6 / 63.1 | 74.6 / 74.7 / 65.6 | 78.6 / 79.0 / 69.8 | 83.6 / 84.6 / 76.0 | +12.0 ± 0.8 | +12.9 ± 1.4 |
| | A4 (state 1 as state 0) | 70.8 / 70.0 / 62.2 | 73.8 / 73.4 / 65.1 | 78.4 / 77.7 / 69.3 | 83.4 / 83.0 / 75.0 | 89.1 / 90.0 / 83.3 | +15.3 ± 0.5 | +18.2 ± 1.7 |
| | A2 from the table | 73.3 / 73.2 / 64.5 | 77.2 / 77.4 / 68.7 | 82.5 / 83.4 / 74.2 | 88.8 / 89.7 / 82.3 | 93.8 / 94.7 / 90.3 | +16.6 ± 0.9 | +21.6 ± 0.8 |
| DeHate | real | 29.7 / 77.1 / 67.3 | 30.5 / 78.6 / 69.2 | 29.2 / 79.5 / 71.1 | 27.8 / 79.5 / 72.2 | 27.0 / 79.4 / 73.2 | −3.5 | +4.0 |
| | `kish:0.5` | 29.2 / 76.4 / 67.2 | 28.9 / 77.6 / 68.7 | 28.2 / 78.4 / 69.5 | 28.1 / 78.7 / 70.4 | 29.2 / 79.0 / 70.9 | +0.3 | +2.1 |
| | A3 inside video | 29.3 / 77.5 / 67.6 | 28.9 / 78.8 / 69.4 | 28.5 / 79.6 / 71.3 | 28.6 / 80.1 / 72.9 | 28.9 / 80.1 / 74.5 | −0.1 ± 0.6 | +5.0 ± 0.3 |
| | A1 across videos | 34.2 / 82.0 / 67.0 | 39.3 / 86.1 / 68.9 | 44.7 / 89.2 / 71.1 | 50.1 / 91.5 / 73.0 | 53.4 / 92.9 / 74.7 | +14.0 ± 1.2 | +5.8 ± 0.9 |
| | A5 (A1 in prior tercile) | 33.0 / 79.5 / 67.3 | 37.0 / 83.4 / 69.2 | 41.7 / 86.3 / 71.2 | 45.6 / 88.7 / 73.7 | 48.9 / 90.5 / 75.9 | +11.9 ± 1.0 | +6.7 ± 0.7 |
| | A4 (state 1 as state 0) | 35.5 / 81.9 / 68.8 | 41.4 / 86.1 / 72.1 | 49.8 / 89.8 / 75.8 | 59.0 / 92.5 / 79.4 | 68.3 / 94.6 / 82.5 | +26.9 ± 2.1 | +10.4 ± 0.7 |
| | A2 from the table | 30.2 / 77.7 / 67.1 | 34.0 / 80.8 / 69.1 | 41.1 / 84.7 / 72.0 | 49.2 / 88.1 / 75.4 | 57.6 / 90.8 / 78.4 | +23.6 ± 0.5 | +9.2 ± 1.2 |

V trials, ΔAP 8→full (test): HateMM real +1.7, A3 +3.0 ± 0.2, A1 +9.2 ± 1.4; HateClipSeg real +3.3, A3 +6.1 ± 0.9,
A1 +13.1 ± 1.0; DeHate real −1.7, `kish:0.5` +0.9, A3 +1.1 ± 0.4, A1 +15.8 ± 1.6. On the validation-selected HateMM
trials the base curve does not fall on test (64.6 / 65.9 / 67.3 / 66.3); the HateMM fall is a property of the
test-selected trials (and of validation: m1).

Residual correlation of the answers the policy read (full tree, O trials, residual = level − stratum mean;
nested / parent–child / disjoint pairs of one video): real .53 / .75 / .32 (HateMM), .43 / .70 / .21 (HateClipSeg),
.55 / .76 / .28 (DeHate); A3 .39 / .42 / .33, .29 / .34 / .23, .39 / .42 / .30; A1, A2, A4 .00; A5 .03.

**Answer.**
- With independent answers the fall disappears on every corpus and trial set, for every arm (A1, A5, A4, A2): AP and
  W-AUC rise monotonically to the full tree (best AP at K = full in all of them). A1 keeps the real, misspecified
  marginals, so the mismatch between the answer table and the real marginals alone does not produce a fall.
- A3 keeps the per-video effects (disjoint-pair correlation unchanged, .32 → .33) and only lowers the extra
  correlation of nested nodes to that level (parent–child .75 → .42). This is enough to remove the fall: full-tree AP
  against real answers +3.8 ± 0.2 (HateMM O), +1.4 ± 0.4 (HateMM V), +1.8 / +1.7 (HateClipSeg), +1.9 ± 0.1 / +2.4 ± 0.1
  (DeHate O / V); ΔAP 8→full becomes +0.5 (HateMM O) and −0.1 / +1.1 (DeHate O / V). The A3 curve is close to the
  `kish:0.5` curve at every budget (HateMM full 72.1 vs 72.3, DeHate full 28.9 vs 29.2, DeHate K = 8 28.9 vs 28.9).
  The fall is therefore caused by the node-specific dependence between nested (overlapping) questions, not by the
  video-level shared component and not by the marginals.
- The video-level shared component is what keeps accuracy from growing with K: A3 (kept) ends at 72.1 / 74.5 / 28.9,
  A1 (removed) at 87.9 / 83.6 / 53.4. That part is not recoverable by re-weighting the likelihood: with real answers
  the extra questions carry little new information about the video.
- DeHate K = 8 on the O trials: A3 and `kish:0.5` are both 1.6 AP below the real answers (28.9 vs 30.5); on V trials
  0.4 (26.1 vs 26.5). The O trials were selected on test at K = 8 with the real answers, so part of the 1.6 is
  selection.
- A1 / A2 / A4 / A5 are upper references, not reachable targets: they give the policy conditionally independent
  answers, which real nested questions about one video are not.

## B. Posterior calibration by budget

Test, O trials, base inference → `kish:0.5` (per-second posterior; NLL; ECE ×100; slope of the logistic
recalibration, 1 = calibrated, below 1 = too extreme). All budgets, V trials, validation, Brier, video-level numbers
and mean posteriors: `tables.md`.

| corpus | | K=1 | K=4 | K=8 | K=16 | K=32 | K=full |
|---|---|---|---|---|---|---|---|
| HateMM | sec NLL | .493 → .493 | .467 → .464 | .473 → .463 | .536 → .496 | .609 → .547 | .814 → .569 |
| | sec slope | .57 → .57 | .50 → .54 | .44 → .51 | .36 → .43 | .31 → .37 | .25 → .33 |
| | sec ECE | 10.3 → 10.3 | 9.7 → 9.9 | 9.7 → 10.1 | 9.7 → 9.9 | 10.1 → 10.1 | 11.5 → 9.9 |
| | video NLL of P(G) | .624 → .624 | .510 → .516 | .509 → .510 | .595 → .549 | .727 → .590 | .911 → .654 |
| DeHate | sec NLL | .269 → .269 | .285 → .275 | .299 → .281 | .323 → .290 | .352 → .300 | .386 → .304 |
| | sec slope | .52 → .52 | .47 → .50 | .43 → .49 | .39 → .47 | .34 → .45 | .30 → .44 |
| | sec ECE | 5.5 → 5.5 | 7.4 → 6.7 | 8.4 → 7.2 | 9.7 → 7.9 | 10.7 → 8.4 | 11.6 → 8.5 |
| | video NLL of P(G) | .502 → .502 | .543 → .509 | .629 → .526 | .798 → .558 | 1.021 → .591 | 1.306 → .613 |
| HateClipSeg | sec NLL (base) | .800 | .787 | .806 | .865 | .981 | 1.700 |
| | sec slope (base) | .42 | .44 | .41 | .37 | .30 | .13 |

Per-second NLL is lowest at K = 4 / 4 / 1 (O, test), 8 / 2 / 1 (V, test), 2–4 / 1–2 / 1–2 (validation). Calibration of
the resampled arms at K = 8 → full (sec slope; sec NLL), O trials: A2 1.04 → .96; .24 → .09 (HateMM), A1 .77 → .58;
.36 → .28 (HateMM), .71 → .80; .22 → .19 (DeHate); A3 .42 → .27; .49 → .72 (HateMM), .43 → .30; .30 → .39 (DeHate).

**Answer.**
- Yes, calibration gets worse as answers accumulate, on all three corpora and on test and validation alike. The
  posterior is already too extreme before the second answer (slope .52–.57 at K = 1); the slope falls at every
  budget, NLL rises from K = 4–8 on HateMM and HateClipSeg and from K = 2 on DeHate, and the video-level P(G) degrades
  most (DeHate video NLL .50 → 1.31).
- `kish:0.5` reduces the degradation and does not only change ranking (full-tree sec NLL .814 → .569 HateMM,
  .386 → .304 DeHate, 1.700 → .968 HateClipSeg; video NLL 1.306 → .613 DeHate), but it does not make the posterior
  calibrated: slope stays .33–.44 at the full tree and still falls with K.
- Over-confidence does not by itself explain the AP fall: HateClipSeg has the largest degradation (slope .13 at the
  full tree) and no AP fall; A3 leaves calibration as bad as with the real answers (HateMM slope .27, NLL .72 at the
  full tree) while removing the AP fall. With independent answers from the real marginals (A1) NLL falls with K.
  The growing over-confidence follows from the video-level shared component of the answers; the AP fall follows from
  the nested-node part.

## C. Answer distributions by true state

Test, all lengths (per length bin, validation, histograms: `tables.md`). Level 0–7; AUC on raw P(Yes) over nodes
(over per-video means in brackets); table columns: mean over the three O trials.

| corpus | n 0 / 1 / 2 | mean level 0 / 1 / 2 | mean P(Yes) 0 / 1 / 2 | JSD 0–1 / 1–2 / 0–2 (bits) | AUC 0→1 | AUC 1→2 | AUC 0→2 | table mean level, no-hate / hate row | table AUC hate vs no-hate | mean table LLR (hate − no-hate, nats) on state 0 / 1 / 2 |
|---|---|---|---|---|---|---|---|---|---|---|
| HateMM | 7041 / 1548 / 3354 | 2.35 / 3.68 / 5.28 | .061 / .172 / .526 | .083 / .149 / .329 | .692 (.704) | .746 (.816) | .859 | 2.55 / 6.02 | .902 | −1.68 / −0.70 / +0.88 |
| HateClipSeg | 951 / 2018 / 5060 | 2.43 / 2.91 / 4.33 | .093 / .175 / .398 | .021 / .084 / .159 | .559 (.654) | .684 (.786) | .744 | 2.29 / 5.06 | .818 | −0.79 / −0.49 / +0.33 |
| DeHate | 34681 / 6926 / 4227 | 3.22 / 4.06 / 5.12 | .073 / .135 / .277 | .025 / .048 / .131 | .608 (.666) | .647 (.706) | .740 | 3.25 / 4.18 | .600 | −0.10 / +0.03 / +0.27 |

Further numbers (test): state-1 mean level by distance to the nearest hateful second, < 8 s / 8–31 s / ≥ 32 s:
4.28 / 3.77 / 3.15 (HateMM), 3.29 / 2.75 / 2.62 (HateClipSeg), 4.43 / 4.25 / 3.91 (DeHate). Share of the level variance
between videos (ICC, after removing the length-bin mean), state 0 / 1 / 2: .43 / .34 / .27, .14 / .21 / .32,
.40 / .24 / .32. State-2 answers do not rise with the hateful fraction of the node (Spearman −.19 / −.10 / −.19; nodes
with fraction above .75 are mostly the short ones, so this is confounded with length). Training split (no per-second
labels): non-root nodes of hateful videos have mean level between state 0 and the hateful roots (histograms in
`tables.md`).

Effect on the method under independence (A4 − A1, paired, test): K = 8 AP +4.2 ± 0.8 / +2.2 ± 0.6 / +2.0 ± 0.8 (O),
+2.3 / +3.9 / +3.2 (V); K = 8 W-AUC +5.8 / +2.0 / +3.2 (O); full tree AP +5.9 / +5.4 / +14.9 (O).

**Answer.**
- The two kinds of clean segments are distributed differently: a clean node of a hateful video answers about halfway
  between a node of a normal video and a hateful node (levels 2.35 / 3.68 / 5.28 on HateMM), on every corpus, split
  and length bin. The checkpoint's table gives state 1 the "no hate" row (2.55 on HateMM). A hateful node is
  separated from a clean node of the same videos much less (AUC .75 / .68 / .65) than the table assumes
  (.90 / .82 / .60 for hate vs no-hate), and on DeHate the average state-1 answer is no evidence for "clean" at all
  (mean LLR +0.03 nats).
- It matters for the level of accuracy (A4 − A1: +2 to +4 AP and +2 to +6 W-AUC at K = 8 when the difference is
  removed and answers are independent), but it does not cause the fall: A1 has the real state-1 answers and rises
  monotonically.
- Why the state-specific / conditional likelihood attempts did not help, as far as these data explain it:
  (i) they change the marginal table and leave the answers independent in the model; the fall comes from dependence
  (A), so a marginally correct table cannot remove it. The validation-fitted three-state table of
  `20261109_tree_within` section 11 lost 2.1–2.8 AP at K = 8 on HateMM / HateClipSeg; a correct state-1 row also
  shrinks the per-answer evidence that separates states 1 and 2 (AUC .65–.75), while each answer is still counted as
  independent. (ii) State 1 is not one distribution: it depends on the distance to the hateful seconds (HateMM
  4.28 near, 3.15 far) and on the video (ICC .21–.34, and .14–.43 for state 0 as well), so a single state-1 row or
  slope absorbs video-level shifts that are not specific to state 1.
  Not explained here: the state-specific slope retraining (`reviewer_additions` part C, jobs still queued, no result
  to compare) and why the re-estimated prior weight c of m1 round 6 becomes unstable on DeHate; neither was tested
  directly.

## D. Wave plan against pure greedy

Test, O trials (V trials and K = 4, 64: `tables.md`). cover = mean number of asked nodes covering a second; ≥2 =
share of seconds covered at least twice; nested = share of asked pairs that are nested; r = residual correlation
(against the table's expected level given the true state) over nested / parent–child / disjoint pairs.

| corpus | K | plan | AP / ROC / W-AUC | calls | cover | ≥2 | covered | nested | r nested / parent–child / disjoint |
|---|---|---|---|---|---|---|---|---|---|
| HateMM | 8 | wave | 72.7 / 89.8 / 79.7 | 7.63 | 1.87 | .60 | .82 | .24 | .70 / .78 / .35 |
| | 8 | greedy | 71.2 / 89.2 / 77.4 | 7.63 | 2.00 | .65 | .81 | .31 | .69 / .78 / .35 |
| | 16 | wave | 72.8 / 89.7 / 79.2 | 14.11 | 2.61 | .71 | .90 | .19 | .60 / .75 / .35 |
| | 16 | greedy | 72.0 / 89.4 / 77.3 | 14.11 | 2.73 | .75 | .88 | .24 | .61 / .74 / .36 |
| | 32 | wave | 71.7 / 89.2 / 79.0 | 25.02 | 3.40 | .81 | .98 | .15 | .58 / .75 / .36 |
| | 32 | greedy | 70.0 / 88.1 / 77.1 | 25.02 | 3.50 | .85 | .95 | .17 | .60 / .75 / .37 |
| | full | both | 68.3 / 87.5 / 78.2 | 55.81 | 5.18 | .99 | 1.00 | .08 | .51 / .75 / .32 |
| HateClipSeg | 8 | wave | 70.9 / 70.0 / 60.9 | 8.00 | 0.33 | .06 | .23 | .02 | .62 / .79 / .21 |
| | 8 | greedy | 70.6 / 70.0 / 60.4 | 8.00 | 0.36 | .07 | .23 | .05 | .54 / .71 / .20 |
| | 16 | wave | 72.0 / 71.7 / 63.6 | 16.00 | 0.54 | .07 | .39 | .02 | .40 / .77 / .19 |
| | 16 | greedy | 71.8 / 70.5 / 63.3 | 16.00 | 0.60 | .11 | .38 | .04 | .54 / .73 / .18 |
| | 32 | wave | 72.8 / 72.1 / 65.7 | 32.00 | 0.93 | .08 | .70 | .01 | .32 / .73 / .18 |
| | 32 | greedy | 71.7 / 70.6 / 65.1 | 32.00 | 1.16 | .27 | .62 | .04 | .51 / .68 / .17 |
| | full | both | 72.8 / 69.7 / 65.3 | 101.63 | 6.63 | 1.00 | 1.00 | .09 | .40 / .70 / .19 |
| DeHate | 8 | wave | 30.5 / 78.6 / 69.2 | 7.26 | 2.65 | .91 | .99 | .40 | .70 / .77 / .43 |
| | 8 | greedy | 29.4 / 78.4 / 68.3 | 7.26 | 2.67 | .91 | .98 | .45 | .69 / .77 / .46 |
| | 16 | wave | 29.2 / 79.5 / 71.1 | 13.00 | 3.35 | .96 | 1.00 | .29 | .65 / .76 / .39 |
| | 16 | greedy | 28.4 / 78.9 / 70.7 | 13.00 | 3.32 | .95 | .99 | .32 | .64 / .76 / .41 |
| | 32 | wave | 27.8 / 79.5 / 72.2 | 21.96 | 3.99 | .98 | 1.00 | .20 | .62 / .77 / .37 |
| | 32 | greedy | 27.8 / 79.2 / 71.7 | 21.96 | 3.97 | .98 | 1.00 | .22 | .61 / .76 / .38 |
| | full | both | 27.0 / 79.4 / 73.2 | 39.82 | 4.66 | .99 | 1.00 | .11 | .57 / .77 / .30 |

Wave − greedy AP at K = 8 / 16: O trials +1.5 / +0.8 (HateMM), +0.3 / +0.2 (HateClipSeg), +1.1 / +0.8 (DeHate);
V trials −0.3 / −0.2, +0.2 / −0.3, +0.2 / +0.1.

**Answer.** The wave plan removes little of the correlation in the range K ≤ 16. It lowers the share of nested pairs
among the asked questions by 5–7 points on HateMM and DeHate (K = 8: .31 → .24, .45 → .40) and leaves the residual
correlations of the asked answers unchanged (nested .70, parent–child .77–.78, disjoint .35–.45 with and without the
plan). On DeHate 91% of the seconds are already covered at least twice at K = 8 with the plan (videos are short: the
full tree has 40 questions on average), on HateMM 60%; the plan cannot avoid nesting there. On HateClipSeg (long
videos) only 6–8% of the seconds are covered twice up to K = 32 with the plan (27% at K = 32 without), and that
corpus has no fall. The AP gain of the plan at K = 8 is +1.5 / +0.3 / +1.1 on the test-selected trials and
−0.3 / +0.2 / +0.2 on the validation-selected ones, i.e. not established. With the plan the base curve still falls
inside the practical range on DeHate (K = 8 → 16: 30.5 → 29.2 O, 26.5 → 25.5 V).

## Which reading the evidence supports

1. **Dependence between answers: supported, and it is the cause of the fall.** Every arm with independent answers
   rises monotonically to the full tree (A1 ΔAP 8→full +10.2 / +12.0 / +14.0 against −4.4 / +1.9 / −3.5 with the real
   answers), also with the real, misspecified marginals. Breaking only the node-specific nested dependence inside each
   video (A3) removes the fall (ΔAP +0.5 HateMM O, −0.1 / +1.1 DeHate O / V; full-tree AP +1.4 to +3.8 over the real
   answers) and reproduces the `kish:0.5` curve. A dependency-aware likelihood for nested questions is the reading to
   pursue; what it can recover is the A3 / `kish:0.5` level (a flat or slowly rising curve), not the A1 level, because
   the video-level shared component of the answers (disjoint-pair residual correlation .2–.45) is missing information,
   not double counting.
2. **Over-confidence: present, but a consequence, not the cause of the fall.** It grows from K = 2–8 on all corpora,
   is largest on HateClipSeg where AP does not fall, and stays unchanged under A3 where the fall is gone.
   `kish:0.5` halves the NLL growth and leaves slope .33–.44.
3. **Clean segments of hateful videos answer differently: true and worth 2–4 AP at K = 8 under independence, but not
   the cause of the fall,** and a better three-state table alone has already failed (it does not touch dependence).
4. **The wave plan handles the practical range: not supported** on HateMM and DeHate (correlations of the asked
   answers unchanged, 60% / 91% of seconds covered twice at K = 8, gain not present on validation-selected trials);
   on HateClipSeg nesting does not occur before K = 64 with or without it.

## Not settled / limits

- A1, A4, A5, A2 also remove the dependence between a video's answers and its own prior; A5 restores only a coarse
  part of it (three bins of the prior P(G) per label class) and is 1.8 / 0.2 / 4.5 AP below A1 at the full tree (O trials). The size of
  the A1 gain is therefore an upper bound on what answer–answer dependence costs.
- A3 is partial (root and many depth-1 nodes unchanged) and also removes position information inside a group
  (for example the distance of a clean node to the hateful seconds), which works against it; its K = 8 AP is 0–1.6
  below the real answers.
- Residual correlations are pooled over pairs; at K = 64 and the full tree long videos dominate.
- The DeHate K = 8 advantage of base inference over `kish:0.5` / A3 (1.6 AP on O trials, 0.4 on V trials) is not
  attributed; the O trials were selected on test at K = 8 under base inference.
- Not bit-exact with m1 (CPU vs GPU, largest metric difference 9.7e-4). 5 resamples per arm; sd over resamples only,
  not over trial selection.
- No method variant was built or tested here; "dependency-aware likelihood" is a direction supported by the
  attribution, not a result.
