# E1 + E5 of the HALT revision checklist (2026-12-12)

Checklist: `research-wiki/REVISION_CHECKLIST.md`, items **[E1]** (video-level discrimination, positive-only / Oracle-G
localization, segment mAP@tIoU) and **[E5]** (paired bootstrap with 95% intervals, per-seed ablation differences,
validation K-scaling curves). No training, no GPU, no VLM call; everything is computed from stored 1 fps score files
and from CPU replays of stored checkpoints on cached VLM answers. Mechanism hypothesis: none (measurement only).

Hosts: analysis on uoa-lab2 (`sc474399`, CPU); the checkpoint replays (`replay_o.py`) on uoa-lab1 (`sc474397`, CPU),
because the backbone features (`results/reproduction/features/`) are not on uoa-lab2; outputs copied back with
`rsync -a`. Log: `runs/20261212_halt_revision/e1_e5/run.log` (first line = host).

## 0. Verdict against the checklist Pass criteria (numbers ×100; details and all rows in section 5)

**E1**

| criterion | verdict | key numbers | backing file |
|---|---|---|---|
| Positive-only and Oracle-G: HALT ahead of the strongest weakly supervised and the strongest dense VLM baseline on all three corpora | **FAIL** (holds on HateMM and DeHate against the Table 1 rows; does not hold on HateClipSeg) | Positive-only AP / ROC. HateMM: HALT 77.8 / 71.3; best weak MACIL-SD 76.5 / 70.5; best Table 1 VLM PRISM 68.2 / 62.8; best appendix dense row Qwen3-VL-8B 32 s 71.7 / 66.9. HateClipSeg: HALT 72.3 / 64.3, below InternVL3.5-8B 4 s (AP 73.2) and MARS (72.7 / 65.3); appendix InternVL3.5-8B 8 s AP 74.3; taxonomy-prompt run 77.3 / 70.1. DeHate: HALT 47.9 / 61.5; best weak Fed-WSVAD 36.4 / 55.9; InternVL3.5-8B 4 s 42.3 / 61.2 (ROC margin +0.4); appendix InternVL3.5-8B 8 s 42.5 / 61.8 (HALT ROC −0.2). Oracle-G gives the same ordering: HateMM HALT 77.6 / 93.2 (Y·s) vs MACIL-SD 76.5 / 93.2 (ROC equal to the first decimal; +0.2 with the floor version); HateClipSeg HALT 72.3 / 73.5 vs InternVL3.5-8B AP 73.2 and MARS ROC 74.3; DeHate HALT 47.9 / 93.0 vs InternVL3.5-8B 42.3 / 92.9. | `e1_metrics.json`, `e1_summary.json` |
| HALT leads on Avg mAP@0.1:0.5 on all three corpora | **PASS against every Table 1 row**, under the primary protocol and all three sensitivity variants; **not** against the appendix long-window dense rows on HateMM and HateClipSeg | Primary Avg mAP: HateMM HALT 17.7 vs best Table 1 row VideoMind 13.4; HateClipSeg 18.2 vs MARS 16.8; DeHate 11.6 vs VideoMind 6.8. Appendix rows: HateMM InternVL3.5-8B All 21.9, 32 s 21.2, Qwen3-VL-8B 32 s 20.8; HateClipSeg Qwen3-VL-8B 32 s 22.7, 16 s 21.8; DeHate InternVL3.5-8B All 11.6 (equal), 32 s 11.1. | same |
| Video-level table complete and consistent | **Complete** (every Table 1 row and HALT, three corpora, max / top-k / mean, plus HALT's own posterior). **Consistent with "HALT is the best video-level detector" on HateMM and HateClipSeg, not on DeHate** | Video max ROC / AP: HateMM HALT 94.2 / 92.7 (next Table 1 rows: InternVL3.5-8B 92.7 / 90.9, CLARA 91.8 / 90.6; appendix InternVL3.5-8B All ROC 94.4); HateClipSeg HALT 89.0 / 98.4 (next EventVAD ROC 85.5); DeHate HALT 77.8 / 47.7, second to CLARA 80.0 / 52.1. HALT posterior P(G = 1 \| o_Q, X) at K = 8, ROC / AP: 94.1 / 92.8, 82.0 / 97.1, 78.8 / 49.2 (prior before any call: 85.9 / 80.9, 68.1 / 92.7, 71.3 / 38.7). | same |

**E5**

| criterion | verdict | key numbers | backing file |
|---|---|---|---|
| All claimed Table 1 leads p < 0.05 with 95% interval (paired bootstrap by video, 10,000 resamples, HALT 3-seed mean vs strongest Table 1 baseline) | **FAIL: 4 of the 8 claimed leads reach p < 0.05** | HateMM: AP +9.9 [+2.5, +17.1] p .0048 vs CLARA (pass); ROC +2.6 [−0.8, +6.1] p .063 vs CLARA (fail); W-AUC +14.0 [+8.7, +19.5] p .0001 vs VideoMind (pass). HateClipSeg (79 test videos): AP +1.9 [−3.0, +7.6] p .216 vs MARS (fail); ROC +2.3 [−2.7, +7.5] p .200 vs MARS (fail); W-AUC −1.2 [−5.8, +3.5] (MARS higher; the paper claims no lead here). DeHate: AP +11.2 [+2.8, +19.4] p .0034 vs CLARA (pass); ROC +1.2 [−4.1, +6.5] p .314 vs CLARA (fail); W-AUC +8.0 [+3.4, +12.5] p .0005 vs EventVAD (pass). p one-sided; two-sided = 2×. | `e5_bootstrap_table1.json` |
| — how the p-values printed in Table 1 were produced | **No script in the repository produces them; all 8 are reproduced to the printed digits by a one-sided t-test over the 3 HALT seeds**: paired t-test by seed id against 3-seed baselines (CLARA), one-sample t-test against the single number of one-run baselines (VideoMind, MARS, EventVAD) | paper / recomputed: HateMM 5.5e-3 / 5.53e-3, 1.6e-2 / 1.62e-2, 1.6e-3 / 1.62e-3; HateClipSeg 1.8e-2 / 1.82e-2, 3.7e-3 / 3.73e-3; DeHate 4.1e-3 / 4.13e-3, 3.1e-2 / 3.11e-2, 6.2e-3 / 6.16e-3. These tests use n = 3 and measure only the spread of HALT over training seeds (seed sd 0.3–2.0); they do not account for test-video sampling, which is what the bootstrap intervals above measure. The caption of Table 1 has to state which test is reported. | same (`seed_level_ttests`) |
| `Node EIG`: paired Δ positive on ≥ 2 corpora with std ≪ mean | **FAIL for the comparison Table 3 prints; partly met for AP on the same checkpoints; not met for W-AUC in either comparison** | Table 3's Node EIG row uses other checkpoints than Full on HateMM (2 of 3 seeds). ΔAP mean ± sd (per seed): HateMM +2.0 ± 2.1 (−0.0, +4.3, +1.8) p .14; HateClipSeg +0.5 ± 0.9 p .28; DeHate +2.3 ± 1.6 p .053. ΔW-AUC: +3.7 ± 4.7 (+6.2, −1.7, +6.6); +0.4 ± 1.3; −1.2 ± 1.4. Same checkpoints as Full, only the ordering rule changed (CPU replay): ΔAP +3.5 ± 0.7 p .018; +1.1 ± 0.4 p .050; +2.4 ± 1.8 p .0008 (all 9 per-seed ΔAP positive); ΔW-AUC +0.3 ± 2.3; +0.6 ± 0.8; +0.0 ± 0.6 (no effect). | `e5_ablation.json` |
| `w/o Weight c` (emphasised row) | Positive ΔAP on all corpora; W-AUC effect not on HateMM in the Table 3 comparison | Table 3 comparison (revision-7 checkpoints with c = 1): ΔAP +3.0 ± 1.3 p .069; +4.8 ± 1.9 p .0001; +4.0 ± 0.4 p .009; ΔW-AUC −1.1 ± 0.9; +4.0 ± 1.1; +1.9 ± 1.0. Same checkpoints as Full with c = 1: ΔAP +3.8 ± 0.9 p .006; +3.2 ± 0.1 p .0003; +5.3 ± 1.9 p .0003; ΔW-AUC +2.1 ± 2.4 p .095; +4.5 ± 0.2 p .003; +2.1 ± 2.8 p .048. | same |
| All Table 3 variants: per-seed files located | **All 14 rows located and reproduced** (largest difference to the printed AP / W-AUC .0005) — but 12 rows are not ablations of the Full row's model (section 6) | With the matched reference the differences shrink and several lose their sign: e.g. w/o Backbone ΔW-AUC −1.3 / −6.4 / +3.7, w/o Frame ΔW-AUC −1.5 / −3.6 / +1.1, Breadth-First ΔAP +2.2 / +4.9 / +0.7. | same |
| Validation K-curve clearly supports K = 8 | **FAIL** | Validation argmax K for AP / ROC / W-AUC, Table 1 checkpoints: HateMM 2 / 2 / 4 (K = 8 is 5.4 / 2.1 / 0.9 below the maximum); HateClipSeg Full / Full / Full (K = 8 is 7.0 / 4.7 / 10.9 below; monotone increase); DeHate 16 / 16 / Full (K = 8 is 0.7 / 0.5 / 5.5 below). The same reading holds over all 60 checkpoints and for validation-selected checkpoints. On test, AP is highest at K = 8 on HateMM (72.7; Full 68.3) and DeHate (30.5; Full 27.0) and at Full on HateClipSeg (72.8 vs 70.9). K = 8 is a budget choice; validation does not select it. | `e5_kcurve.json` |

Nothing here needs a GPU.

## 1. What was run

| step | command | output (under `runs/20261212_halt_revision/e1_e5/`) |
|---|---|---|
| checkpoint replays (uoa-lab1 CPU, 3 threads per corpus, 2–8 min per corpus) | `python experiments/20261212_halt_revision/e1_e5/replay_o.py --corpus {hatemm,hateclipseg,dehate}` | `replay/<corpus>/seed<s>_trial<k>_<variant>.{json,npz}`, `..._scores_test_fixed8.jsonl`, `replay/replay_<corpus>.log` |
| E1 | `python experiments/20261212_halt_revision/e1_e5/e1_metrics.py` | `e1_metrics.json`, `e1_summary.json`, `e1_metrics.log` |
| E5 (1) | `python experiments/20261212_halt_revision/e1_e5/e5_bootstrap.py` (10,000 resamples, rng seed 20261212 + corpus index, 12 processes) | `e5_bootstrap_table1.json`, `e5_boot_<corpus>.npz` (replicates), `e5_bootstrap.log` |
| E5 (2) | `python experiments/20261212_halt_revision/e1_e5/e5_ablation.py --workers 8` | `e5_ablation.json`, `e5_ablation.log` |
| E5 (3) | `python experiments/20261212_halt_revision/e1_e5/e5_kcurve.py` | `e5_kcurve.json`, `e5_kcurve.log` |
| tables of this file | `python experiments/20261212_halt_revision/e1_e5/make_tables.py` | (stdout, pasted below) |

Code: `common.py` (registry of score files, evaluator wrappers, the new metrics, the bootstrap), one script per step.
The replay script was copied to uoa-lab1's working tree for the run and removed afterwards (it is not committed yet);
it used `src/qtl/cpolicy.py` at commit "M1 Stage A: answer-weight hook in cpolicy (default off) ..." with the hook
off; the replayed HALT scores equal the stored Table 1 scores to the last stored decimal (largest difference 1e-6 on
every seed and corpus, `e5_ablation.json` → `replayed_halt_vs_scores_O_max_abs_diff`).

## 2. Inputs and what "the evaluator" does here

- Gold: the frozen 1 fps arrays `results/reproduction/gt/<corpus>_test.npz` and the video labels, through
  `scripts/reproduction_baselines/hate_common/data.py` (`gt_arrays`, `load_labels`). Test cohorts: HateMM 214 videos
  (85 hateful), HateClipSeg 79 (69 hateful, 67 with both classes), DeHate 1151 (234 hateful, 232 with both classes).
  In all three the video label equals "the gold array has a positive second" (asserted).
- The three main metrics are the output of `scripts/reproduction_baselines/eval_baseline_scores.py::evaluate_scores`
  (core `scripts/duplex/frame_eval_common.py`). Every new grouping (one score per video, hateful videos only, Oracle-G
  scores, bootstrap resamples) is scored with the same module's `rank_roc_auc` / `average_precision` / `evaluate`;
  no AP / AUC formula is written in this directory. New code: the aggregations, the segment protocol, the resampling.
- Score files (all rows reproduce the numbers printed in Table 1 to the printed decimal, largest difference .0005):
  - HALT: `runs/20261130_dynamic_query/scores_O/<corpus>/seed<s>/scores_test_fixed8.jsonl` (Reading O, K = 8).
  - BERT, CLIP, wav2vec 2.0, AVadCLIP, SAGE, CLARA (3 seeds), PRISM, VideoMind, MARS, EventVAD (on Qwen3-VL-8B),
    Qwen3-VL-8B and InternVL3.5-8B (4 s window, the Table 1 rows), VadCLIP on DeHate (fixed preset):
    `runs/20261115_hf_baselines/<dir>/<corpus>/<seed<s>|single>/scores.jsonl`.
  - VadCLIP, CMHKF, MACIL-SD, MultiHateLoc, DSANet, Fed-WSVAD (3 clients), VERA on HateMM / HateClipSeg:
    `~/Hate-follow-up/runs/legacy_lab2_results_pre20261004/reproduction/official_val/final/<method>/<corpus>/seed_<s>/`
    (outside this repository, read only; the branch per method is that of
    `scripts/reproduction_baselines/aggregate_official_val.py`). On DeHate:
    `runs/20260926_dehate_external/baselines/final/` and `runs/20261118_dehate_vera_cmhkf/`.
  - Supplementary rows, not in Table 1: the other dense fixed-window runs of `runs/20261115_hf_baselines/`
    (8 s, 16 s, 32 s, whole video, no-text: the rows of the appendix window table; and the taxonomy-question prompt,
    which is in no table of the paper).

## 3. Definitions (E1)

**(1) Video level.** One score per test video, video label Y as above; ROC-AUC and AP over videos. Aggregations of
the per-second scores: `max`; `top-k mean` with k = ⌊T / 16⌋ + 1 (the video score of Sultani-style top-k MIL, as in
RTFM and VadCLIP); `mean` (for reference). For HALT also its own posterior P(G = 1 | o_Q, X) after the 8 calls and
the prior P(G = 1 | X), read from the CPU replay of the Table 1 checkpoints (`p_G` of `cpolicy.run_batch`).

**(2) Positive-only and Oracle-G.** Positive-only: pooled AP / ROC over the seconds of the hateful test videos only.
Oracle-G: every video's scores multiplied by its true label Y, then pooled AP / ROC over the full test set.
Two versions are reported because the multiplication is sensitive to exact zeros: `Y·s` (the checklist definition) and
`floor` (seconds of non-hateful videos placed strictly below every second of hateful videos). They differ only for
methods with seconds scored exactly 0 inside hateful videos, which then tie with all non-hateful seconds (VERA,
VideoMind, SAGE on DeHate, HALT on HateMM by .002). Rows whose scores are log-odds (MARS, the dense VLM rows) or
slightly negative (PRISM on DeHate) have no meaningful `Y·s`; for them a strictly positive monotone map followed by
the multiplication is exactly `floor`, which is what both columns show.

**(3) Segment mAP@tIoU.** One protocol, fixed before any number was looked at, identical code for every row, no label
and no fitted or per-corpus quantity:
- Gold segments: maximal runs of positive seconds of the frozen 1 fps gold array (half-open, in seconds).
- Proposals: per video, thresholds θ = min + α (max − min) of that video's own scores for α = 0.1, …, 0.9; every
  maximal run of seconds above θ is a proposal (a video with constant scores gives the whole video as one proposal).
  This is the multi-threshold class-activation thresholding of weakly supervised temporal action localization
  (STPN, CVPR 2018; AutoLoc, ECCV 2018; BaS-Net, AAAI 2020 and later work evaluate on THUMOS14 / ActivityNet this
  way); thresholds relative to the video's own range make it independent of each method's score scale.
- Confidence: mean per-second score inside the proposal (STPN). Greedy NMS at temporal IoU 0.5.
- AP per IoU threshold as in the ActivityNet / THUMOS evaluation: all proposals of all test videos in one list
  ordered by confidence; a proposal is a true positive if its IoU with a not-yet-matched gold segment of its video
  reaches the threshold; interpolated AP; one class, so mAP = AP. tIoU ∈ {0.1, 0.2, 0.3, 0.4, 0.5} and their mean.
  Proposals are produced for every test video, also the non-hateful ones (their proposals are false positives), so
  the measure includes video-level ranking through the confidence, as in the action-localization protocol.
  Ties in confidence are broken by one fixed pseudo-random video order shared by all methods.
- Sensitivity, also fixed in advance and reported next to the primary numbers: NMS 0.3 and 0.7; outer–inner-contrast
  confidence (inner mean − mean of a margin of a quarter of the proposal length on each side + 0.2 × the video's top-k
  mean, the constants of the public BaS-Net-family implementations).
- Reading aid: a whole-video constant score (the "All" rows) yields one proposal per video = the whole video. Its mAP
  is not small on these corpora because hateful spans are long relative to the videos (HateMM: a single whole-video
  proposal reaches IoU 0.5 for many hateful videos), so the "All" rows are the reference for what video-level ranking
  alone gives under this measure.

## 4. Definitions (E5)

**(1) Paired bootstrap.** 10,000 resamples of the test videos with replacement; one index table per corpus shared by
all methods and seeds. On each resample: pooled AP and ROC on the concatenated seconds of the drawn videos (a video
drawn twice counts twice), W-AUC = mean of the evaluator's per-video AUCs over the drawn hateful videos with both
classes. Multi-seed methods: the metric is computed per seed on each resample and averaged over the seeds (HALT 3;
baseline 3 or 1), difference = HALT mean − baseline mean. Reported: 95% percentile interval of HALT, of the baseline
and of the difference; p one-sided = (#{difference ≤ 0} + 1) / 10,001 (smallest possible value 1.0e-4); p two-sided =
2 × the smaller tail. The interval describes test-video sampling for the 3-seed mean; seed-to-seed spread is listed
separately (sd over seeds; each single HALT seed against the baseline mean). Comparators per column: the best
Table 1 row (the checklist's requirement), the best weakly supervised row, the best training-free / VLM row of
Table 1, and as supplement the best appendix dense-window row and the best taxonomy-prompt run.

**(2) Ablations.** Δ_s = Full_s − Variant_s per seed id; mean, sd (n − 1); one-sided paired bootstrap p by video as in
(1) for the mean over seeds, and per seed. Two references, because the rows of Table 3 are not ablations of HALT's own
checkpoints (section 6): the paper's Full row, and the run each variant was actually derived from.

**(3) Validation K-curves.** Official policy (`cpolicy.run_batch`, `order="frame_eig_chain"`, `plan="wave"`, stored
prior weight), one trajectory per video, scores after K calls, K ∈ {1, 2, 4, 8, 16, 32, Full}; Full = every queryable
node (512-call cap, never reached). Validation metrics use the validation per-second gold (analysis only).

## 5. Results

### E1 tables (test, %, 3-seed mean for trained rows; source `runs/20261212_halt_revision/e1_e5/e1_metrics.json`, per-seed values and sd inside)

Rows below the HALT row are dense fixed-window runs that are not Table 1 rows: 8 s / 16 s / 32 s / All / no-text are rows of the paper's appendix window table; the taxonomy-question prompt is in no table of the paper.

**HateMM — video level** (ROC / AP of one score per video; max, top-k mean with k = ⌊T/16⌋ + 1, mean) **and positive-only / Oracle-G** (pooled AP / ROC)

| row | frame AP / ROC / W | video max ROC / AP | video top-k ROC / AP | video mean ROC / AP | pos-only AP / ROC | Oracle-G (Y·s) AP / ROC | Oracle-G (floor) AP / ROC |
|---|---|---|---|---|---|---|---|
| BERT | 38.3 / 63.6 / 51.9 | 75.0 / 65.9 | 74.7 / 67.0 | 72.5 / 63.3 | 62.9 / 54.6 | 62.9 / 89.5 | 62.9 / 89.5 |
| CLIP | 45.8 / 72.0 / 52.3 | 81.5 / 75.8 | 83.0 / 78.0 | 82.4 / 77.4 | 64.9 / 58.4 | 64.9 / 90.4 | 64.9 / 90.4 |
| wav2vec 2.0 | 44.2 / 69.2 / 56.1 | 75.4 / 68.4 | 76.6 / 71.0 | 77.6 / 71.9 | 68.0 / 60.7 | 68.0 / 90.9 | 68.0 / 90.9 |
| VadCLIP | 36.8 / 64.2 / 44.2 | 67.7 / 57.7 | 69.5 / 62.0 | 70.1 / 62.4 | 61.1 / 53.5 | 60.9 / 89.1 | 61.1 / 89.3 |
| CMHKF | 42.9 / 70.8 / 44.2 | 78.2 / 70.6 | 79.7 / 72.7 | 80.3 / 73.9 | 63.4 / 58.0 | 63.4 / 90.3 | 63.4 / 90.3 |
| MACIL-SD | 57.3 / 80.7 / 59.5 | 81.5 / 73.3 | 82.2 / 73.9 | 82.4 / 74.8 | 76.5 / 70.5 | 76.5 / 93.2 | 76.5 / 93.2 |
| MultiHateLoc | 49.6 / 72.9 / 63.2 | 85.9 / 80.6 | 86.5 / 81.9 | 85.7 / 81.7 | 67.8 / 61.1 | 67.8 / 91.0 | 67.8 / 91.0 |
| DSANet | 45.2 / 72.2 / 52.6 | 81.1 / 75.6 | 81.6 / 76.4 | 81.6 / 76.7 | 63.1 / 56.7 | 62.4 / 89.2 | 63.1 / 90.0 |
| Fed-WSVAD | 44.2 / 72.9 / 52.0 | 79.9 / 69.7 | 79.9 / 70.2 | 79.4 / 71.7 | 65.3 / 59.3 | 65.3 / 90.6 | 65.3 / 90.6 |
| AVadCLIP | 43.5 / 67.8 / 48.1 | 75.1 / 69.2 | 75.0 / 69.6 | 75.2 / 69.5 | 66.1 / 59.1 | 66.1 / 90.6 | 66.1 / 90.6 |
| SAGE | 50.3 / 73.1 / 61.6 | 82.3 / 78.8 | 83.1 / 80.2 | 82.5 / 77.8 | 70.2 / 65.2 | 70.2 / 92.0 | 70.2 / 92.0 |
| CLARA | 62.8 / 87.2 / 54.9 | 91.8 / 90.6 | 91.9 / 90.7 | 91.9 / 90.8 | 67.1 / 62.9 | 67.1 / 91.4 | 67.1 / 91.4 |
| VERA | 37.3 / 62.2 / 55.9 | 62.8 / 58.4 | 62.7 / 58.2 | 62.7 / 58.5 | 60.3 / 52.3 | 41.1 / 67.1 | 60.3 / 89.0 |
| PRISM | 45.0 / 72.3 / 62.6 | 66.8 / 56.7 | 66.7 / 56.4 | 66.6 / 55.2 | 68.2 / 62.8 | 68.2 / 91.4 | 68.2 / 91.4 |
| VideoMind | 39.9 / 68.0 / 65.8 | 72.7 / 59.7 | 72.8 / 59.8 | 74.3 / 67.4 | 64.5 / 56.6 | 62.8 / 88.1 | 64.5 / 90.0 |
| MARS | 52.8 / 79.1 / 61.1 | 89.0 / 84.7 | 90.6 / 86.9 | 88.7 / 82.1 | 65.9 / 62.1 | 65.9 / 91.3 | 65.9 / 91.3 |
| EventVAD | 51.0 / 76.2 / 58.3 | 89.0 / 82.1 | 89.5 / 84.0 | 88.5 / 81.2 | 67.3 / 61.9 | 67.3 / 91.2 | 67.3 / 91.2 |
| Qwen3-VL-8B | 51.2 / 77.2 / 58.9 | 89.1 / 80.9 | 90.9 / 85.1 | 88.2 / 81.0 | 66.1 / 61.1 | 66.1 / 91.0 | 66.1 / 91.0 |
| InternVL3.5-8B | 51.7 / 76.1 / 60.5 | 92.7 / 90.9 | 93.8 / 92.4 | 89.2 / 84.8 | 66.0 / 60.8 | 66.0 / 91.0 | 66.0 / 91.0 |
| HALT (Ours) | 72.7 / 89.8 / 79.7 | 94.2 / 92.7 | 94.2 / 92.7 | 93.8 / 91.7 | 77.8 / 71.3 | 77.6 / 93.2 | 77.8 / 93.4 |
| Qwen3-VL-8B 8s | 55.4 / 81.1 / 62.8 | 89.8 / 82.2 | 90.6 / 85.1 | 89.7 / 84.4 | 67.2 / 63.2 | 67.2 / 91.5 | 67.2 / 91.5 |
| Qwen3-VL-8B 16s | 58.9 / 84.1 / 65.0 | 90.6 / 83.3 | 90.8 / 83.4 | 91.2 / 86.9 | 69.0 / 65.3 | 69.0 / 92.0 | 69.0 / 92.0 |
| Qwen3-VL-8B 32s | 62.3 / 86.3 / 64.2 | 90.4 / 82.4 | 90.4 / 82.3 | 92.3 / 88.5 | 71.7 / 66.9 | 71.7 / 92.4 | 71.7 / 92.4 |
| Qwen3-VL-8B All | 59.8 / 86.4 / 50.0 | 92.7 / 87.3 | 92.7 / 87.3 | 92.7 / 87.3 | 65.2 / 56.6 | 65.2 / 90.0 | 65.2 / 90.0 |
| Qwen3-VL-8B 8s no-text | 44.5 / 70.8 / 53.9 | 74.0 / 69.9 | 73.4 / 68.9 | 76.4 / 72.5 | 61.4 / 54.3 | 61.4 / 89.5 | 61.4 / 89.5 |
| Qwen3-VL-8B 8s taxonomy question | 49.1 / 77.6 / 63.2 | 79.9 / 71.3 | 80.4 / 71.3 | 74.5 / 60.2 | 67.0 / 63.2 | 67.0 / 91.5 | 67.0 / 91.5 |
| InternVL3.5-8B 8s | 58.0 / 80.9 / 64.7 | 93.1 / 91.4 | 93.4 / 91.5 | 92.1 / 89.0 | 68.7 / 64.4 | 68.7 / 91.8 | 68.7 / 91.8 |
| InternVL3.5-8B 16s | 62.2 / 84.4 / 64.9 | 93.4 / 91.1 | 93.4 / 91.3 | 93.8 / 90.8 | 70.6 / 66.0 | 70.6 / 92.2 | 70.6 / 92.2 |
| InternVL3.5-8B 32s | 64.4 / 86.5 / 60.9 | 94.2 / 92.5 | 94.2 / 92.5 | 94.5 / 92.0 | 71.0 / 66.6 | 71.0 / 92.3 | 71.0 / 92.3 |
| InternVL3.5-8B All | 64.5 / 86.7 / 50.0 | 94.4 / 91.9 | 94.4 / 91.9 | 94.4 / 91.9 | 68.7 / 59.8 | 68.7 / 90.7 | 68.7 / 90.7 |
| InternVL3.5-8B 8s no-text | 41.4 / 68.4 / 57.5 | 72.2 / 69.0 | 72.2 / 69.0 | 76.6 / 71.3 | 59.8 / 52.8 | 59.8 / 89.1 | 59.8 / 89.1 |
| InternVL3.5-8B 8s taxonomy question | 55.9 / 79.0 / 64.0 | 90.5 / 89.8 | 90.4 / 89.5 | 85.3 / 80.9 | 68.4 / 63.8 | 68.4 / 91.7 | 68.4 / 91.7 |

HALT's own video posterior P(G = 1 | o_Q, X) after 8 calls: video ROC 94.1 / AP 92.8; prior P(G = 1 | X) before any call: ROC 85.9 / AP 80.9 (3-seed mean).

**HateMM — segment mAP@tIoU** (primary protocol: NMS 0.5, inner-mean confidence; last three columns = Avg mAP under the three sensitivity variants)

| row | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | Avg 0.1:0.5 | Avg, NMS 0.3 | Avg, NMS 0.7 | Avg, OIC |
|---|---|---|---|---|---|---|---|---|---|
| BERT | 18.8 | 13.0 | 8.4 | 4.2 | 3.2 | **9.5** | 9.3 | 9.4 | 6.6 |
| CLIP | 3.1 | 2.2 | 1.5 | 1.2 | 0.8 | **1.8** | 1.9 | 1.8 | 1.4 |
| wav2vec 2.0 | 2.9 | 1.7 | 1.2 | 0.7 | 0.5 | **1.4** | 1.5 | 1.4 | 2.5 |
| VadCLIP | 8.5 | 5.4 | 4.2 | 3.3 | 2.7 | **4.8** | 4.9 | 4.6 | 4.7 |
| CMHKF | 6.8 | 4.4 | 3.1 | 2.2 | 1.3 | **3.6** | 4.0 | 3.3 | 5.9 |
| MACIL-SD | 2.6 | 2.0 | 1.5 | 0.9 | 0.6 | **1.5** | 1.6 | 1.5 | 1.7 |
| MultiHateLoc | 10.0 | 8.0 | 5.6 | 4.0 | 2.7 | **6.1** | 6.0 | 6.0 | 5.4 |
| DSANet | 14.6 | 10.8 | 8.4 | 6.9 | 5.3 | **9.2** | 9.4 | 9.0 | 7.1 |
| Fed-WSVAD | 3.2 | 2.7 | 1.9 | 1.3 | 0.8 | **2.0** | 2.1 | 1.9 | 2.7 |
| AVadCLIP | 11.3 | 7.4 | 6.1 | 4.9 | 3.5 | **6.7** | 6.7 | 6.4 | 5.3 |
| SAGE | 24.7 | 15.1 | 7.9 | 4.2 | 2.6 | **10.9** | 10.6 | 11.0 | 11.0 |
| CLARA | 16.2 | 12.5 | 6.0 | 4.2 | 3.3 | **8.4** | 8.2 | 8.4 | 7.0 |
| VERA | 12.8 | 8.1 | 5.7 | 3.3 | 2.4 | **6.4** | 6.0 | 5.7 | 7.1 |
| PRISM | 12.5 | 9.3 | 6.3 | 5.1 | 3.6 | **7.4** | 8.0 | 6.1 | 9.9 |
| VideoMind | 20.4 | 14.3 | 13.4 | 10.6 | 8.0 | **13.4** | 13.6 | 13.0 | 12.3 |
| MARS | 20.2 | 13.8 | 9.7 | 5.4 | 3.5 | **10.5** | 10.3 | 10.5 | 11.3 |
| EventVAD | 26.6 | 12.4 | 8.4 | 5.4 | 3.0 | **11.1** | 10.3 | 11.2 | 9.3 |
| Qwen3-VL-8B | 17.1 | 11.3 | 7.2 | 5.0 | 2.4 | **8.6** | 8.6 | 8.4 | 9.5 |
| InternVL3.5-8B | 20.8 | 12.1 | 7.0 | 4.9 | 2.9 | **9.6** | 9.4 | 9.5 | 11.1 |
| HALT (Ours) | 32.3 | 22.7 | 14.4 | 11.3 | 7.8 | **17.7** | 18.1 | 16.1 | 28.1 |
| Qwen3-VL-8B 8s | 26.6 | 17.6 | 12.1 | 5.8 | 4.1 | **13.3** | 12.6 | 13.2 | 12.5 |
| Qwen3-VL-8B 16s | 34.0 | 22.6 | 12.7 | 8.9 | 5.7 | **16.8** | 16.8 | 16.5 | 12.6 |
| Qwen3-VL-8B 32s | 36.4 | 24.8 | 19.0 | 15.4 | 8.5 | **20.8** | 20.4 | 20.3 | 12.7 |
| Qwen3-VL-8B All | 28.7 | 20.3 | 18.5 | 16.0 | 13.8 | **19.5** | 19.5 | 19.5 | 19.5 |
| Qwen3-VL-8B 8s no-text | 10.6 | 8.3 | 6.4 | 3.8 | 2.3 | **6.3** | 6.6 | 6.3 | 6.1 |
| Qwen3-VL-8B 8s taxonomy question | 24.0 | 17.7 | 10.6 | 6.2 | 3.7 | **12.4** | 12.2 | 12.3 | 10.2 |
| InternVL3.5-8B 8s | 32.4 | 20.6 | 14.3 | 7.9 | 5.2 | **16.1** | 15.5 | 15.9 | 15.9 |
| InternVL3.5-8B 16s | 36.3 | 24.6 | 14.5 | 10.6 | 4.7 | **18.1** | 17.9 | 17.9 | 14.3 |
| InternVL3.5-8B 32s | 37.7 | 27.8 | 18.7 | 14.3 | 7.7 | **21.2** | 20.3 | 20.3 | 17.0 |
| InternVL3.5-8B All | 30.4 | 22.9 | 20.9 | 18.7 | 16.4 | **21.9** | 21.9 | 21.9 | 21.9 |
| InternVL3.5-8B 8s no-text | 14.8 | 10.8 | 7.3 | 5.3 | 3.2 | **8.3** | 9.3 | 7.9 | 8.2 |
| InternVL3.5-8B 8s taxonomy question | 32.9 | 22.9 | 14.7 | 8.8 | 5.7 | **17.0** | 16.6 | 16.8 | 15.7 |

**HateClipSeg — video level** (ROC / AP of one score per video; max, top-k mean with k = ⌊T/16⌋ + 1, mean) **and positive-only / Oracle-G** (pooled AP / ROC)

| row | frame AP / ROC / W | video max ROC / AP | video top-k ROC / AP | video mean ROC / AP | pos-only AP / ROC | Oracle-G (Y·s) AP / ROC | Oracle-G (floor) AP / ROC |
|---|---|---|---|---|---|---|---|
| BERT | 55.0 / 51.4 / 49.0 | 66.9 / 92.5 | 69.3 / 93.9 | 57.2 / 91.4 | 60.2 / 49.4 | 60.2 / 62.5 | 60.2 / 62.5 |
| CLIP | 52.2 / 49.5 / 51.5 | 55.3 / 89.4 | 55.3 / 89.0 | 53.8 / 87.3 | 59.5 / 48.7 | 59.5 / 62.0 | 59.5 / 62.0 |
| wav2vec 2.0 | 48.1 / 43.2 / 47.6 | 46.4 / 88.8 | 44.1 / 87.7 | 43.4 / 86.2 | 55.8 / 44.0 | 55.8 / 58.5 | 55.8 / 58.5 |
| VadCLIP | 52.5 / 50.3 / 53.3 | 54.0 / 87.3 | 54.1 / 87.3 | 53.6 / 87.6 | 59.7 / 49.1 | 59.7 / 62.3 | 59.7 / 62.3 |
| CMHKF | 51.5 / 48.7 / 50.8 | 53.5 / 89.0 | 53.2 / 89.0 | 48.6 / 87.3 | 59.0 / 49.0 | 59.0 / 62.2 | 59.0 / 62.2 |
| MACIL-SD | 51.6 / 47.7 / 51.6 | 47.9 / 85.4 | 47.4 / 85.1 | 46.2 / 86.5 | 60.0 / 48.1 | 60.0 / 61.5 | 60.0 / 61.5 |
| MultiHateLoc | 53.9 / 52.4 / 52.4 | 60.3 / 89.8 | 64.3 / 90.0 | 56.9 / 88.6 | 59.7 / 49.9 | 59.7 / 62.8 | 59.7 / 62.9 |
| DSANet | 55.3 / 52.8 / 54.5 | 59.7 / 90.9 | 59.3 / 91.1 | 57.6 / 89.8 | 61.1 / 50.9 | 61.1 / 63.6 | 61.1 / 63.6 |
| Fed-WSVAD | 56.2 / 50.9 / 51.0 | 56.2 / 90.3 | 54.4 / 89.8 | 49.7 / 87.8 | 63.5 / 51.2 | 63.5 / 63.8 | 63.5 / 63.8 |
| AVadCLIP | 55.5 / 53.1 / 56.1 | 64.0 / 92.0 | 62.9 / 91.6 | 60.0 / 89.8 | 61.3 / 51.1 | 61.3 / 63.7 | 61.3 / 63.7 |
| SAGE | 55.3 / 54.5 / 50.6 | 66.7 / 93.3 | 66.7 / 93.8 | 70.0 / 94.5 | 60.3 / 51.7 | 60.3 / 64.2 | 60.3 / 64.2 |
| CLARA | 54.9 / 53.4 / 52.2 | 51.5 / 90.2 | 48.1 / 89.3 | 58.6 / 90.5 | 61.0 / 51.3 | 61.0 / 63.9 | 61.0 / 63.9 |
| VERA | 61.9 / 60.5 / 56.2 | 70.0 / 93.4 | 69.7 / 93.2 | 68.6 / 92.6 | 66.3 / 57.1 | 62.9 / 62.2 | 66.3 / 68.2 |
| PRISM | 66.6 / 66.2 / 57.1 | 70.3 / 95.0 | 69.9 / 94.9 | 64.1 / 93.5 | 70.7 / 65.0 | 70.7 / 74.1 | 70.7 / 74.1 |
| VideoMind | 61.8 / 57.2 / 56.5 | 62.1 / 92.0 | 62.0 / 92.0 | 60.4 / 89.9 | 67.2 / 56.0 | 66.6 / 66.2 | 67.2 / 67.4 |
| MARS | 69.0 / 67.7 / 62.1 | 76.2 / 95.8 | 75.9 / 95.7 | 74.2 / 95.1 | 72.7 / 65.3 | 72.7 / 74.3 | 72.7 / 74.3 |
| EventVAD | 64.6 / 64.9 / 59.7 | 85.5 / 97.3 | 85.1 / 97.2 | 81.6 / 95.9 | 68.3 / 62.1 | 68.3 / 71.9 | 68.3 / 71.9 |
| Qwen3-VL-8B | 68.7 / 67.0 / 59.7 | 85.1 / 97.6 | 86.8 / 97.9 | 74.8 / 94.7 | 72.4 / 64.9 | 72.4 / 74.0 | 72.4 / 74.0 |
| InternVL3.5-8B | 68.7 / 66.0 / 59.9 | 78.8 / 96.3 | 79.3 / 96.0 | 70.7 / 93.6 | 73.2 / 64.4 | 73.2 / 73.6 | 73.2 / 73.6 |
| HALT (Ours) | 70.9 / 70.0 / 60.9 | 89.0 / 98.4 | 88.6 / 98.3 | 87.8 / 98.2 | 72.3 / 64.3 | 72.3 / 73.5 | 72.3 / 73.5 |
| Qwen3-VL-8B 8s | 70.4 / 68.8 / 61.8 | 87.0 / 97.8 | 88.7 / 98.2 | 77.8 / 95.8 | 73.4 / 65.9 | 73.4 / 74.7 | 73.4 / 74.7 |
| Qwen3-VL-8B 16s | 70.8 / 68.9 / 62.3 | 81.3 / 96.8 | 81.3 / 96.8 | 79.6 / 96.2 | 73.4 / 65.2 | 73.4 / 74.2 | 73.4 / 74.2 |
| Qwen3-VL-8B 32s | 69.5 / 66.8 / 58.1 | 84.6 / 97.5 | 84.6 / 97.5 | 83.0 / 96.8 | 71.7 / 61.8 | 71.7 / 71.7 | 71.7 / 71.7 |
| Qwen3-VL-8B All | 67.1 / 62.0 / 50.0 | 83.5 / 97.3 | 83.5 / 97.3 | 83.5 / 97.3 | 68.7 / 54.6 | 68.7 / 66.4 | 68.7 / 66.4 |
| Qwen3-VL-8B 8s no-text | 67.9 / 64.7 / 59.4 | 73.0 / 95.4 | 72.6 / 95.2 | 67.8 / 93.8 | 72.0 / 62.9 | 72.0 / 72.5 | 72.0 / 72.5 |
| Qwen3-VL-8B 8s taxonomy question | 74.8 / 72.6 / 65.7 | 87.7 / 98.2 | 88.8 / 98.2 | 78.1 / 96.4 | 77.3 / 70.1 | 77.3 / 77.9 | 77.3 / 77.9 |
| InternVL3.5-8B 8s | 70.3 / 67.7 / 61.7 | 72.8 / 95.0 | 75.9 / 95.5 | 74.6 / 94.6 | 74.3 / 65.5 | 74.3 / 74.4 | 74.3 / 74.4 |
| InternVL3.5-8B 16s | 70.2 / 67.1 / 61.2 | 75.9 / 95.6 | 75.1 / 95.4 | 76.4 / 95.2 | 73.6 / 64.1 | 73.6 / 73.4 | 73.6 / 73.4 |
| InternVL3.5-8B 32s | 67.8 / 64.8 / 56.4 | 78.1 / 96.1 | 78.0 / 96.1 | 76.8 / 95.6 | 70.8 / 60.9 | 70.8 / 71.1 | 70.8 / 71.1 |
| InternVL3.5-8B All | 64.5 / 60.4 / 50.0 | 79.1 / 96.0 | 79.1 / 96.0 | 79.1 / 96.0 | 66.7 / 53.8 | 66.7 / 65.8 | 66.7 / 65.8 |
| InternVL3.5-8B 8s no-text | 66.7 / 63.4 / 59.0 | 67.2 / 93.7 | 66.7 / 93.4 | 66.7 / 92.7 | 71.9 / 62.0 | 71.9 / 71.8 | 71.9 / 71.8 |
| InternVL3.5-8B 8s taxonomy question | 74.3 / 72.2 / 64.1 | 82.6 / 96.8 | 85.5 / 97.6 | 82.6 / 97.0 | 77.2 / 69.7 | 77.2 / 77.6 | 77.2 / 77.6 |

HALT's own video posterior P(G = 1 | o_Q, X) after 8 calls: video ROC 82.0 / AP 97.1; prior P(G = 1 | X) before any call: ROC 68.1 / AP 92.7 (3-seed mean).

**HateClipSeg — segment mAP@tIoU** (primary protocol: NMS 0.5, inner-mean confidence; last three columns = Avg mAP under the three sensitivity variants)

| row | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | Avg 0.1:0.5 | Avg, NMS 0.3 | Avg, NMS 0.7 | Avg, OIC |
|---|---|---|---|---|---|---|---|---|---|
| BERT | 34.3 | 21.5 | 12.3 | 5.9 | 3.0 | **15.4** | 15.0 | 15.8 | 11.5 |
| CLIP | 5.2 | 4.1 | 2.8 | 1.8 | 1.0 | **3.0** | 3.1 | 2.9 | 5.5 |
| wav2vec 2.0 | 4.4 | 3.5 | 2.5 | 1.5 | 0.8 | **2.5** | 2.6 | 2.6 | 8.2 |
| VadCLIP | 29.4 | 21.4 | 12.6 | 6.6 | 3.7 | **14.7** | 14.7 | 13.6 | 19.6 |
| CMHKF | 16.8 | 12.0 | 7.6 | 4.5 | 2.4 | **8.7** | 8.8 | 7.7 | 17.3 |
| MACIL-SD | 4.1 | 3.2 | 2.4 | 1.5 | 0.8 | **2.4** | 2.5 | 2.3 | 4.6 |
| MultiHateLoc | 22.4 | 14.4 | 8.7 | 4.4 | 2.3 | **10.4** | 10.3 | 10.4 | 5.7 |
| DSANet | 28.2 | 18.7 | 12.9 | 7.1 | 4.2 | **14.2** | 13.9 | 13.2 | 16.7 |
| Fed-WSVAD | 6.3 | 4.9 | 3.5 | 1.9 | 1.0 | **3.5** | 3.8 | 3.5 | 5.0 |
| AVadCLIP | 30.8 | 20.1 | 13.5 | 8.6 | 5.0 | **15.6** | 15.9 | 14.8 | 19.3 |
| SAGE | 21.8 | 14.5 | 8.8 | 5.0 | 2.6 | **10.5** | 9.9 | 10.6 | 11.5 |
| CLARA | 17.5 | 10.4 | 6.0 | 3.2 | 1.5 | **7.7** | 7.0 | 7.7 | 8.9 |
| VERA | 12.5 | 8.5 | 6.6 | 4.0 | 2.8 | **6.9** | 6.9 | 5.7 | 10.8 |
| PRISM | 25.6 | 18.5 | 12.2 | 7.0 | 5.0 | **13.7** | 15.0 | 12.1 | 22.5 |
| VideoMind | 22.4 | 14.6 | 7.6 | 3.6 | 2.8 | **10.2** | 9.6 | 10.2 | 9.6 |
| MARS | 29.2 | 22.8 | 15.1 | 10.8 | 5.9 | **16.8** | 17.0 | 15.8 | 22.0 |
| EventVAD | 26.8 | 13.7 | 8.8 | 5.4 | 2.2 | **11.4** | 10.9 | 11.4 | 14.0 |
| Qwen3-VL-8B | 16.4 | 12.8 | 8.5 | 5.5 | 3.1 | **9.3** | 9.1 | 9.0 | 12.4 |
| InternVL3.5-8B | 15.4 | 12.0 | 8.9 | 5.8 | 3.5 | **9.1** | 10.0 | 8.7 | 12.3 |
| HALT (Ours) | 34.1 | 23.6 | 16.7 | 10.6 | 5.9 | **18.2** | 18.1 | 17.2 | 23.0 |
| Qwen3-VL-8B 8s | 26.0 | 20.9 | 15.8 | 10.7 | 6.2 | **15.9** | 15.9 | 15.3 | 23.6 |
| Qwen3-VL-8B 16s | 36.9 | 29.6 | 21.1 | 13.5 | 8.1 | **21.8** | 22.5 | 20.6 | 27.1 |
| Qwen3-VL-8B 32s | 41.5 | 31.0 | 21.1 | 12.9 | 7.0 | **22.7** | 23.6 | 22.8 | 22.0 |
| Qwen3-VL-8B All | 20.9 | 12.8 | 7.5 | 3.4 | 2.3 | **9.4** | 9.4 | 9.4 | 9.4 |
| Qwen3-VL-8B 8s no-text | 22.9 | 19.0 | 13.6 | 8.9 | 5.0 | **13.9** | 14.2 | 13.5 | 18.5 |
| Qwen3-VL-8B 8s taxonomy question | 27.3 | 21.4 | 16.8 | 12.3 | 6.9 | **16.9** | 17.5 | 16.1 | 24.2 |
| InternVL3.5-8B 8s | 23.4 | 18.9 | 14.9 | 9.5 | 6.4 | **14.6** | 15.8 | 14.1 | 20.4 |
| InternVL3.5-8B 16s | 34.8 | 28.1 | 21.1 | 12.6 | 7.5 | **20.8** | 21.8 | 19.9 | 26.4 |
| InternVL3.5-8B 32s | 42.6 | 30.8 | 18.5 | 11.9 | 6.1 | **22.0** | 21.4 | 21.3 | 21.3 |
| InternVL3.5-8B All | 20.3 | 11.9 | 7.4 | 3.0 | 2.2 | **9.0** | 9.0 | 9.0 | 9.0 |
| InternVL3.5-8B 8s no-text | 21.2 | 17.4 | 13.6 | 9.6 | 5.6 | **13.5** | 14.8 | 12.9 | 17.7 |
| InternVL3.5-8B 8s taxonomy question | 26.9 | 20.7 | 15.4 | 9.9 | 7.0 | **16.0** | 17.5 | 15.1 | 23.5 |

**DeHate — video level** (ROC / AP of one score per video; max, top-k mean with k = ⌊T/16⌋ + 1, mean) **and positive-only / Oracle-G** (pooled AP / ROC)

| row | frame AP / ROC / W | video max ROC / AP | video top-k ROC / AP | video mean ROC / AP | pos-only AP / ROC | Oracle-G (Y·s) AP / ROC | Oracle-G (floor) AP / ROC |
|---|---|---|---|---|---|---|---|
| BERT | 17.2 / 64.5 / 55.7 | 71.5 / 41.0 | 70.5 / 42.6 | 68.3 / 39.1 | 38.8 / 57.0 | 38.8 / 92.2 | 38.8 / 92.2 |
| CLIP | 13.1 / 64.2 / 51.6 | 67.4 / 35.3 | 67.6 / 35.4 | 67.5 / 34.2 | 34.3 / 54.0 | 34.3 / 91.6 | 34.3 / 91.6 |
| wav2vec 2.0 | 8.2 / 54.2 / 52.0 | 60.3 / 24.8 | 60.1 / 25.2 | 59.9 / 24.5 | 30.5 / 49.9 | 30.5 / 90.9 | 30.5 / 90.9 |
| VadCLIP | 11.6 / 62.7 / 44.5 | 67.9 / 34.0 | 67.5 / 33.7 | 66.4 / 32.2 | 33.3 / 53.1 | 33.3 / 91.5 | 33.3 / 91.5 |
| CMHKF | 13.4 / 66.6 / 52.8 | 69.3 / 36.4 | 69.3 / 36.4 | 69.0 / 34.9 | 33.2 / 53.1 | 33.2 / 91.4 | 33.2 / 91.4 |
| MACIL-SD | 8.8 / 56.2 / 53.0 | 63.3 / 28.4 | 63.0 / 27.9 | 63.1 / 27.6 | 28.1 / 45.1 | 28.1 / 90.0 | 28.1 / 90.0 |
| MultiHateLoc | 12.9 / 61.1 / 54.6 | 68.1 / 36.6 | 67.9 / 36.7 | 67.0 / 34.8 | 33.5 / 51.5 | 33.3 / 90.7 | 33.5 / 91.1 |
| DSANet | 12.0 / 63.2 / 48.6 | 67.2 / 35.1 | 66.8 / 34.4 | 66.3 / 33.1 | 33.0 / 52.8 | 32.3 / 90.0 | 33.0 / 91.4 |
| Fed-WSVAD | 17.4 / 70.1 / 50.8 | 68.2 / 35.7 | 68.2 / 35.7 | 68.8 / 37.2 | 36.4 / 55.9 | 36.4 / 92.0 | 36.4 / 92.0 |
| AVadCLIP | 13.8 / 64.1 / 49.9 | 68.0 / 36.6 | 67.5 / 36.4 | 66.6 / 34.7 | 34.1 / 53.0 | 34.1 / 91.4 | 34.1 / 91.4 |
| SAGE | 11.0 / 59.3 / 57.2 | 69.5 / 33.6 | 70.3 / 34.8 | 69.2 / 34.3 | 33.6 / 53.3 | 29.0 / 83.3 | 33.6 / 91.5 |
| CLARA | 19.3 / 77.4 / 47.7 | 80.0 / 52.1 | 80.0 / 52.1 | 80.0 / 52.1 | 32.1 / 53.3 | 32.1 / 91.5 | 32.1 / 91.5 |
| VERA | 14.7 / 58.7 / 54.5 | 58.5 / 28.5 | 58.5 / 28.0 | 58.6 / 27.5 | 40.6 / 56.5 | 25.4 / 65.5 | 40.6 / 92.1 |
| PRISM | 11.1 / 54.2 / 55.5 | 58.5 / 28.5 | 58.3 / 28.4 | 54.4 / 26.6 | 35.8 / 53.9 | 35.8 / 91.6 | 35.8 / 91.6 |
| VideoMind | 8.9 / 56.8 / 60.3 | 62.6 / 27.6 | 62.5 / 27.6 | 61.0 / 25.7 | 33.4 / 54.6 | 31.2 / 87.9 | 33.4 / 91.7 |
| MARS | 16.3 / 69.2 / 59.7 | 75.9 / 42.9 | 76.1 / 43.6 | 72.3 / 36.6 | 40.2 / 61.0 | 40.2 / 92.9 | 40.2 / 92.9 |
| EventVAD | 14.0 / 63.8 / 61.3 | 72.8 / 38.8 | 72.8 / 37.7 | 72.8 / 35.9 | 37.6 / 56.9 | 37.6 / 92.1 | 37.6 / 92.1 |
| Qwen3-VL-8B | 16.4 / 66.9 / 59.6 | 75.7 / 43.1 | 75.5 / 42.6 | 70.6 / 34.9 | 40.7 / 59.8 | 40.7 / 92.7 | 40.7 / 92.7 |
| InternVL3.5-8B | 18.2 / 67.6 / 61.1 | 76.1 / 44.6 | 75.9 / 45.4 | 69.3 / 36.8 | 42.3 / 61.2 | 42.3 / 92.9 | 42.3 / 92.9 |
| HALT (Ours) | 30.5 / 78.6 / 69.2 | 77.8 / 47.7 | 77.8 / 47.5 | 77.7 / 49.2 | 47.9 / 61.5 | 47.9 / 93.0 | 47.9 / 93.0 |
| Qwen3-VL-8B 8s | 17.6 / 69.1 / 60.1 | 75.8 / 43.9 | 76.0 / 44.8 | 72.3 / 36.2 | 41.0 / 60.4 | 41.0 / 92.8 | 41.0 / 92.8 |
| Qwen3-VL-8B 16s | 17.3 / 70.5 / 60.8 | 75.9 / 43.6 | 75.9 / 43.7 | 73.3 / 38.4 | 39.8 / 59.9 | 39.8 / 92.7 | 39.8 / 92.7 |
| Qwen3-VL-8B 32s | 17.6 / 71.8 / 56.3 | 75.6 / 44.3 | 75.6 / 44.4 | 74.2 / 40.7 | 39.0 / 59.1 | 39.0 / 92.5 | 39.0 / 92.5 |
| Qwen3-VL-8B All | 14.8 / 69.9 / 50.0 | 75.5 / 42.6 | 75.5 / 42.6 | 75.5 / 42.6 | 30.9 / 49.4 | 30.9 / 90.8 | 30.9 / 90.8 |
| Qwen3-VL-8B 8s no-text | 15.2 / 62.7 / 52.1 | 67.4 / 39.2 | 67.5 / 39.1 | 65.9 / 33.0 | 39.4 / 57.2 | 39.4 / 92.2 | 39.4 / 92.2 |
| Qwen3-VL-8B 8s taxonomy question | 13.4 / 64.4 / 58.3 | 67.7 / 31.0 | 67.6 / 30.9 | 62.9 / 26.4 | 39.4 / 59.0 | 39.4 / 92.5 | 39.4 / 92.5 |
| InternVL3.5-8B 8s | 19.8 / 70.4 / 62.7 | 77.1 / 46.4 | 77.2 / 47.4 | 72.1 / 39.1 | 42.5 / 61.8 | 42.5 / 93.0 | 42.5 / 93.0 |
| InternVL3.5-8B 16s | 19.8 / 72.4 / 61.4 | 77.9 / 48.4 | 77.9 / 48.5 | 74.8 / 43.0 | 40.6 / 60.9 | 40.6 / 92.9 | 40.6 / 92.9 |
| InternVL3.5-8B 32s | 20.2 / 73.9 / 56.2 | 78.3 / 49.0 | 78.3 / 49.0 | 76.8 / 44.5 | 39.1 / 59.3 | 39.1 / 92.6 | 39.1 / 92.6 |
| InternVL3.5-8B All | 16.7 / 72.6 / 50.0 | 77.3 / 45.6 | 77.3 / 45.6 | 77.3 / 45.6 | 32.2 / 50.7 | 32.2 / 91.0 | 32.2 / 91.0 |
| InternVL3.5-8B 8s no-text | 16.2 / 62.7 / 54.9 | 67.6 / 38.7 | 67.6 / 38.5 | 65.2 / 34.5 | 40.0 / 57.5 | 40.0 / 92.2 | 40.0 / 92.2 |
| InternVL3.5-8B 8s taxonomy question | 16.6 / 66.6 / 60.7 | 69.7 / 36.0 | 69.8 / 36.0 | 64.2 / 28.9 | 41.3 / 59.8 | 41.3 / 92.7 | 41.3 / 92.7 |

HALT's own video posterior P(G = 1 | o_Q, X) after 8 calls: video ROC 78.8 / AP 49.2; prior P(G = 1 | X) before any call: ROC 71.3 / AP 38.7 (3-seed mean).

**DeHate — segment mAP@tIoU** (primary protocol: NMS 0.5, inner-mean confidence; last three columns = Avg mAP under the three sensitivity variants)

| row | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | Avg 0.1:0.5 | Avg, NMS 0.3 | Avg, NMS 0.7 | Avg, OIC |
|---|---|---|---|---|---|---|---|---|---|
| BERT | 11.6 | 7.9 | 5.1 | 3.5 | 1.9 | **6.0** | 6.0 | 5.9 | 5.9 |
| CLIP | 1.1 | 0.6 | 0.4 | 0.2 | 0.2 | **0.5** | 0.5 | 0.5 | 0.7 |
| wav2vec 2.0 | 0.7 | 0.5 | 0.3 | 0.2 | 0.1 | **0.3** | 0.4 | 0.3 | 0.4 |
| VadCLIP | 3.1 | 2.1 | 1.3 | 0.8 | 0.5 | **1.5** | 1.7 | 1.5 | 4.1 |
| CMHKF | 4.5 | 3.4 | 2.3 | 1.4 | 0.6 | **2.5** | 2.7 | 2.3 | 5.6 |
| MACIL-SD | 0.7 | 0.6 | 0.4 | 0.3 | 0.2 | **0.4** | 0.5 | 0.4 | 0.8 |
| MultiHateLoc | 1.5 | 0.9 | 0.5 | 0.3 | 0.2 | **0.7** | 0.7 | 0.7 | 1.2 |
| DSANet | 3.2 | 2.3 | 1.6 | 0.7 | 0.5 | **1.7** | 1.7 | 1.6 | 3.0 |
| Fed-WSVAD | 1.3 | 1.1 | 0.8 | 0.5 | 0.3 | **0.8** | 0.9 | 0.8 | 1.1 |
| AVadCLIP | 3.9 | 2.8 | 2.1 | 1.5 | 0.9 | **2.2** | 2.3 | 2.1 | 4.7 |
| SAGE | 6.5 | 3.9 | 2.2 | 1.3 | 0.7 | **2.9** | 2.9 | 2.9 | 3.4 |
| CLARA | 8.9 | 6.3 | 4.2 | 2.7 | 1.5 | **4.7** | 4.8 | 4.6 | 6.0 |
| VERA | 8.1 | 5.8 | 4.0 | 2.8 | 1.9 | **4.5** | 4.7 | 3.9 | 5.5 |
| PRISM | 5.9 | 4.7 | 3.2 | 1.9 | 1.1 | **3.4** | 3.4 | 2.9 | 4.9 |
| VideoMind | 13.2 | 8.5 | 5.4 | 3.9 | 2.8 | **6.8** | 6.9 | 6.4 | 6.6 |
| MARS | 11.1 | 7.7 | 5.1 | 3.4 | 1.8 | **5.8** | 6.1 | 5.8 | 5.7 |
| EventVAD | 9.8 | 5.2 | 3.4 | 2.0 | 1.3 | **4.3** | 4.2 | 4.3 | 4.7 |
| Qwen3-VL-8B | 8.4 | 5.9 | 4.0 | 2.5 | 1.2 | **4.4** | 4.2 | 4.3 | 5.1 |
| InternVL3.5-8B | 10.8 | 7.5 | 5.1 | 3.6 | 2.4 | **5.9** | 5.7 | 5.7 | 5.5 |
| HALT (Ours) | 18.5 | 14.2 | 10.5 | 8.2 | 6.7 | **11.6** | 12.2 | 10.1 | 15.5 |
| Qwen3-VL-8B 8s | 13.4 | 9.3 | 5.9 | 3.8 | 2.0 | **6.9** | 6.9 | 6.8 | 6.6 |
| Qwen3-VL-8B 16s | 16.2 | 10.9 | 7.3 | 5.0 | 2.7 | **8.4** | 8.1 | 8.4 | 7.5 |
| Qwen3-VL-8B 32s | 19.4 | 13.6 | 8.3 | 5.6 | 3.7 | **10.1** | 10.4 | 9.7 | 6.2 |
| Qwen3-VL-8B All | 22.8 | 12.0 | 7.5 | 5.2 | 4.4 | **10.4** | 10.4 | 10.4 | 10.4 |
| Qwen3-VL-8B 8s no-text | 8.8 | 7.1 | 4.6 | 3.6 | 1.8 | **5.2** | 5.4 | 5.0 | 4.6 |
| Qwen3-VL-8B 8s taxonomy question | 8.1 | 6.2 | 4.2 | 2.8 | 1.6 | **4.6** | 4.7 | 4.4 | 5.0 |
| InternVL3.5-8B 8s | 15.7 | 11.6 | 8.6 | 5.5 | 3.2 | **8.9** | 9.0 | 8.6 | 7.0 |
| InternVL3.5-8B 16s | 19.9 | 14.5 | 10.0 | 6.5 | 3.3 | **10.8** | 10.6 | 10.8 | 7.9 |
| InternVL3.5-8B 32s | 21.6 | 14.6 | 9.7 | 5.9 | 3.8 | **11.1** | 11.4 | 11.0 | 7.1 |
| InternVL3.5-8B All | 24.5 | 13.3 | 8.6 | 6.3 | 5.5 | **11.6** | 11.6 | 11.6 | 11.6 |
| InternVL3.5-8B 8s no-text | 11.6 | 8.2 | 5.8 | 4.5 | 3.3 | **6.7** | 7.1 | 6.7 | 4.9 |
| InternVL3.5-8B 8s taxonomy question | 10.4 | 7.7 | 5.1 | 3.3 | 1.9 | **5.7** | 5.8 | 5.4 | 5.3 |

### E5 (1) table: paired bootstrap by video, 10000 resamples (source `runs/20261212_halt_revision/e1_e5/e5_bootstrap_table1.json`)

HALT 95% intervals (3-seed mean, percentile, %):

| corpus (test videos) | AP | ROC | W-AUC |
|---|---|---|---|
| HateMM (214) | 72.7 [63.5, 80.7]; seed sd 2.0 | 89.8 [85.5, 93.3]; seed sd 0.6 | 79.7 [75.7, 83.7]; seed sd 1.4 |
| HateClipSeg (79) | 70.9 [63.8, 78.2]; seed sd 0.6 | 70.0 [64.0, 75.7]; seed sd 0.3 | 60.9 [56.9, 64.8]; seed sd 0.5 |
| DeHate (1151) | 30.5 [20.8, 40.4]; seed sd 1.6 | 78.6 [73.8, 83.0]; seed sd 0.5 | 69.2 [65.5, 72.9]; seed sd 1.5 |

Difference HALT − baseline (%, 95% interval), one-sided p (H1: HALT > baseline) / two-sided p; `paper p` = the value printed in Table 1:

| corpus | metric | comparator | baseline (seeds) | HALT − baseline [95% CI] | p one-sided | p two-sided | paper p | single HALT seeds: p one-sided |
|---|---|---|---|---|---|---|---|---|
| HateMM | AP | best_table1 | CLARA 62.8 (3) | +9.9 [+2.5, +17.1] | 0.0048 | 0.0096 | 5.5e-03 | 0.0245, 0.0006, 0.0075 |
| HateMM | AP | best_weak | CLARA 62.8 (3) | +9.9 [+2.5, +17.1] | 0.0048 | 0.0096 | — | 0.0245, 0.0006, 0.0075 |
| HateMM | AP | best_vlm_table1 | MARS 52.8 (1) | +19.9 [+11.0, +28.6] | 0.0001 | 0.0002 | — | 0.0001, 0.0001, 0.0001 |
| HateMM | AP | best_dense_appendix | InternVL3.5-8B All 64.5 (1) | +8.2 [+1.6, +15.3] | 0.0075 | 0.0150 | — | 0.0348, 0.0009, 0.0127 |
| HateMM | AP | best_dense_unpublished_prompt | InternVL3.5-8B 8s taxonomy question 55.9 (1) | +16.9 [+8.9, +24.6] | 0.0001 | 0.0002 | — | 0.0002, 0.0001, 0.0001 |
| HateMM | ROC | best_table1 | CLARA 87.2 (3) | +2.6 [-0.8, +6.1] | 0.0628 | 0.1256 | 1.6e-02 | 0.1278, 0.0364, 0.0571 |
| HateMM | ROC | best_weak | CLARA 87.2 (3) | +2.6 [-0.8, +6.1] | 0.0628 | 0.1256 | — | 0.1278, 0.0364, 0.0571 |
| HateMM | ROC | best_vlm_table1 | MARS 79.1 (1) | +10.7 [+5.6, +15.7] | 0.0001 | 0.0002 | — | 0.0002, 0.0001, 0.0001 |
| HateMM | ROC | best_dense_appendix | InternVL3.5-8B All 86.7 (1) | +3.1 [-0.1, +6.6] | 0.0300 | 0.0600 | — | 0.0629, 0.0210, 0.0298 |
| HateMM | ROC | best_dense_unpublished_prompt | InternVL3.5-8B 8s taxonomy question 79.0 (1) | +10.8 [+6.6, +15.0] | 0.0001 | 0.0002 | — | 0.0001, 0.0001, 0.0001 |
| HateMM | W-AUC | best_table1 | VideoMind 65.8 (1) | +14.0 [+8.7, +19.5] | 0.0001 | 0.0002 | 1.6e-03 | 0.0001, 0.0001, 0.0001 |
| HateMM | W-AUC | best_weak | MultiHateLoc 63.2 (3) | +16.6 [+11.3, +22.0] | 0.0001 | 0.0002 | — | 0.0001, 0.0001, 0.0001 |
| HateMM | W-AUC | best_vlm_table1 | VideoMind 65.8 (1) | +14.0 [+8.7, +19.5] | 0.0001 | 0.0002 | — | 0.0001, 0.0001, 0.0001 |
| HateMM | W-AUC | best_dense_appendix | Qwen3-VL-8B 16s 65.0 (1) | +14.8 [+9.1, +20.5] | 0.0001 | 0.0002 | — | 0.0001, 0.0001, 0.0001 |
| HateMM | W-AUC | best_dense_unpublished_prompt | InternVL3.5-8B 8s taxonomy question 64.0 (1) | +15.8 [+10.2, +21.3] | 0.0001 | 0.0002 | — | 0.0001, 0.0001, 0.0001 |
| HateClipSeg | AP | best_table1 | MARS 69.0 (1) | +1.9 [-3.0, +7.6] | 0.2155 | 0.4310 | 1.8e-02 | 0.2879, 0.1540, 0.2367 |
| HateClipSeg | AP | best_weak | Fed-WSVAD 56.2 (3) | +14.7 [+8.0, +22.7] | 0.0001 | 0.0002 | — | 0.0002, 0.0001, 0.0001 |
| HateClipSeg | AP | best_vlm_table1 | MARS 69.0 (1) | +1.9 [-3.0, +7.6] | 0.2155 | 0.4310 | — | 0.2879, 0.1540, 0.2367 |
| HateClipSeg | AP | best_dense_appendix | Qwen3-VL-8B 16s 70.8 (1) | +0.0 [-4.5, +5.7] | 0.4498 | 0.8995 | — | 0.5164, 0.3548, 0.4867 |
| HateClipSeg | AP | best_dense_unpublished_prompt | Qwen3-VL-8B 8s taxonomy question 74.8 (1) | -3.9 [-8.9, +2.2] | 0.8862 | 0.2278 | — | 0.8988, 0.8228, 0.9092 |
| HateClipSeg | ROC | best_table1 | MARS 67.7 (1) | +2.3 [-2.7, +7.4] | 0.1999 | 0.3998 | 3.7e-03 | 0.2354, 0.1642, 0.2190 |
| HateClipSeg | ROC | best_weak | SAGE 54.5 (3) | +15.5 [+10.0, +20.7] | 0.0001 | 0.0002 | — | 0.0001, 0.0001, 0.0001 |
| HateClipSeg | ROC | best_vlm_table1 | MARS 67.7 (1) | +2.3 [-2.7, +7.4] | 0.1999 | 0.3998 | — | 0.2354, 0.1642, 0.2190 |
| HateClipSeg | ROC | best_dense_appendix | Qwen3-VL-8B 16s 68.9 (1) | +1.1 [-3.9, +6.2] | 0.3510 | 0.7019 | — | 0.3967, 0.3003, 0.3764 |
| HateClipSeg | ROC | best_dense_unpublished_prompt | Qwen3-VL-8B 8s taxonomy question 72.6 (1) | -2.6 [-8.0, +2.6] | 0.8356 | 0.3290 | — | 0.8563, 0.7837, 0.8444 |
| HateClipSeg | W-AUC | best_table1 | MARS 62.1 (1) | -1.2 [-5.8, +3.5] | 0.7011 | 0.5979 | — | 0.7175, 0.6015, 0.7362 |
| HateClipSeg | W-AUC | best_weak | AVadCLIP 56.1 (3) | +4.8 [+0.4, +9.0] | 0.0160 | 0.0320 | — | 0.0283, 0.0101, 0.0398 |
| HateClipSeg | W-AUC | best_vlm_table1 | MARS 62.1 (1) | -1.2 [-5.8, +3.5] | 0.7011 | 0.5979 | — | 0.7175, 0.6015, 0.7362 |
| HateClipSeg | W-AUC | best_dense_appendix | Qwen3-VL-8B 16s 62.3 (1) | -1.4 [-6.4, +3.8] | 0.7048 | 0.5905 | — | 0.7161, 0.6140, 0.7516 |
| HateClipSeg | W-AUC | best_dense_unpublished_prompt | Qwen3-VL-8B 8s taxonomy question 65.7 (1) | -4.7 [-9.1, -0.4] | 0.9853 | 0.0296 | — | 0.9865, 0.9561, 0.9808 |
| DeHate | AP | best_table1 | CLARA 19.3 (3) | +11.2 [+2.7, +19.4] | 0.0034 | 0.0068 | 4.1e-03 | 0.0019, 0.0106, 0.0048 |
| DeHate | AP | best_weak | CLARA 19.3 (3) | +11.2 [+2.7, +19.4] | 0.0034 | 0.0068 | — | 0.0019, 0.0106, 0.0048 |
| DeHate | AP | best_vlm_table1 | InternVL3.5-8B 18.2 (1) | +12.3 [+2.5, +22.2] | 0.0075 | 0.0150 | — | 0.0049, 0.0140, 0.0085 |
| DeHate | AP | best_dense_appendix | InternVL3.5-8B 32s 20.2 (1) | +10.3 [+0.9, +19.8] | 0.0168 | 0.0336 | — | 0.0127, 0.0335, 0.0160 |
| DeHate | AP | best_dense_unpublished_prompt | InternVL3.5-8B 8s taxonomy question 16.6 (1) | +14.0 [+4.7, +23.1] | 0.0027 | 0.0054 | — | 0.0014, 0.0047, 0.0027 |
| DeHate | ROC | best_table1 | CLARA 77.4 (3) | +1.2 [-4.1, +6.5] | 0.3141 | 0.6281 | 3.1e-02 | 0.3673, 0.2320, 0.3517 |
| DeHate | ROC | best_weak | CLARA 77.4 (3) | +1.2 [-4.1, +6.5] | 0.3141 | 0.6281 | — | 0.3673, 0.2320, 0.3517 |
| DeHate | ROC | best_vlm_table1 | MARS 69.2 (1) | +9.5 [+5.0, +13.8] | 0.0001 | 0.0002 | — | 0.0001, 0.0001, 0.0001 |
| DeHate | ROC | best_dense_appendix | InternVL3.5-8B 32s 73.9 (1) | +4.7 [+0.9, +8.4] | 0.0075 | 0.0150 | — | 0.0144, 0.0023, 0.0144 |
| DeHate | ROC | best_dense_unpublished_prompt | InternVL3.5-8B 8s taxonomy question 66.6 (1) | +12.0 [+7.4, +16.6] | 0.0001 | 0.0002 | — | 0.0001, 0.0001, 0.0001 |
| DeHate | W-AUC | best_table1 | EventVAD 61.3 (1) | +7.9 [+3.4, +12.5] | 0.0005 | 0.0010 | 6.2e-03 | 0.0057, 0.0013, 0.0001 |
| DeHate | W-AUC | best_weak | SAGE 57.2 (3) | +12.0 [+7.4, +16.4] | 0.0001 | 0.0002 | — | 0.0001, 0.0001, 0.0001 |
| DeHate | W-AUC | best_vlm_table1 | EventVAD 61.3 (1) | +7.9 [+3.4, +12.5] | 0.0005 | 0.0010 | — | 0.0057, 0.0013, 0.0001 |
| DeHate | W-AUC | best_dense_appendix | InternVL3.5-8B 8s 62.7 (1) | +6.5 [+1.6, +11.5] | 0.0059 | 0.0118 | — | 0.0366, 0.0089, 0.0003 |
| DeHate | W-AUC | best_dense_unpublished_prompt | InternVL3.5-8B 8s taxonomy question 60.7 (1) | +8.5 [+3.7, +13.5] | 0.0004 | 0.0008 | — | 0.0056, 0.0008, 0.0001 |

Seed-level t-tests on the same comparisons (probe of where the printed p-values could come from; n = 3 seeds):

| corpus | metric | baseline | paper p | seed-level tests (p) |
|---|---|---|---|---|
| HateMM | ap | CLARA | 5.5e-03 | welch_two_sided 5.7e-03; welch_one_sided 2.9e-03; student_two_sided 1.5e-03; student_one_sided 7.7e-04; paired_two_sided 1.1e-02; paired_one_sided 5.5e-03 |
| HateMM | roc | CLARA | 1.6e-02 | welch_two_sided 5.5e-03; welch_one_sided 2.8e-03; student_two_sided 5.5e-03; student_one_sided 2.8e-03; paired_two_sided 3.2e-02; paired_one_sided 1.6e-02 |
| HateMM | within | VideoMind | 1.6e-03 | one_sample_two_sided 3.2e-03; one_sample_one_sided 1.6e-03 |
| HateClipSeg | ap | MARS | 1.8e-02 | one_sample_two_sided 3.6e-02; one_sample_one_sided 1.8e-02 |
| HateClipSeg | roc | MARS | 3.7e-03 | one_sample_two_sided 7.5e-03; one_sample_one_sided 3.7e-03 |
| HateClipSeg | within | MARS | — | one_sample_two_sided 5.9e-02; one_sample_one_sided 9.7e-01 |
| DeHate | ap | CLARA | 4.1e-03 | welch_two_sided 4.7e-03; welch_one_sided 2.3e-03; student_two_sided 2.9e-04; student_one_sided 1.4e-04; paired_two_sided 8.3e-03; paired_one_sided 4.1e-03 |
| DeHate | roc | CLARA | 3.1e-02 | welch_two_sided 3.9e-02; welch_one_sided 1.9e-02; student_two_sided 2.1e-02; student_one_sided 1.1e-02; paired_two_sided 6.2e-02; paired_one_sided 3.1e-02 |
| DeHate | within | EventVAD | 6.2e-03 | one_sample_two_sided 1.2e-02; one_sample_one_sided 6.2e-03 |

### E5 (2) table: ablation paired per-seed differences (source `runs/20261212_halt_revision/e1_e5/e5_ablation.json`; %, Δ = Full − Variant, mean ± sd over the 3 seeds (n − 1), per-seed Δ in brackets, p = one-sided paired bootstrap by video, 10000 resamples)

**Reference = the paper's Full row (HALT, Reading O), same seed id — the difference Table 3 shows**

| variant | HateMM ΔAP | HateMM ΔW-AUC | HateClipSeg ΔAP | HateClipSeg ΔW-AUC | DeHate ΔAP | DeHate ΔW-AUC |
|---|---|---|---|---|---|---|
| w/o Backbone | +8.3 ± 2.0 [+6.1, +10.1, +8.7] p 0.0060 | +0.1 ± 1.6 [+2.0, -0.6, -1.0] p 0.4757 | +1.4 ± 1.0 [+0.8, +2.6, +1.0] p 0.2213 | -1.8 ± 0.7 [-2.2, -1.0, -2.0] p 0.8667 | +11.0 ± 1.8 [+12.4, +9.0, +11.6] p 0.0003 | +4.8 ± 1.7 [+3.4, +4.4, +6.7] p 0.0003 |
| w/o Frame | +4.6 ± 1.5 [+3.1, +6.2, +4.4] p 0.0097 | -0.0 ± 1.9 [+2.2, -1.0, -1.2] p 0.5031 | +3.9 ± 1.4 [+3.6, +5.5, +2.7] p 0.0038 | +1.0 ± 2.0 [+2.8, +1.3, -1.1] p 0.2434 | +6.6 ± 1.4 [+5.6, +6.1, +8.2] p 0.0002 | +2.2 ± 2.2 [-0.4, +3.7, +3.3] p 0.0064 |
| w/o Interval | +5.4 ± 3.0 [+2.0, +7.5, +6.7] p 0.0059 | +0.7 ± 0.5 [+1.0, +0.1, +1.0] p 0.3386 | +5.1 ± 2.9 [+3.3, +3.5, +8.5] p 0.0001 | +5.5 ± 1.7 [+6.4, +6.6, +3.5] p 0.0015 | +6.1 ± 2.7 [+9.3, +4.4, +4.7] p 0.0003 | +0.7 ± 2.8 [-2.5, +2.7, +1.8] p 0.2957 |
| w/o Video | +8.6 ± 3.5 [+8.7, +12.0, +5.1] p 0.0010 | +8.6 ± 1.2 [+8.6, +7.3, +9.8] p 0.0001 | +2.9 ± 1.4 [+3.0, +4.2, +1.4] p 0.0101 | +6.2 ± 2.0 [+4.5, +5.7, +8.4] p 0.0003 | +10.7 ± 2.0 [+11.7, +8.4, +12.0] p 0.0001 | +4.1 ± 3.9 [-0.0, +7.8, +4.4] p 0.0007 |
| w/o Zero-Infl. | +9.7 ± 3.3 [+9.6, +13.0, +6.4] p 0.0030 | +2.8 ± 2.3 [+5.4, +1.1, +1.9] p 0.1101 | +7.6 ± 1.5 [+7.0, +9.3, +6.4] p 0.0018 | +4.3 ± 0.6 [+4.6, +4.6, +3.6] p 0.0229 | +13.6 ± 2.2 [+15.3, +14.5, +11.1] p 0.0001 | +6.6 ± 1.6 [+5.0, +8.2, +6.8] p 0.0007 |
| w/o Chain | +13.5 ± 2.3 [+10.9, +14.6, +15.1] p 0.0001 | +18.2 ± 0.5 [+18.6, +17.7, +18.2] p 0.0001 | +7.0 ± 2.5 [+6.0, +9.9, +5.1] p 0.0001 | +8.7 ± 0.8 [+7.9, +9.6, +8.5] p 0.0001 | +7.6 ± 1.2 [+6.2, +8.4, +8.2] p 0.0004 | +8.5 ± 2.4 [+5.8, +9.1, +10.5] p 0.0001 |
| Additive Fusion | +11.1 ± 7.8 [+20.1, +6.2, +6.9] p 0.0001 | +4.9 ± 3.5 [+8.1, +1.1, +5.5] p 0.0069 | +4.4 ± 1.9 [+2.2, +5.7, +5.3] p 0.0010 | +5.9 ± 0.8 [+6.7, +5.7, +5.2] p 0.0033 | +7.5 ± 4.4 [+12.2, +3.7, +6.4] p 0.0010 | +2.1 ± 3.0 [-1.3, +3.9, +3.8] p 0.0514 |
| Hard Binary | +7.6 ± 2.2 [+5.6, +9.9, +7.2] p 0.0001 | +4.9 ± 1.7 [+6.3, +5.5, +3.0] p 0.0046 | +3.3 ± 1.3 [+2.0, +4.7, +3.2] p 0.0312 | +6.4 ± 3.0 [+6.6, +9.2, +3.3] p 0.0004 | +8.6 ± 1.9 [+7.7, +7.4, +10.8] p 0.0004 | +4.3 ± 2.3 [+1.8, +4.7, +6.4] p 0.0004 |
| w/o Slope | +4.8 ± 1.9 [+3.2, +4.4, +6.9] p 0.0067 | +3.7 ± 2.2 [+5.6, +1.4, +4.1] p 0.0280 | +3.1 ± 0.7 [+2.8, +3.9, +2.6] p 0.0016 | +4.1 ± 0.3 [+4.4, +3.8, +3.9] p 0.0115 | +7.3 ± 0.7 [+7.7, +6.5, +7.6] p 0.0003 | +0.4 ± 1.9 [-1.8, +1.4, +1.7] p 0.3895 |
| Jointly Learned | +6.2 ± 4.7 [+2.1, +11.3, +5.3] p 0.0006 | +3.1 ± 0.8 [+2.9, +2.3, +3.9] p 0.0344 | +4.7 ± 1.4 [+5.6, +3.0, +5.3] p 0.0002 | +4.6 ± 1.1 [+4.9, +3.4, +5.5] p 0.0112 | +8.9 ± 2.0 [+11.1, +7.2, +8.3] p 0.0007 | +0.2 ± 1.7 [-1.7, +0.5, +1.7] p 0.4499 |
| Labels Only | +7.9 ± 4.6 [+12.6, +7.7, +3.5] p 0.0017 | +6.8 ± 1.4 [+8.2, +5.5, +6.7] p 0.0002 | +5.1 ± 4.1 [+0.4, +6.6, +8.2] p 0.0126 | +2.5 ± 1.7 [+3.8, +0.6, +3.0] p 0.1130 | +10.0 ± 3.1 [+12.9, +10.3, +6.8] p 0.0013 | +7.1 ± 3.7 [+2.9, +9.5, +8.9] p 0.0001 |
| Breadth-First | +4.8 ± 1.6 [+4.7, +6.4, +3.2] p 0.0092 | +0.6 ± 0.8 [+1.5, -0.1, +0.3] p 0.3668 | +6.6 ± 0.6 [+6.7, +5.9, +7.2] p 0.0001 | +5.0 ± 1.5 [+5.3, +6.4, +3.4] p 0.0123 | +3.4 ± 3.2 [+4.8, +5.7, -0.2] p 0.0255 | +1.5 ± 3.6 [-1.9, +5.3, +1.2] p 0.1199 |
| w/o Weight c | +3.0 ± 1.3 [+1.7, +4.4, +2.8] p 0.0690 | -1.1 ± 0.9 [-0.0, -1.8, -1.3] p 0.7233 | +4.8 ± 1.9 [+7.0, +3.6, +3.7] p 0.0001 | +4.0 ± 1.1 [+3.7, +5.2, +3.0] p 0.0164 | +4.0 ± 0.4 [+4.4, +3.5, +4.0] p 0.0093 | +1.9 ± 1.0 [+0.8, +2.8, +2.2] p 0.1030 |
| Node EIG | +2.0 ± 2.1 [-0.0, +4.3, +1.8] p 0.1414 | +3.7 ± 4.7 [+6.2, -1.7, +6.6] p 0.0268 | +0.5 ± 0.9 [-0.4, +1.5, +0.4] p 0.2776 | +0.4 ± 1.3 [-0.9, +1.7, +0.3] p 0.3919 | +2.3 ± 1.6 [+4.1, +0.9, +1.9] p 0.0530 | -1.2 ± 1.4 [-2.6, -1.2, +0.3] p 0.9485 |
| Node EIG [same ckpt] | +3.5 ± 0.7 [+3.0, +4.3, +3.1] p 0.0178 | +0.3 ± 2.3 [+2.8, -1.7, -0.4] p 0.4306 | +1.1 ± 0.4 [+0.7, +1.4, +1.2] p 0.0495 | +0.6 ± 0.8 [-0.4, +0.9, +1.1] p 0.3421 | +2.4 ± 1.8 [+4.5, +1.5, +1.3] p 0.0008 | +0.0 ± 0.6 [+0.5, +0.3, -0.7] p 0.4665 |
| w/o Weight c [same ckpt] | +3.8 ± 0.9 [+2.9, +3.9, +4.6] p 0.0061 | +2.1 ± 2.4 [+4.8, +0.6, +0.8] p 0.0954 | +3.2 ± 0.1 [+3.1, +3.3, +3.1] p 0.0003 | +4.5 ± 0.2 [+4.3, +4.7, +4.5] p 0.0034 | +5.3 ± 1.9 [+6.4, +6.3, +3.1] p 0.0003 | +2.1 ± 2.8 [-0.3, +5.2, +1.5] p 0.0479 |

**Reference = the run each variant was derived from (revision-6 best trial for the 12 retrained arms; revision-7 test-selected checkpoint for w/o Weight c)**

| variant | HateMM ΔAP | HateMM ΔW-AUC | HateClipSeg ΔAP | HateClipSeg ΔW-AUC | DeHate ΔAP | DeHate ΔW-AUC |
|---|---|---|---|---|---|---|
| w/o Backbone | +5.7 ± 0.7 [+5.0, +6.1, +6.1] p 0.0502 | -1.3 ± 2.1 [+0.6, -1.1, -3.5] p 0.7688 | -0.3 ± 0.6 [-0.5, +0.4, -0.7] p 0.4962 | -6.4 ± 1.0 [-7.1, -6.7, -5.3] p 0.9979 | +8.3 ± 3.2 [+6.4, +6.5, +11.9] p 0.0078 | +3.7 ± 2.7 [+5.8, +0.6, +4.7] p 0.0476 |
| w/o Frame | +2.0 ± 0.2 [+2.0, +2.2, +1.8] p 0.1049 | -1.5 ± 2.3 [+0.8, -1.5, -3.8] p 0.9026 | +2.2 ± 1.2 [+2.3, +3.3, +1.0] p 0.0928 | -3.6 ± 1.4 [-2.0, -4.4, -4.3] p 0.9806 | +3.9 ± 4.5 [-0.5, +3.6, +8.5] p 0.0070 | +1.1 ± 1.1 [+2.0, -0.1, +1.3] p 0.1954 |
| w/o Interval | +2.8 ± 1.7 [+0.9, +3.5, +4.2] p 0.0477 | -0.7 ± 0.7 [-0.4, -0.3, -1.6] p 0.7682 | +3.4 ± 3.0 [+2.0, +1.4, +6.8] p 0.0003 | +0.9 ± 0.7 [+1.6, +0.8, +0.3] p 0.1446 | +3.4 ± 1.6 [+3.3, +1.9, +5.1] p 0.0034 | -0.5 ± 0.5 [-0.1, -1.0, -0.2] p 0.7460 |
| w/o Video | +6.1 ± 3.0 [+7.6, +8.0, +2.6] p 0.0029 | +7.1 ± 0.2 [+7.3, +6.8, +7.2] p 0.0001 | +1.1 ± 1.3 [+1.7, +2.1, -0.3] p 0.1237 | +1.6 ± 3.1 [-0.4, -0.0, +5.2] p 0.0807 | +8.0 ± 3.8 [+5.7, +5.9, +12.3] p 0.0005 | +3.0 ± 0.9 [+2.4, +4.0, +2.4] p 0.0012 |
| w/o Zero-Infl. | +7.1 ± 2.9 [+8.5, +9.0, +3.8] p 0.0278 | +1.3 ± 2.4 [+4.1, +0.6, -0.6] p 0.1561 | +5.8 ± 1.3 [+5.7, +7.2, +4.6] p 0.0138 | -0.3 ± 0.8 [-0.2, -1.2, +0.4] p 0.5759 | +10.9 ± 1.4 [+9.3, +12.0, +11.4] p 0.0008 | +5.5 ± 1.6 [+7.4, +4.4, +4.8] p 0.0023 |
| w/o Chain | +11.0 ± 1.4 [+9.8, +10.6, +12.5] p 0.0001 | +16.7 ± 0.9 [+17.2, +17.2, +15.7] p 0.0001 | +5.3 ± 2.3 [+4.7, +7.8, +3.4] p 0.0009 | +4.1 ± 1.1 [+3.1, +3.8, +5.2] p 0.0164 | +4.8 ± 4.3 [+0.1, +5.9, +8.5] p 0.0035 | +7.3 ± 1.7 [+8.2, +5.3, +8.5] p 0.0001 |
| Additive Fusion | +8.5 ± 9.1 [+19.0, +2.2, +4.3] p 0.0005 | +3.4 ± 3.1 [+6.7, +0.6, +2.9] p 0.0027 | +2.7 ± 1.6 [+0.9, +3.6, +3.6] p 0.0282 | +1.3 ± 1.1 [+1.9, -0.0, +1.9] p 0.1164 | +4.7 ± 3.0 [+6.2, +1.2, +6.7] p 0.0027 | +1.0 ± 0.8 [+1.1, +0.1, +1.8] p 0.1157 |
| Hard Binary | +5.0 ± 0.8 [+4.5, +5.9, +4.6] p 0.0003 | +3.4 ± 2.6 [+4.9, +5.0, +0.4] p 0.0031 | +1.6 ± 0.9 [+0.6, +2.5, +1.5] p 0.1558 | +1.8 ± 1.7 [+1.7, +3.5, +0.0] p 0.1448 | +5.9 ± 4.8 [+1.6, +4.9, +11.2] p 0.0118 | +3.2 ± 1.9 [+4.2, +1.0, +4.4] p 0.0030 |
| w/o Slope | +2.3 ± 2.0 [+2.1, +0.4, +4.3] p 0.0974 | +2.2 ± 1.8 [+4.3, +0.9, +1.5] p 0.0378 | +1.4 ± 0.4 [+1.5, +1.7, +0.9] p 0.1387 | -0.5 ± 1.3 [-0.4, -1.9, +0.7] p 0.6688 | +4.5 ± 3.2 [+1.7, +4.0, +7.9] p 0.0059 | -0.7 ± 1.6 [+0.6, -2.4, -0.3] p 0.7597 |
| Jointly Learned | +3.7 ± 3.2 [+1.0, +7.3, +2.8] p 0.0286 | +1.6 ± 0.2 [+1.6, +1.8, +1.4] p 0.0853 | +2.9 ± 1.8 [+4.3, +0.9, +3.6] p 0.0120 | +0.0 ± 2.3 [+0.1, -2.3, +2.3] p 0.4896 | +6.1 ± 2.2 [+5.1, +4.7, +8.6] p 0.0008 | -0.9 ± 2.1 [+0.7, -3.2, -0.3] p 0.8150 |
| Labels Only | +5.4 ± 5.5 [+11.5, +3.7, +0.9] p 0.0514 | +5.4 ± 1.4 [+6.9, +5.0, +4.2] p 0.0003 | +3.3 ± 3.8 [-0.9, +4.4, +6.5] p 0.0948 | -2.2 ± 2.6 [-1.0, -5.2, -0.2] p 0.8450 | +7.2 ± 0.5 [+6.9, +7.8, +7.1] p 0.0126 | +6.0 ± 0.8 [+5.3, +5.8, +6.9] p 0.0003 |
| Breadth-First | +2.2 ± 1.5 [+3.6, +2.4, +0.6] p 0.0651 | -0.9 ± 1.2 [+0.2, -0.6, -2.3] p 0.8233 | +4.9 ± 0.9 [+5.3, +3.8, +5.5] p 0.0002 | +0.4 ± 0.2 [+0.5, +0.6, +0.2] p 0.3468 | +0.7 ± 2.3 [-1.2, +3.2, +0.2] p 0.2706 | +0.4 ± 1.2 [+0.5, +1.6, -0.8] p 0.2984 |
| w/o Weight c | +2.5 ± 0.8 [+3.2, +1.6, +2.8] p 0.0549 | +1.8 ± 0.2 [+2.0, +1.6, +1.8] p 0.0831 | +4.3 ± 2.8 [+7.4, +2.1, +3.3] p 0.0005 | +3.6 ± 1.0 [+4.6, +3.5, +2.7] p 0.0128 | +2.6 ± 1.3 [+1.1, +3.0, +3.5] p 0.0168 | +3.7 ± 1.0 [+4.3, +4.2, +2.5] p 0.0034 |

Variant values recomputed here against the numbers printed in Table 3 (AP / W-AUC, largest absolute difference over the three corpora): w/o Backbone 0.0005; w/o Frame 0.0005; w/o Interval 0.0005; w/o Video 0.0005; w/o Zero-Infl. 0.0004; w/o Chain 0.0005; Additive Fusion 0.0005; Hard Binary 0.0004; w/o Slope 0.0005; Jointly Learned 0.0004; Labels Only 0.0005; Breadth-First 0.0004; w/o Weight c 0.0004; Node EIG 0.0005.

ROC differences and 95% intervals of every cell are in the JSON.

### E5 (3) table: K-scaling curves, AP / ROC / W-AUC (%), official HALT policy (source `runs/20261212_halt_revision/e1_e5/e5_kcurve.json`)

O = the three Table 1 checkpoints (test-selected at K = 8); A = all 60 revision-7 checkpoints; V = per seed the checkpoint with the best validation AP + ROC at K = 8. Mean over checkpoints.

**HateMM** (mean calls actually made on validation, O: 1→1.0, 2→2.0, 4→3.9, 8→7.6, 16→13.9, 32→23.7, Full→49.8)

| set | split | K = 1 | K = 2 | K = 4 | K = 8 | K = 16 | K = 32 | K = Full |
|---|---|---|---|---|---|---|---|---|
| O (3) | val | 72.8 / 89.1 / 79.1 | 73.0 / 89.4 / 80.3 | 68.9 / 87.7 / 80.6 | 67.6 / 87.3 / 79.7 | 67.3 / 86.7 / 79.8 | 67.2 / 85.3 / 78.8 | 63.6 / 83.5 / 76.8 |
| O (3) | test | 68.7 / 85.8 / 76.8 | 69.8 / 87.1 / 76.6 | 69.8 / 87.8 / 79.7 | 72.7 / 89.8 / 79.7 | 72.8 / 89.7 / 79.2 | 71.7 / 89.2 / 79.0 | 68.3 / 87.5 / 78.2 |
| A (60) | val | 75.1 / 89.6 / 77.2 | 75.6 / 90.2 / 78.1 | 73.4 / 89.2 / 78.2 | 70.2 / 88.0 / 77.7 | 68.8 / 86.8 / 76.8 | 67.5 / 85.3 / 76.5 | — |
| A (60) | test | 64.8 / 84.8 / 75.0 | 66.6 / 86.2 / 75.3 | 68.2 / 87.5 / 77.4 | 68.9 / 88.1 / 77.1 | 69.9 / 88.3 / 77.3 | 70.1 / 88.1 / 77.6 | — |
| V (3) | val | 77.6 / 90.5 / 70.0 | 78.3 / 91.2 / 69.9 | 77.8 / 91.2 / 69.7 | 76.8 / 90.7 / 69.6 | 75.0 / 89.6 / 69.8 | 72.3 / 87.8 / 69.5 | — |
| V (3) | test | 62.0 / 83.3 / 70.5 | 63.0 / 84.1 / 70.2 | 63.8 / 85.7 / 71.5 | 64.6 / 86.3 / 70.7 | 65.9 / 86.8 / 72.2 | 67.3 / 86.9 / 72.9 | — |

Validation argmax K (AP, ROC, W-AUC): O: 2, 2, 4; A: 2, 2, 4; V: 2, 4, 1. Validation K = 8 minus validation maximum (AP, ROC, W-AUC, %): O: -5.4, -2.1, -0.9; A: -5.5, -2.2, -0.5; V: -1.4, -0.6, -0.4.

**HateClipSeg** (mean calls actually made on validation, O: 1→1.0, 2→2.0, 4→4.0, 8→8.0, 16→16.0, 32→32.0, Full→99.3)

| set | split | K = 1 | K = 2 | K = 4 | K = 8 | K = 16 | K = 32 | K = Full |
|---|---|---|---|---|---|---|---|---|
| O (3) | val | 60.7 / 67.5 / 56.4 | 62.0 / 69.1 / 56.7 | 63.0 / 70.1 / 57.5 | 66.2 / 73.0 / 61.8 | 68.8 / 75.2 / 65.9 | 71.5 / 77.3 / 71.2 | 73.2 / 77.8 / 72.8 |
| O (3) | test | 67.0 / 66.4 / 60.1 | 68.4 / 68.1 / 60.2 | 69.0 / 68.6 / 59.9 | 70.9 / 70.0 / 60.9 | 72.0 / 71.7 / 63.6 | 72.8 / 72.1 / 65.7 | 72.8 / 69.7 / 65.3 |
| A (60) | val | 59.6 / 66.0 / 55.1 | 61.4 / 68.1 / 55.9 | 63.0 / 69.8 / 57.5 | 66.2 / 72.6 / 60.7 | 68.6 / 74.7 / 64.3 | 72.0 / 77.2 / 69.8 | — |
| A (60) | test | 64.9 / 63.8 / 60.2 | 66.4 / 65.3 / 60.3 | 67.7 / 66.1 / 59.4 | 69.3 / 67.5 / 60.3 | 71.0 / 69.1 / 62.5 | 72.5 / 70.3 / 65.2 | — |
| V (3) | val | 57.4 / 64.7 / 54.1 | 60.7 / 67.6 / 55.7 | 64.7 / 70.7 / 58.4 | 69.7 / 74.3 / 63.0 | 70.5 / 75.9 / 64.4 | 73.3 / 77.9 / 68.9 | — |
| V (3) | test | 63.2 / 62.9 / 61.4 | 65.2 / 65.2 / 61.9 | 68.6 / 67.7 / 60.9 | 70.1 / 67.8 / 62.1 | 71.6 / 69.3 / 62.7 | 73.8 / 70.8 / 65.4 | — |

Validation argmax K (AP, ROC, W-AUC): O: Full, Full, Full; A: 32, 32, 32; V: 32, 32, 32. Validation K = 8 minus validation maximum (AP, ROC, W-AUC, %): O: -7.0, -4.7, -10.9; A: -5.8, -4.6, -9.1; V: -3.6, -3.6, -5.8.

**DeHate** (mean calls actually made on validation, O: 1→1.0, 2→2.0, 4→3.9, 8→7.2, 16→13.0, 32→21.9, Full→41.6)

| set | split | K = 1 | K = 2 | K = 4 | K = 8 | K = 16 | K = 32 | K = Full |
|---|---|---|---|---|---|---|---|---|
| O (3) | val | 15.7 / 72.1 / 68.3 | 17.1 / 74.0 / 68.7 | 18.3 / 75.9 / 69.0 | 18.8 / 77.6 / 69.9 | 19.5 / 78.1 / 72.5 | 18.5 / 77.5 / 74.2 | 17.5 / 76.4 / 75.3 |
| O (3) | test | 26.3 / 74.2 / 65.9 | 28.1 / 75.6 / 66.5 | 29.7 / 77.1 / 67.3 | 30.5 / 78.6 / 69.2 | 29.2 / 79.5 / 71.1 | 27.8 / 79.5 / 72.2 | 27.0 / 79.4 / 73.2 |
| A (60) | val | 16.1 / 71.8 / 68.5 | 17.4 / 74.0 / 68.5 | 18.7 / 75.9 / 68.9 | 19.3 / 77.3 / 69.9 | 19.6 / 77.9 / 71.9 | 18.8 / 77.6 / 73.5 | — |
| A (60) | test | 23.4 / 73.6 / 65.7 | 24.7 / 75.0 / 66.1 | 25.6 / 76.6 / 67.0 | 26.1 / 78.0 / 68.4 | 25.8 / 78.9 / 70.2 | 25.4 / 79.0 / 71.2 | — |
| V (3) | val | 16.8 / 73.3 / 68.5 | 18.4 / 75.5 / 68.0 | 20.1 / 77.3 / 68.5 | 21.1 / 78.5 / 69.7 | 21.3 / 79.0 / 72.4 | 19.9 / 78.1 / 74.4 | — |
| V (3) | test | 24.1 / 75.4 / 65.4 | 25.4 / 76.5 / 66.1 | 25.4 / 77.7 / 67.2 | 26.5 / 79.0 / 68.9 | 25.5 / 79.6 / 70.9 | 25.3 / 79.6 / 71.9 | — |

Validation argmax K (AP, ROC, W-AUC): O: 16, 16, Full; A: 16, 16, 32; V: 16, 16, 32. Validation K = 8 minus validation maximum (AP, ROC, W-AUC, %): O: -0.7, -0.5, -5.5; A: -0.3, -0.6, -3.6; V: -0.3, -0.5, -4.7.

## 6. Where the rows of Table 3 come from (found while locating the per-seed files)

| Table 3 row | per-seed score files | what was changed relative to which model |
|---|---|---|
| Full | `runs/20261130_dynamic_query/scores_O/<corpus>/seed<s>/` | HALT, Reading O checkpoints (revision-7 search, frame-level chain EIG + wave policy) |
| w/o Backbone, w/o Frame, w/o Interval, w/o Video, w/o Zero-Infl., w/o Chain, Additive Fusion, Hard Binary, w/o Slope, Jointly Learned, Labels Only, Breadth-First (12 rows) | `runs/20261101_r6_length_table/arms/<corpus>/seed<s>/<arm>/scores_test_fixed8.jsonl` (arms `noback`, `no_s`, `no_node`, `no_g`, `g_coupled`, `e_independent`, `b_flat`, `hard2`, `no_length`, `f_joint`, `c_label`, `d_bfs`) | retrained variants of the **revision-6** model (no weight c, first level d = 0, node-level EIG, no wave plan). Their own reference is the revision-6 best trial (`runs/20261101_r6_length_table/<corpus>/seed<s>/study_summary.json`): AP / W-AUC 70.2 / 78.3, 69.1 / 56.3, 27.8 / 68.1 — not the 72.7 / 79.7, 70.9 / 60.9, 30.5 / 69.2 of the Full row |
| w/o Weight c | CPU replay of `runs/20261110_prior_weight/search_first_level/<corpus>/seed<s>/trial<k>/model.pth`, revision-7 test-selected trials (HateMM 11 / 16 / 15, HateClipSeg 18 / 18 / 12, DeHate 4 / 4 / 12), c = 1, node-level EIG (`replay/.../*_r7_c1*`); equals the stored `c_ablation` numbers | other checkpoints than Full on 7 of 9 corpus-seed cells, and the ordering rule differs too |
| Node EIG | CPU replay, first level d = 0, node-level EIG, on the "fixed-0" Reading O trials (HateMM 15 / 16 / 1; HateClipSeg and DeHate = the revision-7 trials) (`replay/.../*_node_eig*`); equals `runs/20261130_per_video_depth/summary_<corpus>.json` | other checkpoints than Full on HateMM seeds 234 and 3407 |

Consequence: the difference "Full − row" printed in Table 3 contains, for the 12 retrained rows, the whole revision-6 →
HALT gain (+2.5 / +1.4, +1.8 / +4.6, +2.7 / +1.1 AP / W-AUC) on top of the component's effect. Section 5 gives both
differences. The two rows added here (`[same ckpt]`) change only the named factor on the Full row's own checkpoints.

## 7. Limits

- The by-video bootstrap treats the 3 trained seeds as fixed; seed spread is reported separately. HateClipSeg has 79
  test videos (67 for W-AUC), so its intervals are ±5 to ±7 points and no 2-point lead can reach p < 0.05 there.
- Table 1 checkpoints are test-selected (Reading O); the bootstrap does not correct for that selection.
- Legacy baseline score files are read from `~/Hate-follow-up/...`, outside this repository.
- `runs/20261130_dynamic_query/scores_O` and `scaling_full_tree.json` have no generating script in the repository;
  the replay here reproduces `scores_O` to 1e-6 and the Full-tree test values of `scaling_full_tree.json`
  (68.3 / 87.5 / 78.2, 72.8 / 69.7 / 65.3, 27.0 / 79.4 / 73.2).
- Replays ran on CPU; against the stored GPU replays the K ≤ 32 metrics differ by at most 9e-7 (HateMM), 1.5e-6
  (HateClipSeg), 2.2e-4 (DeHate).
- The DeHate part of `e5_ablation.json` was computed on uoa-lab1 with the same script and rng seed
  (`e5_ablation_dehate_lab1.log`), the other two corpora on uoa-lab2.

## 8. Conclusion and where it goes

Measurement done; no method change. For the paper: (i) Table 1's significance marks cannot be described as a
by-video test — either relabel them as seed-level t-tests or replace them with the bootstrap results (4 of 8 leads
significant); (ii) the positive-only / Oracle-G claim holds on HateMM and DeHate only; (iii) segment mAP supports
HALT against Table 1 rows but long-window dense rows of the appendix are higher on HateMM and HateClipSeg;
(iv) Table 3 needs either matched references or the same-checkpoint rows; (v) the choice K = 8 cannot be motivated
by the validation curve.
