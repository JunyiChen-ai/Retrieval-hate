# Reviewer additions (2026-12-12): budget-matched dense baseline, input tokens, state-specific length slope

Three additions asked for by reviewers of the HALT paper. Host of every run is written in its log / result file.
Status of each part is in its section; numbers are transcriptions, the source file is named with every table.

- Part A: `../e2_same_vlm_dense/dense.py --uniform 8` (code), runs in `runs/20261212_halt_revision/e2_same_vlm_dense/`.
- Part B: `b_tokens/` (code), `runs/20261212_halt_revision/reviewer_additions/b_tokens/`.
- Part C: `src/qtl/train.py` option `length_slope`, `c_state_slope/` (launcher, table, diagnostic, review),
  `runs/20261212_halt_revision/reviewer_additions/c_state_slope/`.

## Part A. Budget-matched dense baseline with the same VLM ("Uniform 8 windows") -- done

**What was run.** Qwen2.5-VL-7B (HALT's VLM), the dense-prompting script of the existing dense rows (snapshot
`naive_prompt.py`, unchanged; wrapper `../e2_same_vlm_dense/dense.py --uniform 8`), exactly 8 calls per test video:
window i = [i * duration / 8, (i + 1) * duration / 8). Prompt, transcript slice (Whisper words of the window), Yes / No
log-odds read-out, 4 fps raster and evaluation (`../e2_same_vlm_dense/evaluate.py`, unified evaluator) are those of
the fixed-window rows. Frames per call: the script's rule, the 1 fps frames inside the window, at most 8 at uniform
positions (`u8`); second run with at most 4 (`--max-frames 4`, `u8_f4`), HALT's number of frames per call.
Videos shorter than 8 s (dense cohort: HateMM 4, HateClipSeg 0, DeHate 41): still 8 windows, each shorter than 1 s; a
window that contains no 1 fps frame takes the nearest frame (`vllm_common.frames_in`), so neighbouring windows can
show the same frame, and the transcript slice is the window's share of the words. Videos shorter than 64 s (32 s for
f4) have fewer than 8 (4) frames per call, hence the mean frames per call below 8 (4).
Job 2771 (uoa-lab2, 2026-12-12, COMPLETED, all 6 tasks done): `runs/20261212_halt_revision/e2_same_vlm_dense/slurm_e2-dense-u8_2771.out`.

Test, pooled AP / pooled ROC / within-video AUC (x100). Source: `runs/20261212_halt_revision/e2_same_vlm_dense/summary.json`
(per setting and corpus `<setting>/<corpus>/metrics.json`). HALT row: 3-seed mean at K = 8 of
`runs/20261130_dynamic_query/replay/` (reading of part C; `c_state_slope/summarize.py`), mean calls 7.6 / 8.0 / 7.3.

| Setting (Qwen2.5-VL-7B) | calls / video | frames / call | HateMM | HateClipSeg | DeHate |
|---|---|---|---|---|---|
| Uniform 8 windows | 8.0 / 8.0 / 8.0 | 6.58 / 8.00 / 5.91 | 61.0 / 83.8 / 64.0 | 69.3 / 65.6 / 57.0 | 19.5 / 74.6 / 62.7 |
| Uniform 8 windows, <= 4 frames | 8.0 / 8.0 / 8.0 | 3.66 / 4.00 / 3.43 | 61.2 / 83.9 / 63.1 | 69.0 / 65.2 / 58.2 | 18.6 / 73.8 / 63.0 |
| Fixed 4 s | 34.6 / 60.0 / 24.5 | 3.94 / 3.97 / 3.92 | 51.1 / 75.8 / 62.6 | 67.8 / 64.7 / 59.3 | 18.8 / 69.8 / 63.7 |
| Fixed 8 s | 17.5 / 30.2 / 12.5 | 7.77 / 7.88 / 7.69 | 57.3 / 80.3 / 65.5 | 69.3 / 66.7 / 59.8 | 19.8 / 72.3 / 64.3 |
| Fixed 16 s | 9.0 / 15.4 / 6.5 | 7.77 / 7.89 / 7.73 | 62.0 / 83.6 / 68.0 | 69.6 / 66.5 / 58.6 | 20.0 / 74.0 / 61.4 |
| Fixed 32 s | 4.8 / 7.9 / 3.5 | 7.81 / 7.88 / 7.80 | 63.5 / 85.7 / 63.5 | 69.3 / 65.8 / 56.9 | 20.7 / 76.5 / 57.6 |
| Whole video | 1.0 / 1.0 / 1.0 | 7.95 / 8.00 / 7.95 | 62.9 / 86.6 / 50.0 | 67.5 / 63.5 / 50.0 | 18.0 / 76.1 / 50.0 |
| HALT, K = 8 (3-seed mean) | 7.6 / 8.0 / 7.3 | 4 / 4 / 4 | 72.7 / 89.8 / 79.7 | 70.9 / 70.0 / 60.9 | 30.5 / 78.6 / 69.2 |

(calls / video and frames / call: HateMM / HateClipSeg / DeHate.)

**What it shows.** With the same VLM and the same 8 calls per video, uniform windows are below HALT on every corpus
and metric: HateMM AP +11.7, ROC +6.0, within +15.7 for HALT; HateClipSeg +1.6, +4.4, +3.9; DeHate +11.0, +4.0,
+6.5. Giving the baseline HALT's 4 frames per call changes its numbers by at most 0.9 point of AP or ROC, so the
difference is not due to the number of frames. The margin is small on HateClipSeg AP (1.6 point; HALT's seed
standard deviation there is 0.5). Limits of the comparison: the dense rows are zero-shot (no training, one plain
question); HALT trains a backbone and an answer model on the corpus and its number is the per-seed best trial on test
(project protocol), the dense row is a single run. The uniform 8 windows are not better than the fixed 16 s / 32 s
grids of the same model, i.e. this baseline is not a stronger dense setting, only the budget-matched one.

## Part B. Input tokens per test video -- done

**Definition.** Input tokens of a call = length of `input_ids` of the full prompt the model receives (chat template,
system message, transcript, question, one placeholder per merged visual patch), counted with the processor /
tokenizer of Qwen/Qwen2.5-VL-7B-Instruct on the real prompt of every call; visual = the `<|image_pad|>` /
`<|video_pad|>` positions, text = all other positions. No generation; both methods read one first-token distribution,
so there are no output tokens to add. Videos = HALT's test cohort (HateMM 214, HateClipSeg 79, DeHate 1151).
- HALT, K = 8: the nodes the official policy asks (`b_tokens/asked_nodes.py`: official seed-234 checkpoint, tag O,
  `cpolicy.run_batch(order="frame_eig_chain", plan="wave")`, run on uoa-lab3 CPU; its K = 8 test metrics equal the
  official replay file to 1e-6, both stored in `asked_<corpus>.json`). Each call rebuilt as
  `experiments/20260925_query_paradigm/extract_tree_soft.py` builds it: system message with the per-dataset
  definition, the node's 4 frames as one video (at most 360 * 420 pixels per frame), the node transcript; processor of
  the vLLM environment (`vlm`, transformers 4.52.4), every call encoded in full.
- Dense: every call actually made (`units.jsonl` of each setting: window, frames, transcript), prompt and image
  arguments of the snapshot (65536..100352 pixels per image); environment `HateVLM` (transformers 5.15.1). Tokens per
  image measured once per video on a real decoded frame, total = tokenizer length + frames x tokens per image; every
  20th call was also encoded in full by the processor and gave the same count.
Code `b_tokens/count_tokens.py`; sources `runs/20261212_halt_revision/reviewer_additions/b_tokens/tokens_halt.json`,
`tokens_dense.json` (per-video rows in `tokens_*_videos*.jsonl`), run on uoa-lab2 CPU.

**HateMM**

| Method | calls / video | tokens / video (total) | visual | text | tokens / call | visual / call | text / call | frames / call | total vs HALT |
|---|---|---|---|---|---|---|---|---|---|
| HALT, K = 8 | 7.63 | 5113 | 2710 | 2403 | 670 | 355 | 315 | 4.00 | 1.00x |
| Dense 4 s | 34.56 | 18232 | 16221 | 2011 | 528 | 469 | 58 | 3.94 | 3.57x |
| Dense 8 s | 17.55 | 17592 | 16215 | 1377 | 1003 | 924 | 78 | 7.77 | 3.44x |
| Dense 16 s | 9.02 | 9266 | 8338 | 928 | 1027 | 925 | 103 | 7.77 | 1.81x |
| Dense 32 s | 4.76 | 5131 | 4426 | 705 | 1078 | 930 | 148 | 7.81 | 1.00x |
| Dense All | 1.00 | 1454 | 946 | 507 | 1454 | 946 | 507 | 7.95 | 0.28x |
| Uniform 8 windows | 8.00 | 7131 | 6275 | 857 | 891 | 784 | 107 | 6.58 | 1.39x |
| Uniform 8 windows, <= 4 frames | 8.00 | 4297 | 3487 | 810 | 537 | 436 | 101 | 3.66 | 0.84x |

**HateClipSeg**

| Method | calls / video | tokens / video (total) | visual | text | tokens / call | visual / call | text / call | frames / call | total vs HALT |
|---|---|---|---|---|---|---|---|---|---|
| HALT, K = 8 | 8.00 | 5260 | 2863 | 2396 | 657 | 358 | 300 | 4.00 | 1.00x |
| Dense 4 s | 60.00 | 31946 | 28602 | 3344 | 532 | 477 | 56 | 3.97 | 6.07x |
| Dense 8 s | 30.24 | 30821 | 28592 | 2229 | 1019 | 945 | 74 | 7.88 | 5.86x |
| Dense 16 s | 15.38 | 16011 | 14571 | 1441 | 1041 | 947 | 94 | 7.89 | 3.04x |
| Dense 32 s | 7.94 | 8552 | 7506 | 1046 | 1078 | 946 | 132 | 7.88 | 1.63x |
| Dense All | 1.00 | 1641 | 961 | 680 | 1641 | 961 | 680 | 8.00 | 0.31x |
| Uniform 8 windows | 8.00 | 8735 | 7684 | 1051 | 1092 | 961 | 131 | 8.00 | 1.66x |
| Uniform 8 windows, <= 4 frames | 8.00 | 4829 | 3842 | 987 | 604 | 480 | 123 | 4.00 | 0.92x |

**DeHate**

| Method | calls / video | tokens / video (total) | visual | text | tokens / call | visual / call | text / call | frames / call | total vs HALT |
|---|---|---|---|---|---|---|---|---|---|
| HALT, K = 8 | 7.26 | 4982 | 2570 | 2412 | 686 | 354 | 332 | 4.00 | 1.00x |
| Dense 4 s | 24.48 | 12850 | 11435 | 1415 | 525 | 467 | 58 | 3.92 | 2.58x |
| Dense 8 s | 12.49 | 12395 | 11427 | 968 | 992 | 915 | 77 | 7.69 | 2.49x |
| Dense 16 s | 6.47 | 6608 | 5956 | 652 | 1021 | 920 | 101 | 7.73 | 1.33x |
| Dense 32 s | 3.49 | 3731 | 3236 | 496 | 1070 | 928 | 142 | 7.80 | 0.75x |
| Dense All | 1.00 | 1313 | 948 | 365 | 1313 | 948 | 365 | 7.95 | 0.26x |
| Uniform 8 windows | 8.00 | 6333 | 5629 | 704 | 792 | 704 | 88 | 5.91 | 1.27x |
| Uniform 8 windows, <= 4 frames | 8.00 | 3935 | 3271 | 664 | 492 | 409 | 83 | 3.43 | 0.79x |

**What it shows.** HALT at K = 8 reads about 5.0k-5.3k input tokens per video (about 670 per call: 355 visual, 300-330
text, most of the text being the per-dataset definition repeated in every call). That is 2.5x-6.1x fewer than dense
4 s / 8 s, 1.3x-3.0x fewer than dense 16 s and 1.3x-1.7x fewer than uniform 8 windows with the script's 8 frames.
Unfavourable for HALT: dense 32 s reads about the same on HateMM (1.00x) and fewer tokens on DeHate (0.75x; more on
HateClipSeg, 1.63x); the whole-video call reads 0.26x-0.31x of HALT's tokens; uniform 8 windows with 4 frames per call
reads 0.79x-0.92x. HALT's per-call visual input (4 frames as one video, 355 tokens) is smaller than a dense call's
(about 119 tokens per image, up to 8 images), its per-call text is 2x-6x larger. So "8 calls" is not the same input
size across methods; in tokens HALT sits between the dense 32 s and 16 s grids on HateMM and DeHate and below the 32 s
grid on HateClipSeg. Training-time calls of HALT are not in this count (test-time input only).

## Part D. Validation-selected window for the naive dense VLM baselines -- done

**What was run.** For Qwen2.5-VL-7B, Qwen3-VL-8B and InternVL3.5-8B: the fixed-window settings 4 s / 8 s / 16 s / 32 s /
All (with transcript; same snapshot script, prompt, frames as the test rows) on the VALIDATION split of this
repository's fixed cohort (HateMM 109, HateClipSeg 63, DeHate 559 videos; `load_split(corpus, "val")` filtered by
`gt_arrays(corpus, "val")`), `../e2_same_vlm_dense/dense.py --split val`, outputs in `<setting>/<corpus>_val/`,
evaluated by `../e2_same_vlm_dense/evaluate.py` through the same function as the test rows with the evaluator's
`--split val`. Validation inputs: cohort lists, manifests (ffprobe container duration; equal to the test manifests'
durations on 20 test videos per corpus) and Whisper large-v3 rows (copied from the snapshot's
`all_splits_chunks.jsonl`) written by `../e2_same_vlm_dense/make_val_cohort.py` to
`runs/20261212_halt_revision/e2_same_vlm_dense/_val_cohort/`; nothing was missing; 2 HateMM validation videos have no
audio (read as "(no speech)"). Test rows: Qwen2.5-VL-7B from this directory's runs (job 2760); Qwen3-VL-8B and
InternVL3.5-8B from `runs/20261115_hf_baselines/<model>[_[<w>]]/<corpus>/single/metrics.json` (tab:vlm_windows).
Jobs: 2775 (uoa-lab2: Qwen2.5-VL-7B, Qwen3-VL-8B; the 30 inference tasks finished, the job is marked FAILED because the
final evaluation step crashed on a bug of the new validation code in evaluate.py -- fixed, evaluation rerun on CPU,
`evaluate_val_local.log`), 2776 (uoa-lab3: InternVL3.5-8B, COMPLETED; outputs copied back and re-evaluated locally
with identical metrics).
Rule: per model and corpus the window with the highest validation (pooled AP + pooled ROC) / 2. Code
`d_val_window/select.py`; source `runs/20261212_halt_revision/reviewer_additions/d_val_window/selection.json` (file
of every number inside). AP / ROC / within-AUC, x100.

| Model | Corpus | Val-selected window | its val metrics | its TEST metrics | Test-best window | its test metrics | test gap (selected - best) | window picked by val AP / ROC / within |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B | HateMM | 32 s | 60.1 / 81.6 / 56.9 | 63.5 / 85.7 / 63.5 | All | 62.9 / 86.6 / 50.0 | +0.7 / -1.0 / +13.5 | 32 s / 32 s / 4 s |
| Qwen2.5-VL-7B | HateClipSeg | 32 s | 71.4 / 78.9 / 66.1 | 69.3 / 65.8 / 56.9 | 16 s | 69.6 / 66.5 / 58.6 | -0.4 / -0.7 / -1.7 | 8 s / 32 s / 32 s |
| Qwen2.5-VL-7B | DeHate | All | 16.6 / 75.1 / 50.0 | 18.0 / 76.1 / 50.0 | 32 s | 20.7 / 76.5 / 57.6 | -2.8 / -0.4 / -7.6 | 4 s / All / 8 s |
| Qwen3-VL-8B | HateMM | 32 s | 52.9 / 79.7 / 59.2 | 62.3 / 86.3 / 64.2 | 32 s | 62.3 / 86.3 / 64.2 | +0.0 / +0.0 / +0.0 | 32 s / 32 s / 4 s |
| Qwen3-VL-8B | HateClipSeg | 16 s | 68.1 / 75.4 / 63.3 | 70.8 / 68.9 / 62.3 | 16 s | 70.8 / 68.9 / 62.3 | +0.0 / +0.0 / +0.0 | 16 s / 32 s / 16 s |
| Qwen3-VL-8B | DeHate | 32 s | 16.9 / 73.6 / 56.1 | 17.6 / 71.8 / 56.3 | 32 s | 17.6 / 71.8 / 56.3 | +0.0 / +0.0 / +0.0 | 4 s / 32 s / 16 s |
| InternVL3.5-8B | HateMM | All | 65.4 / 81.2 / 50.0 | 64.5 / 86.7 / 50.0 | All | 64.5 / 86.7 / 50.0 | +0.0 / +0.0 / +0.0 | All / 32 s / 16 s |
| InternVL3.5-8B | HateClipSeg | 16 s | 70.7 / 75.3 / 65.8 | 70.2 / 67.1 / 61.2 | 8 s | 70.3 / 67.7 / 61.7 | -0.1 / -0.6 / -0.4 | 16 s / 16 s / 16 s |
| InternVL3.5-8B | DeHate | 32 s | 17.5 / 74.1 / 60.1 | 20.2 / 73.9 / 56.2 | 32 s | 20.2 / 73.9 / 56.2 | +0.0 / +0.0 / +0.0 | All / 32 s / 8 s |

All validation and test rows per window (val | test):

| Model | Corpus | 4 s | 8 s | 16 s | 32 s | All |
|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B | HateMM | 50.3/73.8/62.2; 51.1/75.8/62.6 | 54.4/76.3/58.7; 57.3/80.3/65.5 | 57.2/78.1/61.3; 62.0/83.6/68.0 | 60.1/81.6/56.9; 63.5/85.7/63.5 | 55.0/80.0/50.0; 62.9/86.6/50.0 |
| Qwen2.5-VL-7B | HateClipSeg | 70.1/72.7/62.7; 67.8/64.7/59.3 | 72.3/76.1/65.6; 69.3/66.7/59.8 | 72.2/78.0/65.7; 69.6/66.5/58.6 | 71.4/78.9/66.1; 69.3/65.8/56.9 | 66.2/72.1/50.0; 67.5/63.5/50.0 |
| Qwen2.5-VL-7B | DeHate | 17.5/70.4/63.2; 18.8/69.8/63.7 | 16.8/71.6/64.1; 19.8/72.3/64.3 | 16.7/73.0/62.4; 20.0/74.0/61.4 | 16.6/74.0/58.5; 20.7/76.5/57.6 | 16.6/75.1/50.0; 18.0/76.1/50.0 |
| Qwen3-VL-8B | HateMM | 46.9/72.8/63.0; 51.2/77.2/58.9 | 48.1/74.8/60.2; 55.4/81.1/62.8 | 50.0/77.0/59.4; 58.9/84.1/65.0 | 52.9/79.7/59.2; 62.3/86.3/64.2 | 48.2/74.3/50.0; 59.8/86.4/50.0 |
| Qwen3-VL-8B | HateClipSeg | 64.9/71.6/59.6; 68.7/67.0/59.7 | 67.3/73.8/63.0; 70.4/68.8/61.8 | 68.1/75.4/63.3; 70.8/68.9/62.3 | 67.3/75.7/62.7; 69.5/66.8/58.1 | 64.8/70.1/50.0; 67.1/62.0/50.0 |
| Qwen3-VL-8B | DeHate | 17.5/69.2/58.9; 16.4/66.9/59.6 | 17.0/71.0/58.5; 17.6/69.1/60.1 | 17.1/72.9/59.9; 17.3/70.5/60.8 | 16.9/73.6/56.1; 17.6/71.8/56.3 | 14.4/71.4/50.0; 14.8/69.9/50.0 |
| InternVL3.5-8B | HateMM | 52.9/75.6/62.4; 51.7/76.1/60.5 | 55.8/77.6/62.3; 58.0/80.9/64.7 | 58.5/79.8/63.8; 62.2/84.4/64.9 | 61.5/81.8/56.9; 64.4/86.5/60.9 | 65.4/81.2/50.0; 64.5/86.7/50.0 |
| InternVL3.5-8B | HateClipSeg | 67.0/70.3/60.6; 68.7/66.0/59.9 | 69.2/72.5/62.6; 70.3/67.7/61.7 | 70.7/75.3/65.8; 70.2/67.1/61.2 | 69.9/75.2/63.4; 67.8/64.8/56.4 | 66.6/70.4/50.0; 64.5/60.4/50.0 |
| InternVL3.5-8B | DeHate | 17.4/67.9/57.7; 18.2/67.6/61.1 | 17.4/70.2/60.8; 19.8/70.4/62.7 | 17.1/72.5/60.6; 19.8/72.4/61.4 | 17.5/74.1/60.1; 20.2/73.9/56.2 | 17.8/73.7/50.0; 16.7/72.6/50.0 |

**What it shows.** Validation selects the test-best window in 5 of 9 model x corpus cells. In the other cells the
selected window's test numbers are below the test-best window's by at most 0.4 AP / 1.0 ROC, except Qwen2.5-VL-7B on
DeHate, where validation picks the whole-video call (validation ROC decides) and loses 2.8 AP, 0.4 ROC and 7.6
within-AUC on test against 32 s. On HateMM with Qwen2.5-VL-7B validation picks 32 s where test-best by (AP + ROC) / 2 is
the whole-video call: +0.7 AP, -1.0 ROC, and +13.5 within-AUC (a whole-video call has within-AUC 50 by construction).
The selected window is 16 s, 32 s or All in every cell, never 4 s or 8 s; the single metrics disagree with each other
(validation AP often picks 4 s / 8 s / All, within-AUC picks short windows), so the choice depends on the rule. Reporting
the dense baselines at their validation-selected window instead of the test-best one lowers their test numbers by
0-1.0 point in 8 of 9 cells and by 2.8 AP in one. Deviation: InternVL3.5-8B validation ran on uoa-lab3 (its weights
are not on uoa-lab2; same snapshot, environment versions and cohort files).

## Part C.dehate