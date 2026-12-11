# [M2] step 1 call ledger, [E3] item 1 frame counts, [E4] LeLa check (2026-12-12)

Host: uoa-lab2 (sc474399), CPU only. Read-only ssh to uoa-lab1 / uoa-lab3 for the baseline outputs and extraction
logs. No GPU job, no training, no VLM call, no hashes. Mechanism hypothesis: none (accounting of existing files).

## Commands

```
P=~/miniconda3/envs/HateVideo/bin/python; D=experiments/20261212_halt_revision/m2_ledger_e4
$P $D/halt_ledger.py                      # -> runs/20261212_halt_revision/m2_ledger_e4/{halt_ledger.json,run.log}
(echo "IDS = {corpus: [test ids]}"; cat $D/dense_frames_remote.py) | ssh -o BatchMode=yes uoa-lab3 'python3 -' \
    > runs/20261212_halt_revision/m2_ledger_e4/dense_frames_uoa-lab3.json      # same for uoa-lab1
$P $D/baseline_dump_cohorts.py <scratch>; baseline_{mars_eventvad_q3vl,hf_20261008,local_vera_clara_lavad}.py;
$P $D/baseline_assemble.py                # -> baseline_calls.json (other VLM baselines)
$P $D/break_even.py                       # -> comparison.json, break_even.log
```

`hier_evidence_common.load_fixed_cohort` fails on uoa-lab2 today (feature cache no longer on this disk); the scripts
fall back to the same split / GT files without the feature check. The result is checked against the revision-7
training logs: video counts and the answer counts of the emission fit are identical (below).

## 1. HALT ledger (M2 step 1)

Official HALT = revision-7 checkpoints (`runs/20261110_prior_weight/search_first_level/`, config `answer_source
soft_both`, `answer_model anchored_shared`, `prior_weight loc`) + policy `frame_eig_chain + wave`
(`runs/20261130_dynamic_query/replay/`). Its only VLM answers are `data/vlm_tree/<Corpus>/soft_both_p1*.jsonl`
(Qwen2.5-VL-7B, 4 frames + word-level transcript per node, 1 output token), extracted once for **every node of
length >= 4 s of every video of every split** (the full tree; up to 127 nodes per video on HateClipSeg and DeHate,
up to 2,047 on HateMM).

Which code reads which answers (`src/qtl/`):

| use | code | answers read |
|---|---|---|
| level edges (7 quantiles of P(Yes)) | `data.py:149` `soft_edges`, called in `load_answers` | every node of every training video |
| (a) theta_0, omega | `qtree.py:217` `fit_anchored_shared`, `train.py:256` (`ta`), `:279` | every node of the normal training videos |
| (b) theta_1 | same | the root of every hateful training video |
| (c) training loss | `train.py:246` `train_obs = {v: qdata.observed(answers[v], T)}`; `train.py:409-431` builds `A3` from `train_obs[v]` and takes `lo1` (hateful) / `lo0` (normal) | every node of every training video, every epoch, no sampling. `lo0` is constant in the network (G = 0 puts all nodes in state 0, answer model frozen), so gradient comes only from the hateful videos' nodes |
| (d) c* | `prior_weight.py` `_chunks` -> `qdata.observed(answers[v])`, `fit(mode="loc")`, `train.py:468-469`, after every epoch | every node of every validation video (no labels) |
| (d) checkpoint choice | `train.py:470-474` `ev.run(..., val_budget=8)` | 8 answers per validation video per epoch (a subset of the above) |
| (e) test | `cpolicy.run_batch` (`cpolicy.py:561` reads one cached answer per asked node) | min(8, nodes) per test video |

**Q_i in the current code is not a queried subset: it is the full cached tree.** The single place that decides it is
`train_obs` (`src/qtl/train.py:246`, filtered only by the diagnostic `query_level` at lines 247-255); the per-batch
use is `train.py:409-431` (`ids_g / ans / lens` from `train_obs[v]`, `n_obs` = node count used as the normaliser).
A sparse training set of nodes has to be applied there, and the same node set must be what `ta`
(`train.py:256`, input of `fit_anchored_shared`) and `data.soft_edges` see, otherwise the emission table and the level
edges still need the full tree.

Exact counts (`runs/20261212_halt_revision/m2_ledger_e4/halt_ledger.json`; 0 unanswered nodes in all three corpora):

| | HateMM | HateClipSeg | DeHate |
|---|---|---|---|
| videos train (normal / hateful) | 744 (446 / 298; one hateful video is shorter than 4 s and has no node) | 251 (32 / 219) | 4679 (3195 / 1484) |
| videos val / test | 109 / 214 | 63 / 79 | 559 / 1151 |
| mean nodes per video, train / val / test | 62.6 / 49.8 / 55.8 | 102.3 / 99.3 / 101.6 | 40.4 / 41.6 / 39.8 |
| (a) normal training nodes (theta_0, omega) | 26,649 | 3,292 | 126,719 |
| (b) hateful training roots (theta_1) | 297 | 219 | 1,484 |
| (c) hateful training nodes, sum_i abs(Q_i) (includes the roots) | 19,907 | 22,393 | 62,396 |
| training calls read = (a) + (c) | 46,556 | 25,685 | 189,115 |
| (d) validation nodes (c*) | 5,427 | 6,254 | 23,259 |
| (d) checkpoint choice, per epoch at K = 8 (subset) | 824 | 504 | 4,023 |
| one-off total = train + val | 51,983 | 31,939 | 212,374 |
| one-off per training video | 69.9 | 127.2 | 45.4 |
| (e) test calls at K = 8 (mean per video) | 1,632 (7.626) | 632 (8.000) | 8,361 (7.264) |
| test calls at K = 16 (mean per video) | 14.107 | 16.000 | 13.001 |
| (f) extracted on test (full tree) | 11,943 | 8,029 | 45,834 |
| (f) extracted in all (cache) | 63,963 | 39,968 | 268,990 |
| extracted outside the cohort | 37 (1 video) | 0 | 10,782 |
| strictly needed, lifetime on the test cohort (one-off + K = 8) | 53,615 | 32,571 | 220,735 |

Checks: revision-7 `run.log` (`.../search_first_level/<corpus>/seed234/trial0/run.log`) prints "fitted on 26649 state-0
and 297 state-1 answers" (HateMM), 3292 / 219 (HateClipSeg), 126719 / 1484 (DeHate), and train / val / test 744/109/214,
251/63/79, 4679/559/1151: identical. The 60 replay trials per corpus report test mean calls 7.626 / 8.000 / 7.264 at
K = 8: identical. Mean calls below 8 = videos with fewer than 8 nodes of >= 4 s.

For training and validation the method as coded needs everything that was extracted (needed = extracted). Only on test
is the extraction larger than the need (full tree 55.8 / 101.6 / 39.8 per video against 8).

GPU time of the extraction (RTX 5090, vLLM batched, measured: last progress line "calls, calls/s" of the extraction
logs `runs/20260929_query_paradigm_r5/extract/{hatemm,hateclipseg}_both_0of1_sc474397.log` on uoa-lab1 and
`dehate_both_{0,1}of2_sc474398.log` on uoa-lab3; clock starts after model load and includes frame loading). The logs
do not time splits separately; per-split hours = split calls x the corpus's logged seconds per call.

| | HateMM | HateClipSeg | DeHate |
|---|---|---|---|
| logged calls, calls/s | 63,963 at 24.2 | 39,714 at 23.0 | 137,360 at 21.8 + 131,630 at 22.5 |
| seconds per call | 0.0413 | 0.0435 | 0.0452 |
| GPU-h whole cache | 0.73 | 0.48 | 3.38 |
| GPU-h train / val (one-off) | 0.53 / 0.06 = 0.60 | 0.31 / 0.08 = 0.39 | 2.37 / 0.29 = 2.66 |
| GPU-h test full tree | 0.14 | 0.10 | 0.58 |

Not part of the method but also extracted on the same trees during development (same node counts each):
`answers_qwen7b_mod5`, `answers_words_qwen7b_mod5`, `soft_frames_p1`, `soft_text_p1`, `soft5_both_p5` (HateMM,
HateClipSeg), `ext_both_p3` (val / test) — see `data/vlm_tree/<Corpus>/PROVENANCE.md`.

## 2. Baselines, lifetime (train + test)

Dense rows: `dense_frames_uoa-lab{1,3}.json` (per-window `units.jsonl` of the baseline runs, this repository's test
ids; seconds = sum of the "chunk ... windows ... s" lines of `infer.log`, HF transformers fp32 with ffmpeg decode, run
on 215 / 79 / 1151 videos). Other rows: `baseline_calls.json` (its `source` fields name each file). No dense row and
no label-free row has any training-time call.

Calls per test video (generation calls unless stated), one-off calls, GPU seconds of the test run:

| method | HateMM | HateClipSeg | DeHate | one-off calls |
|---|---|---|---|---|
| Qwen3-VL-8B / InternVL3.5-8B 4 s | 34.56 | 60.00 | 24.48 | 0 |
| 8 s and 8 s no-text | 17.55 | 30.24 | 12.49 | 0 |
| 16 s | 9.02 | 15.38 | 6.47 | 0 |
| 32 s | 4.76 | 7.94 | 3.49 | 0 |
| All | 1.00 | 1.00 | 1.00 | 0 |
| MARS on Qwen3-VL-8B (4 generations per 8 s window; + 1 read-out forward per window) | 70.19 (+17.55) | 120.96 (+30.24) | 49.96 (+12.49) | 0 |
| EventVAD on Qwen3-VL-8B (1 generation per event; + 1 read-out) | 20.56 (+20.56) | 36.65 (+36.65) | 13.98 (+13.98) | 0 |
| EventVAD original (VideoLLaMA2.1) | 25.08 | no cell | 16.86 | 0 |
| VideoMind (1 grounder + <= 5 verifier forwards) | 5.977 | 6.00 | 5.977 | 0 |
| PRISM (embedding forwards, no generation) | 240.2 | 443.6 | 185.1 | 11 text generations, once |
| LAVAD-AV (per 1 fps centre: 1 BLIP-2 caption + 2 Llama-2 prompts) | 136.18 centres = 272.4 LLM prompts | no cell | 95.96 centres = 191.9 | 0 |
| CLARA (Qwen3-VL-8B rationale, 2 generations per video, all splits) | 2.0 | 2.0 | 2.0 | 1,702 / 628 / 10,696 (train + val) |
| VERA (InternVL2-8B, one 10 s window per second) | - | - | 96.30 | 2,004 (prompt-bank selection on val) |
| SAGE, CMHKF | 0 | 0 | 0 | 0 |
| **HALT, K = 8** | **7.626** | **8.000** | **7.264** | **51,983 / 31,939 / 212,374** |

GPU seconds of the dense test runs (Qwen3-VL-8B / InternVL3.5-8B): 4 s 612 / 970 (HateMM), 399 / 631 (HateClipSeg),
2530 / 3920 (DeHate); 8 s 537 / 926, 358 / 606, 2267 / 3695; 16 s 324 / 517, 217 / 338, 1482 / 2197; 32 s 222 / 319,
147 / 209, 1090 / 1465; All 131 / 142, 88 / 91, 789 / 853. Other baselines: see `baseline_calls.json` `gpu_s` (MARS
3860 + 756 s HateMM, 2593 + 496 s HateClipSeg, 14992 + 3069 s DeHate; CLARA rationales 6455 s for 1066 HateMM videos,
3024 s for 394 HateClipSeg videos, 75837 s for 6499 DeHate videos; VERA whole job 16.76 h). These times are not on one
engine (HALT: vLLM batched, 1 token; dense: HF fp32; MARS: 2048-token generations) and are not comparable per call.

Lifetime on the test cohort and break-even (`comparison.json`, `break_even.log`). Break-even N* = smallest number of
deployed videos at which HALT's total (one-off + m N) is below the baseline's (one-off_b + d N); "never" = the baseline
uses fewer calls per video than HALT. In brackets: the same with frames sent to the VLM instead of calls (HALT 4 per
call, dense 7.7-8.0, 4 s rows 3.9).

| baseline | HateMM N* | HateClipSeg N* | DeHate N* |
|---|---|---|---|
| dense 4 s | 1,930 (1,966) | 615 (620) | 12,333 (12,674) |
| dense 8 s | 5,240 (1,967) | 1,437 (620) | 40,646 (12,687) |
| dense 16 s | 37,331 (5,257) | 4,328 (1,430) | never (40,481) |
| dense 32 s | never (31,096) | never (4,187) | never (never) |
| dense All | never | never | never |
| MARS on Qwen3-VL-8B (generations only) | 831 | 283 | 4,975 |
| EventVAD on Qwen3-VL-8B (generations only) | 4,019 | 1,115 | 31,637 |
| LAVAD-AV (Llama prompts) | 197 | - | 1,151 |
| VERA | - | - | 2,363 |
| PRISM (embedding forwards) | 224 | 74 | 1,195 |
| CLARA, VideoMind | never | never | never |

On the test cohorts themselves HALT's lifetime calls are 7.3 / 6.9 / 7.8 times the dense 4 s row, 14.3 / 13.6 / 15.4
times the 8 s row, 3.6 / 3.4 / 3.8 times MARS, 25 / 41 / 17 times CLARA.

What this means for M2: the one-off cost is 45-127 calls per training video, 6 to 16 times the 8 inference calls. A 4x
cut of the one-off cost moves the 8 s break-even to about 1,310 / 360 / 10,162 videos; "<= 8 calls per training and
validation video" would give one-off 6,518 / 2,512 / 38,047 calls (min(8, nodes) per video) and 8 s break-even 658 / 113 / 7,282 videos.

### Discrepancies with numbers now in the paper

- `paper/scripts/plot_efficiency.py:33-52` (Fig. 3) literals have no backing file. Counted on this repository's test
  cohorts: HateClipSeg MARS 120.96 (paper 121.7) and EventVAD 36.65 (paper 35.57) — the paper values are the other
  project's 118-video split; DeHate VERA 96.30 (paper 84.1, no quantity found that gives 84.1); HateMM LAVAD 136.0 is
  1 fps centres, each costing 1 caption + 2 LLM prompts; MARS and EventVAD exclude their read-out forwards.
- Fig. 3 plots "Qwen3-VL" / "InternVL3.5" at the 4 s setting (most calls, lowest AP) with 35.0 / 60.4 / 25.0 calls;
  counted 34.56 / 60.00 / 24.48. `tab:vlm_windows` calls (34.5, 17.5, 9.0, 4.8, ...) agree with the counts.
- The method text says the training loss runs over queried nodes Q_i of positive videos; the code uses every cached
  node of every training video (normal videos' term has no gradient), and the level edges also use all training nodes.

## 3. Frame counts of the dense rows (E3 item 1)

Code (other project, commit 16104f5 on uoa-lab3, the commit of Slurm 2356; identical lines on uoa-lab1):
`~/Hate-follow-up/experiments/20261113_lf_baselines/naive_prompt.py:62-64` (`WINDOW = 8.0`, `FPS = 1.0`,
`MAX_FRAMES = 8`), `:107-111` (`--window 0` = one window over the whole video), `:226`
(`files = Q.uniform(Q.frames_in(frames, t1, t2), MAX_FRAMES)`), `:227` (`"n_frames": len(files)` written per call);
`vllm_common.py:82-88` (`frames_in`: the 1 fps frames with t1 <= t < t2), `:91-96` (`uniform`: all frames if <= k, else
k at `linspace` positions); `src/video_inputs.py:64-66` (`fixed_windows`); `src/mllm_judge.py:19-20` (Qwen3-VL frame
size 65,536-100,352 pixels; InternVL3.5 one 448 tile per frame). Both models get the same frames (identical
histograms).

Recorded `n_frames` per call on the test cohorts (`dense_frames_uoa-lab3.json`):

| setting | rule | HateMM mean (share at the cap) | HateClipSeg | DeHate |
|---|---|---|---|---|
| 4 s | all 1 fps frames of the window, <= 4 | 3.94 (7208 / 7396 calls have 4) | 3.97 (4678 / 4740) | 3.92 (27181 / 28182) |
| 8 s, 8 s no-text | <= 8 | 7.77 (3554 / 3755 have 8) | 7.88 (2319 / 2389) | 7.69 (13303 / 14375) |
| 16 s | 8 uniform of 16 | 7.77 (1830 / 1930) | 7.89 (1180 / 1215) | 7.73 (6963 / 7452) |
| 32 s | 8 uniform of 32 | 7.81 (975 / 1019) | 7.88 (608 / 627) | 7.80 (3808 / 4013) |
| All | 8 uniform over the whole video | 7.95 (210 / 214) | 8.00 (79 / 79) | 7.95 (1118 / 1151) |

Calls below the cap are the last window of a video (or videos shorter than 8 s). So 32 s and All use **8 frames, not
4**: one frame per 4 s at 32 s, and one per 12-30 s for whole videos (mean test length 136 s HateMM, 238 s
HateClipSeg, 96 s DeHate). The reviewer's premise (4 frames) does not hold, but the frame density does fall with the
window, so the high-frame control of E3 item 2 (32 s with 16 / 32 frames, All with 16 / 32) is still required; it
needs a `MAX_FRAMES` argument in `naive_prompt.py` (now a module constant). HALT's own calls use 4 frames per node at
every node length (`qtree.F_FRAMES`, `extract_tree_soft.py`).

## 4. LeLa (E4)

Paper: Sun, Yang, Jiao, Fu, "Towards Training-free Multimodal Hate Localisation with Large Language Models",
arXiv:2602.09637 v1 (2026-02-10; only version; no venue; 13 pages, no appendix). Read 2026-12-12 from
https://arxiv.org/abs/2602.09637 and https://arxiv.org/html/2602.09637v1 through a web-fetch tool (quotes relayed by
the tool, PDF not read byte-for-byte).

- **Code / weights: not released.** No code URL or release statement in the abstract page, HTML or PDF links. GitHub
  repository search for "LELA hate localisation" and for the title: 0 results. The group's organisation
  https://github.com/mmilabuk has three repositories (`mmi-lab-website`, `CMFusion`, `multihateloc`), none for LELA
  (`multihateloc` holds only an MIT LICENSE file). No licence applies. Not checked: authors' personal pages, Papers
  with Code (CatalyzeX returned 403).
- **Pipeline**: per frame, captions from BLIP-2 (image), EasyOCR, Whisper (speech), LP-MusicCaps (music), PDVC (video);
  each non-speech caption is concatenated with the speech caption and summarised by the LLM; a three-stage prompt
  (role / definition, rationale, 0-1 score) scores each modality; frame score = max over modalities; threshold 0.5.
  The LLM sees text only. "All experiments utilize GPT-4o Mini as the backbone LLM." No checkpoint names or sizes.
- **Replaceable LLM**: yes in principle; the paper's own backbone table (HateMM ROC / PR): GPT-4o Mini 72.64 / 67.56,
  Gemini 70.28 / 68.98, DeepSeek-R1-7B 64.73 / 60.58, Qwen2.5-7B 62.14 / 57.29, LLaMA-2 7B 60.97 / 54.23.
- **Supervision / inputs**: training-free, zero-shot prompts; threshold 0.5 is the best of five values in its Table 5
  (split not stated). Inputs: frames, clips, audio, transcript, OCR.
- **Output**: per-frame score in [0, 1]. Datasets: HateMM and MultiHateClip-English only (no HateClipSeg, no DeHate).
  Protocol "following LAVAD"; fps, split, test size and GT construction not stated. Reported HateMM: PR-AUC .7264 /
  ROC-AUC .6756 in Table 1 but ROC 72.64 / PR 67.56 in Table 3 (columns swapped between tables, so which is which is
  ambiguous); LAVAD in its Table 1: .578 / .616.
- **Not specified in the paper**: frame sampling rate, segment length for PDVC / LP-MusicCaps, number of LLM calls per
  frame, full prompts (two excerpts only), temperature, cost, runtime.
- **API cost (ESTIMATED)**: GPT-4o Mini list price $0.15 / 1M input, $0.60 / 1M output tokens
  (https://developers.openai.com/api/docs/pricing, 2026-12-12). Our test sets have 29,269 + 18,839 + 110,839 =
  158,947 seconds. Assuming 1 fps, 4 modalities x 2-3 LLM calls per frame (8-12), about 600 input and 150 output tokens
  per call: 1.27-1.91 M calls, about $230-$340 (half with the batch tier). Every assumption here is ours, not the
  paper's. Money is not the obstacle.

**Verdict: not reproducible.** No code, no prompts, no sampling rate, no checkpoint names; the reported numbers come
from a closed API model on an unstated split and are internally inconsistent. A run on our data would be our own
re-implementation of the paper's description, not a reproduction; sending the transcripts and captions of the three
corpora to a commercial API is in addition a data-handling decision for the user. Closest existing row with the same
structure (frame captions -> LLM score per frame, training-free): LAVAD-AV (HateMM .501 / .731 / .517, DeHate
.123 / .608 / .498).

If a re-implementation is nevertheless wanted (label it "LELA-style, our implementation, local LLM"; nothing run):
1. Captions per 1 fps frame: BLIP-2 (HateMM and DeHate captions exist in `data/captions/blip2_1fps/`; HateClipSeg
   about 18.8 k test frames to caption), EasyOCR per frame, Whisper words (exist), LP-MusicCaps per 10 s audio chunk,
   PDVC dense video captions (needs its TSP feature extractor; about 2 GPU-h in all, ESTIMATED).
2. LLM stage with a local text model (Qwen3-8B via vLLM; the paper's Qwen2.5-7B row is the nearest published
   reference): per frame 4 summaries + 4 rationale-and-score calls = 8 calls, 1.27 M calls on the three test sets;
   with about 150 generated tokens per call at 15-25 calls/s batched: 14-24 GPU-h on one RTX 5090 (ESTIMATED).
   At one frame per 2 s, half of that.
3. Raster to the 1 fps grid (max over modalities), evaluate with `scripts/reproduction_baselines/eval_baseline_scores.py`.
Expected VLM / LLM calls per test video: about 8 x seconds = 1,094 (HateMM), 1,910 (HateClipSeg), 770 (DeHate),
i.e. 100-240 times HALT's 8.

## Outputs

`runs/20261212_halt_revision/m2_ledger_e4/`: `halt_ledger.json`, `run.log`, `dense_frames_uoa-lab1.json`,
`dense_frames_uoa-lab3.json`, `baseline_calls.json`, `comparison.json`, `break_even.log`.
