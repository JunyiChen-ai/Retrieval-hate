# [E6] Measured wall-clock latency per video: HALT (K = 8) vs dense fixed-window prompting

Checklist item [E6] of `research-wiki/REVISION_CHECKLIST.md`. Run 2026-12-12 19:35 to 2026-12-13 05:05 on uoa-lab1
(sc474397, one RTX 5090, Slurm job 2770, 8 CPU cores). Code: repository main of 2026-12-12 ("E6 latency: ..." commits).

## 1. What was run

- **Videos** (lists in `runs/20261212_halt_revision/e6_latency/videos_<corpus>.json`): HateMM 50 and DeHate 50 test
  videos, drawn with `numpy.random.default_rng(20261212)` from the sorted test ids; HateClipSeg all 79 test videos.
- **HALT** = revision 7, official seed-234 checkpoint (Reading O of `m1/stage_a.py select_trials`), K = 8,
  `cpolicy.run_batch(order="frame_eig_chain", plan="wave", prior_weight=...)`, one video at a time.
  - `halt_policy.py` times the non-VLM parts (5 repetitions per video, median) and writes the asked nodes.
  - `vlm_timing.py` then really executes these calls on the GPU, one at a time in the asking order. The question order
    is replayed from the cached answers, so the path is the official one. The re-computed answers agree with the
    cache: mean |P(yes) difference| .005 / .006 / .006, same side of 0.5 in 99.2% / 99.8% / 99.1% of calls.
  - HALT's VLM is Qwen2.5-VL-7B. The same prompts were also run on Qwen3-VL-8B for timing only.
- **Dense** = the settings of `e2_same_vlm_dense` (snapshot `naive_prompt.py`, imported unchanged for windows, frame
  choice, transcript and prompt): 4 / 8 / 16 / 32 s windows, 1 fps frames of the window, at most 8 per call (4 at 4 s),
  window transcript, Yes / No log-odds; Qwen2.5-VL-7B and Qwen3-VL-8B. A video's windows are run in chunks of B,
  B = 1, 2, 4, ... until a chunk runs out of GPU memory or B covers every video's windows.
- **One inference stack for every row: Hugging Face transformers** 4.57.6, torch 2.7.1+cu128, bf16 weights, sdpa
  attention, one forward pass per call (`use_cache=False`), fp32 Yes / No read-out at the last position.
  Reason: vLLM on uoa-lab1 is 0.9.2 with transformers 4.52, which cannot load Qwen3-VL; env `HateVideo` is the only
  environment there that runs both models. It is also the library of the dense rows of the paper. HALT's cached
  answers were produced with vLLM; here its calls go through the transformers input path that
  `extract_tree_soft.py` already has (`HFBackend.encode`).
- **Wave plan:** `plan="wave"` does not issue several questions together. Every question is chosen after the
  posterior has been updated with the previous answer (`cpolicy.run_batch` recomputes `ctree.marginals` at every
  step); "wave" only restricts the candidates to nodes not nested with an asked node. HALT is therefore serial only.

## 2. Commands

```
# uoa-lab1, repository root
sbatch experiments/20261212_halt_revision/e6_latency/launch/e6_lab1.sbatch
#   = halt_policy.py --corpus <c>  (3 corpora), vlm_timing.py --model qwen25, vlm_timing.py --model qwen3, make_tables.py
python experiments/20261212_halt_revision/e6_latency/make_tables.py      # CPU, rebuilds tables.md / summary.json
```
Every stage skips result files that exist. Before the job, the code was checked on the CPU only
(`halt_policy.py --check 2 --device cpu`, `vlm_timing.py --check [--check-forward]`); no GPU trial run was made.

## 3. Results

Source of every number: `runs/20261212_halt_revision/e6_latency/tables.md` and `summary.json` (built by
`make_tables.py` from `plan_<corpus>.json`, `<model>/halt_<corpus>.json`, `<model>/dense_<corpus>_w<W>_b<B>.json`).
Means over videos. Full per-batch-size table (Table 3) is in `tables.md`.

### Table 1. HALT components (Qwen2.5-VL-7B), mean per video

| corpus | videos | mean length (s) | calls | cached-feature read (ms) | backbone forward + prior (ms) | inside-outside + question selection, 8 steps (ms) | VLM calls, serial (s) | frame read + resize / processor / forward (s) | s per call | total (s) | VLM share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| HateMM | 50 | 133 | 7.74 | 2.1 | 2.8 | 88.3 | 0.75 | 0.10 / 0.02 / 0.63 | 0.097 | 0.84 | 88.9% |
| HateClipSeg | 79 | 238 | 8.00 | 3.5 | 3.8 | 107.4 | 0.76 | 0.09 / 0.03 / 0.63 | 0.095 | 0.87 | 86.8% |
| DeHate | 50 | 90 | 7.00 | 1.5 | 2.5 | 71.5 | 1.09 | 0.14 / 0.34 / 0.61 | 0.156 | 1.17 | 93.5% |

- Backbone forward + prior is 3-4 ms. Inside-outside + question selection is 70-110 ms for the 8 steps (about 10 ms
  per step, float64 on the GPU), i.e. about 10% of the total, not a few ms. The VLM calls are 87-94%.
- Calls are below 8 where a video has fewer than 8 queryable nodes (7 HateMM and 17 DeHate videos).
- HALT's prompts on Qwen3-VL-8B (timing only): VLM calls 0.92 / 1.20 / 1.00 s, total 1.02 / 1.31 / 1.08 s.
- The DeHate processor time (0.34 s) is inflated by CPU load from other processes, see section 4.

### Table 2. Calls vs sequential latency vs batched latency (as measured), mean s per video

"vs HALT" = ratio to HALT with Qwen2.5-VL-7B on the same corpus. Largest B "all" = B covers every window of every video.

| corpus | method | VLM | calls / video | sequential, B = 1 | batched at largest B | largest B | fastest B: s | sequential vs HALT | fastest batched vs HALT |
|---|---|---|---|---|---|---|---|---|---|
| HateMM | HALT, K = 8 | Qwen2.5-VL-7B | 7.74 | 0.84 | not batchable | - | - | 1.00x | - |
| HateMM | dense 4 s | Qwen2.5-VL-7B | 33.6 | 3.16 | 2.82 | 64 (out of memory at 128) | 4: 2.56 | 3.76x | 3.05x |
| HateMM | dense 8 s | Qwen2.5-VL-7B | 17.1 | 2.67 | 2.79 | 32 (out of memory at 64) | 2: 2.58 | 3.17x | 3.07x |
| HateMM | dense 16 s | Qwen2.5-VL-7B | 8.8 | 1.35 | 1.49 | 64 (all) | 2: 1.34 | 1.61x | 1.59x |
| HateMM | dense 32 s | Qwen2.5-VL-7B | 4.7 | 0.75 | 0.80 | 32 (all) | 2: 0.74 | 0.90x | 0.88x |
| HateMM | dense 4 s | Qwen3-VL-8B | 33.6 | 2.41 | 2.05 | 64 (out of memory at 128) | 4: 1.92 | 2.87x | 2.29x |
| HateMM | dense 8 s | Qwen3-VL-8B | 17.1 | 2.08 | 2.08 | 64 (out of memory at 128) | 2: 1.92 | 2.48x | 2.29x |
| HateMM | dense 16 s | Qwen3-VL-8B | 8.8 | 1.10 | 2.36 * | 64 (all) | 4: 1.03 | 1.30x | 1.22x |
| HateMM | dense 32 s | Qwen3-VL-8B | 4.7 | 1.45 * | 1.31 * | 32 (all) | 8: 1.22 * | 1.72x * | 1.45x * |
| HateClipSeg | HALT, K = 8 | Qwen2.5-VL-7B | 8.00 | 0.87 | not batchable | - | - | 1.00x | - |
| HateClipSeg | dense 4 s | Qwen2.5-VL-7B | 60.0 | 5.51 | 5.04 | 128 (all) | 4: 4.57 | 6.32x | 5.24x |
| HateClipSeg | dense 8 s | Qwen2.5-VL-7B | 30.2 | 4.53 | 9.17 * | 64 (all) | 2: 4.51 | 5.20x | 5.17x |
| HateClipSeg | dense 16 s | Qwen2.5-VL-7B | 15.4 | 5.21 * | 4.80 * | 32 (all) | 16: 4.76 * | 5.97x * | 5.46x * |
| HateClipSeg | dense 32 s | Qwen2.5-VL-7B | 7.9 | 2.68 * | 2.49 * | 16 (all) | 4: 2.49 * | 3.07x * | 2.85x * |
| HateClipSeg | dense 4 s | Qwen3-VL-8B | 60.0 | 11.22 * | 7.91 * | 128 (all) | 16: 7.88 * | 12.86x * | 9.04x * |
| HateClipSeg | dense 8 s | Qwen3-VL-8B | 30.2 | 9.28 * | 7.53 * | 64 (all) | 32: 7.53 * | 10.64x * | 8.63x * |
| HateClipSeg | dense 16 s | Qwen3-VL-8B | 15.4 | 4.68 * | 4.03 * | 32 (all) | 2: 3.75 * | 5.37x * | 4.30x * |
| HateClipSeg | dense 32 s | Qwen3-VL-8B | 7.9 | 2.43 * | 2.13 * | 16 (all) | 16: 2.13 * | 2.78x * | 2.44x * |
| DeHate | HALT, K = 8 | Qwen2.5-VL-7B | 7.00 | 1.17 * | not batchable | - | - | 1.00x | - |
| DeHate | dense 4 s | Qwen2.5-VL-7B | 22.8 | 4.76 * | 3.16 * | 128 (all) | 64: 1.90 | 4.08x * | 1.63x * |
| DeHate | dense 8 s | Qwen2.5-VL-7B | 11.6 | 3.39 * | 3.43 * | 64 (all) | 2: 3.32 * | 2.91x * | 2.85x * |
| DeHate | dense 16 s | Qwen2.5-VL-7B | 6.1 | 1.98 * | 1.68 * | 32 (all) | 32: 1.68 * | 1.69x * | 1.44x * |
| DeHate | dense 32 s | Qwen2.5-VL-7B | 3.3 | 1.00 * | 1.01 * | 16 (all) | 2: 0.98 * | 0.86x * | 0.84x * |
| DeHate | dense 4 s | Qwen3-VL-8B | 22.8 | 3.01 * | 1.38 | 128 (all) | 64: 1.37 | 2.58x * | 1.18x * |
| DeHate | dense 8 s | Qwen3-VL-8B | 11.6 | 1.43 | 2.96 * | 64 (all) | 2: 1.32 | 1.22x * | 1.13x * |
| DeHate | dense 16 s | Qwen3-VL-8B | 6.1 | 1.83 * | 1.60 * | 32 (all) | 4: 1.60 * | 1.57x * | 1.37x * |
| DeHate | dense 32 s | Qwen3-VL-8B | 3.3 | 1.01 * | 0.91 * | 16 (all) | 8: 0.91 * | 0.87x * | 0.78x * |

\* the CPU-side processor time of this entry (or of the HALT reference of its ratio) was inflated by other processes
on the node (section 4). Use Table 2b for these rows.

### Table 2b. The same comparison without the CPU-side processor time, mean s per video

Left out on both sides: chat template, image resize / normalise, tokeniser. Kept: frame read, GPU forward and
read-out, and for HALT the feature read, backbone, inside-outside and question selection.

| corpus | method | VLM | calls / video | sequential (s) | fastest batched: B, s | sequential vs HALT | fastest batched vs HALT | processor ms / frame at B = 1 |
|---|---|---|---|---|---|---|---|---|
| HateMM | HALT, K = 8 | Qwen2.5-VL-7B | 7.74 | 0.82 | not batchable | 1.00x | - | 0.7 |
| HateMM | dense 4 s | Qwen2.5-VL-7B | 33.6 | 2.92 | 4, 2.35 | 3.57x | 2.88x | 1.8 |
| HateMM | dense 8 s | Qwen2.5-VL-7B | 17.1 | 2.45 | 2, 2.35 | 2.99x | 2.87x | 1.7 |
| HateMM | dense 16 s | Qwen2.5-VL-7B | 8.8 | 1.25 | 2, 1.24 | 1.53x | 1.51x | 1.5 |
| HateMM | dense 32 s | Qwen2.5-VL-7B | 4.7 | 0.69 | 2, 0.68 | 0.84x | 0.83x | 1.7 |
| HateMM | dense 4 s | Qwen3-VL-8B | 33.6 | 2.18 | 8, 1.70 | 2.66x | 2.07x | 1.8 |
| HateMM | dense 8 s | Qwen3-VL-8B | 17.1 | 1.87 | 4, 1.72 | 2.28x | 2.10x | 1.6 |
| HateMM | dense 16 s | Qwen3-VL-8B | 8.8 | 0.98 | 4, 0.91 | 1.20x | 1.11x | 1.7 |
| HateMM | dense 32 s | Qwen3-VL-8B | 4.7 | 0.57 | 4, 0.52 | 0.69x | 0.63x | 24.2 |
| HateClipSeg | HALT, K = 8 | Qwen2.5-VL-7B | 8.00 | 0.84 | not batchable | 1.00x | - | 1.0 |
| HateClipSeg | dense 4 s | Qwen2.5-VL-7B | 60.0 | 5.15 | 4, 4.18 | 6.12x | 4.97x | 1.5 |
| HateClipSeg | dense 8 s | Qwen2.5-VL-7B | 30.2 | 4.24 | 2, 4.18 | 5.03x | 4.97x | 1.2 |
| HateClipSeg | dense 16 s | Qwen2.5-VL-7B | 15.4 | 2.30 | 2, 2.27 | 2.73x | 2.69x | 24.0 |
| HateClipSeg | dense 32 s | Qwen2.5-VL-7B | 7.9 | 1.18 | 2, 1.16 | 1.40x | 1.38x | 24.1 |
| HateClipSeg | dense 4 s | Qwen3-VL-8B | 60.0 | 4.31 | 16, 3.07 | 5.12x | 3.65x | 29.0 |
| HateClipSeg | dense 8 s | Qwen3-VL-8B | 30.2 | 3.55 | 8, 3.04 | 4.22x | 3.61x | 24.1 |
| HateClipSeg | dense 16 s | Qwen3-VL-8B | 15.4 | 1.80 | 8, 1.60 | 2.13x | 1.89x | 23.8 |
| HateClipSeg | dense 32 s | Qwen3-VL-8B | 7.9 | 0.94 | 4, 0.85 | 1.11x | 1.01x | 23.9 |
| DeHate | HALT, K = 8 | Qwen2.5-VL-7B | 7.00 | 0.83 | not batchable | 1.00x | - | 12.1 |
| DeHate | dense 4 s | Qwen2.5-VL-7B | 22.8 | 2.17 | 4, 1.60 | 2.61x | 1.93x | 29.0 |
| DeHate | dense 8 s | Qwen2.5-VL-7B | 11.6 | 1.63 | 2, 1.58 | 1.97x | 1.91x | 19.6 |
| DeHate | dense 16 s | Qwen2.5-VL-7B | 6.1 | 0.87 | 2, 0.85 | 1.05x | 1.03x | 23.7 |
| DeHate | dense 32 s | Qwen2.5-VL-7B | 3.3 | 0.48 | 2, 0.47 | 0.58x | 0.57x | 20.3 |
| DeHate | dense 4 s | Qwen3-VL-8B | 22.8 | 1.52 | 8, 1.16 | 1.84x | 1.41x | 16.6 |
| DeHate | dense 8 s | Qwen3-VL-8B | 11.6 | 1.28 | 4, 1.17 | 1.54x | 1.42x | 1.7 |
| DeHate | dense 16 s | Qwen3-VL-8B | 6.1 | 0.71 | 4, 0.64 | 0.85x | 0.77x | 24.1 |
| DeHate | dense 32 s | Qwen3-VL-8B | 3.3 | 0.40 | 4, 0.37 | 0.48x | 0.44x | 23.8 |

### What the numbers say

- HALT with K = 8 takes about 0.8-0.9 s per video on one RTX 5090 (1.17 s measured on DeHate under CPU load).
- Same VLM (Qwen2.5-VL-7B), without processor time: dense 4 s and 8 s windows cost 2.0-6.1x HALT sequentially and
  1.9-5.0x at their fastest batch size; dense 16 s costs 1.0-2.7x; dense 32 s is cheaper than HALT on HateMM and DeHate
  (0.57-0.84x) and 1.4x on HateClipSeg, because short videos give fewer than 8 windows of 32 s.
- Batching dense calls gave at most about 25-30% lower latency in this stack (4 s windows, B = 4-16) and nothing for
  8 s windows and longer. A single call of about 1000 input tokens already fills the GPU, so the forward time follows
  the total number of tokens, not the number of calls. B = 32-128 was never faster than B = 2-16.
- Largest batch that ran: on HateMM (videos with up to 158 windows of 4 s) 64 windows of 4 s for both models, 32
  (Qwen2.5-VL-7B) or 64 (Qwen3-VL-8B) windows of 8 s; the next doubling ran out of the 32 GB. In every other setting
  the largest video (at most 81 windows) fitted in one batch.

## 4. What is and is not in the numbers; caveats

- **Not included for any method:** model load (Qwen2.5-VL-7B 14 s, Qwen3-VL-8B 19 s, `<model>/load.json`), decoding the
  video file into 1 fps JPEG frames (both methods read cached frames from `data/frames_1fps`), speech recognition
  (both methods read cached Whisper transcripts).
- **Not included for HALT: extraction of the backbone inputs.** The I3D five-crop, VGGish and BERT features are
  precomputed caches; only reading them is timed (1.5-3.5 ms). Their extraction was not timed here. Existing logs of
  the DeHate extraction (`runs/20260926_dehate_external/prep/{i3d,vggish,bert}.log`, uoa-lab2 RTX 5090, 6689 videos of
  96 s mean length): I3D five-crop 12,477 s = about 1.9 s per video (measured while CLIP, ViT and VGGish extraction
  shared the GPU, so an upper figure), VGGish 475 s = 0.07 s per video, BERT 40 s = 0.006 s per video. With these, a
  deployment that extracts the features at test time adds roughly 2 s per video to HALT, more than its 8 VLM calls;
  dense prompting needs none of these features. Whisper large-v3 ran at 11.4x real time
  (`asr_shard1of3_sc474397.log`), about 8 s per 96-s video, and is needed by both methods. HALT's word-level
  alignment (`data/ASR_words`) has no recorded throughput.
- **CPU contention.** The node's CPU was shared with other processes not under Slurm control (load average 1.3 at
  the start of the Qwen2.5-VL-7B part, 8-12 later). The processor step (CPU) cost 1.2-1.8 ms per frame in the undisturbed
  settings and 17-29 ms per frame in the disturbed ones; GPU forward times were stable. Table 2 is as measured;
  Table 2b removes the processor time on both sides. Undisturbed, the processor adds about 0.2-0.4 s per video to
  dense 4 s / 8 s and about 0.02-0.03 s to HALT, so Table 2b slightly favours dense.
- **Components were timed in two processes.** HALT's total = non-VLM parts (`halt_policy.py`) + VLM calls
  (`vlm_timing.py`) of the same video; the policy is not interleaved with live calls.
- **Stack differences from the runs that produced the accuracy numbers.** HALT's cached answers came from vLLM 0.9.2;
  the dense rows of E2 ran with transformers 5.15.1 / torch 2.11 on uoa-lab2. Here everything runs on transformers
  4.57.6 / torch 2.7.1. Input sizes were checked to be the same (dense: 120 visual tokens per frame for
  Qwen2.5-VL-7B, 91 for Qwen3-VL-8B; HALT: 360 visual tokens per call). vLLM was not measured; a serving engine
  with continuous batching may batch dense calls better than padded transformers batches.
- **Dense frames** are read from the cached 1 fps JPEGs (height 480) instead of the snapshot's ffmpeg output (longer
  side 640); the model input size is the same.
- **Batched vs single answers** differ by up to 0.6 (Qwen2.5-VL-7B) and 2.2 (Qwen3-VL-8B) in log-odds (bf16, left
  padding); Table 3 of `tables.md` lists the maximum per setting.
- Qwen3-VL-8B weights were copied from the local machine to
  `runs/20261212_halt_revision/e6_latency/_hf_home` on uoa-lab1 (the hub cache there held only the tokenizer).
