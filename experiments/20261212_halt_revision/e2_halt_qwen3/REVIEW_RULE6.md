# Rule-6 code review, [E2] part 2 (HALT with Qwen3-VL-8B answers)

One independent agent (Claude Fable, general-purpose, read-only), once, 2026-12-12, before any training job was
submitted. It was given the diff of the commit "E2 part 2: HALT with Qwen3-VL-8B answers (extraction out-tag + HF
backend, answer source soft_both_q3, replay follows the search's source, launchers)" and six questions, not a
conclusion. It read the touched files, what they call, and the transformers 5.15.1 sources of the `HateVLM`
environment, and ran `HFBackend.encode` on CPU with the real Qwen3-VL processor and synthetic frames. It ran no model
forward pass, so the Yes / No mass itself is only covered by the `--limit` check inside the extraction job.

**Verdict: PASS.** No bug that changes the observation or the conclusion.

## What it confirmed

1. Hugging Face backend. The first-token distribution is read at the right position (left padding, last position,
   an assert that the last position is never padding; the template ends with the assistant header). The final norm
   is applied inside the text model before `last_hidden_state`, and the model's own forward then applies only
   `lm_head`, so nothing is skipped. Position ids are those of `generate`. Only the pixel tensor is cast to bfloat16.
   The replacement of `<|vision_start|><|video_pad|><|vision_end|>` by the video token is needed: without it
   transformers 5.15.1 nests the start / end tokens; with it the sequence is the transformers 4.57 / vLLM format.
   With `do_resize=False` the pixel values equal manual normalisation and patching to 6e-8; no resize, no
   re-sampling. Time stamps are as intended. In a mixed-size batch every row got its own video's grid, token count
   and time stamps; outputs map back to the right node after the length sort.
2. The vLLM path (default model, no `--out-tag`) is unchanged: output name, frame resize (`min_pixels` default is
   still 56 x 56), inputs to `llm.generate`.
3. `soft_both_q3` is a one-category soft source everywhere (`is_soft`, `configure_source`, `load_answers`,
   `sparse_keys`). The file globs of the two caches cannot match each other. No code in the search / train / replay
   path compares the source with the literal `"soft_both"`.
4. `m2/replay.py` uses the cache the trials were trained with (taken from trial 0's config, asserted equal for every
   trial); unchanged for the Qwen2.5 / M2 runs; still scores with `hc.frame_metrics`.
5. The search configuration equals revision 7 except for the answer source; with `train_calls = val_calls = 0` the
   trainer takes the revision-7 code path; the `--extra-config` keys pass the `known` assertion.
6. `sbatch_extract.sh` cannot leave a silently incomplete or mixed cache (a kill in the middle of a write would give
   an unreadable line and the trainer would stop on it).

## Risks it asked to check in the logs (answers in README.md section 5)

- R1: `budget.json` `n_trials` must be 20 for every corpus and seed (5 if the first trial took more than 1 hour).
- R2: the 7 quantile edges in each trial's `run.log` must be distinct (ties would leave some of the 8 levels empty
  if Qwen3 is more saturated than Qwen2.5).
- R3: the Yes / No check covers the first 2 videos only; the last "unparsed so far" count of the full extraction
  log must be about 0.

## Notes and what was done

- About 10 nodes (7 HateClipSeg, 1 HateMM, 2 DeHate) have a frame index before the node start, which gave a negative
  time stamp. Fixed after the review, before the extraction job started: the relative time is clamped at 0.
- `summarize.py` (trial selection for the table) did not exist at review time and was not reviewed. It only reads
  the replay files and selects by the documented rule; it computes no metric.
- `src/qtl/input_check.py` and some older diagnostics still name `soft_both`; they are not part of this pipeline.
