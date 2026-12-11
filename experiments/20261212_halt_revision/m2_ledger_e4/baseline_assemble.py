"""Assemble runs/20261212_halt_revision/m2_ledger_e4/baseline_calls.json from the three counter outputs
(<scratch>/mars_ev.json, hf.json, local.json; see the other baseline_*.py) plus GPU-time figures transcribed from
logs (each with its source line). Usage: python baseline_assemble.py <scratch_dir>. No hashes."""
import json, sys
from pathlib import Path
S = Path(sys.argv[1])
ROOT = Path(__file__).resolve().parents[3]
me, hf, lo = (json.load(open(S / f)) for f in ("mars_ev.json", "hf.json", "local.json"))
L1 = "uoa-lab1:~/Hate-follow-up/"
C = ("hatemm", "hateclipseg", "dehate")
T = {}


def put(method, corpus, **kw):
    T.setdefault(corpus, {})[method] = kw


def ts(a, b):  # seconds between two HH:MM:SS on the same or next day
    f = lambda x: sum(int(p) * m for p, m in zip(x.split(":"), (3600, 60, 1)))
    return (f(b) - f(a)) % 86400


LOGT = {  # infer.log first line -> DONE line; readout.log DONE line seconds; whole run (HateMM: 215 videos)
    "mars/hatemm": (ts("09:14:30", "10:18:50"), 756, "Slurm 2245 (sc474399)"),
    "mars/dehate": (ts("09:14:28", "13:24:20"), 3069, "Slurm 2244 (sc474397), job elapsed 05:01:08"),
    "mars/hateclipseg": (ts("15:50:53", "16:34:06"), 496, "part of Slurm 2334 (sc474398)"),
    "eventvad_q3vl/hatemm": (ts("14:16:21", "14:54:34"), 1138, "Slurm 2260 (sc474399)"),
    "eventvad_q3vl/dehate": (ts("14:16:19", "16:39:38"), 4261, "Slurm 2259 (sc474397), job elapsed 03:34:27"),
    "eventvad_q3vl/hateclipseg": (ts("00:45:19", "01:12:39"), 747, "part of Slurm 2344 (sc474397), job elapsed 03:20:58 incl. segmentation of 56 videos (161.0 min)"),
}
for c in C:
    for m, label in (("mars", "MARS on Qwen3-VL-8B"), ("eventvad_q3vl", "EventVAD on Qwen3-VL-8B")):
        r = me["%s/%s" % (m, c)]
        inf, ro, job = LOGT["%s/%s" % (m, c)]
        seg = hf["eventvad_segmentation/" + c] if m == "eventvad_q3vl" else None
        put(label, c, model="Qwen/Qwen3-VL-8B-Instruct (vLLM generation bf16, greedy, max 2048 new tokens; read-out = one HF forward, fp32 output layer)",
            test_videos=r["cohort_videos_found"], units=r["units"], units_per_video=round(r["units_per_video"], 3),
            generation_calls=r["generation_calls"], generation_per_video=round(r["generation_per_video"], 3),
            readout_forwards=r["readout_forwards"], readout_per_video=round(r["readout_per_video"], 3),
            all_vlm_passes_per_video=round(r["all_passes_per_video"], 3),
            mean_frames_per_call=round(r["mean_frames_per_call"], 3), frames_hist=r["frames_per_call_hist"],
            finish_reasons=r["finish_reasons"],
            aux_non_vlm=(None if seg is None else {
                "clip_vitb16_frame_passes": seg["clip_frame_passes"], "raft_pair_passes": seg["raft_pair_passes"],
                "clip_passes_per_video": round(seg["clip_passes_per_video"], 1),
                "segmentation_wall_s_sum_test_videos": round(seg["wall_s_sum"]), "source": seg["files"]}),
            training_calls=0,
            gpu_s={"generation_whole_run": inf, "readout_whole_run": ro, "sum_chunk_seconds": r["logs"]["infer.log"]["sum_chunk_seconds"],
                   "videos_in_run": r["file_videos_all"], "job": job,
                   "source": "infer.log first line to 'DONE infer' line; readout.log 'DONE readout ... in N s'"},
            source=L1 + r["dir"].split("Hate-follow-up/")[1] + "/{%s,readout.jsonl,infer.log,readout.log}" % r["unit_file"])

for c in ("hatemm", "dehate"):
    r = hf["eventvad_av_videollama2/" + c]; seg = hf["eventvad_segmentation/" + c]
    put("EventVAD original (VideoLLaMA2.1-7B-16F, transcript variant)", c, model="VideoLLaMA2.1-7B-16F, greedy, max 2048 new tokens; rule-B extraction call max 8 new tokens; 16 frames per event",
        test_videos=r["videos_found"], generation_calls_events=r["generation_calls_events"],
        extraction_calls_rule_B=r["extraction_calls_rule_B"], calls_total=r["calls_total"],
        calls_per_video=round(r["calls_per_video"], 3), events_per_video=round(r["events_per_video"], 3),
        predictions_calls_field_sum=r["predictions_calls_field_sum"],
        aux_non_vlm={"clip_vitb16_frame_passes": seg["clip_frame_passes"], "raft_pair_passes": seg["raft_pair_passes"],
                     "clip_passes_per_video": round(seg["clip_passes_per_video"], 1)},
        training_calls=0,
        gpu_s={"scoring_wall_s_sum_test_videos": round(r["score_wall_s_sum"]), "segmentation_wall_s_sum_test_videos": round(seg["wall_s_sum"]),
               "source": "per-video wall_s in event_scores.jsonl (lab-server Slurm 349 / 351) and eventvad/<DS>/events.jsonl (Slurm 289 / 296)"},
        source=L1 + "runs/20261008_baselines/eventvad_av/%s/event_scores.jsonl" % {"hatemm": "HateMM", "dehate": "DeHate"}[c])

for c in C:
    r = hf["videomind_av/" + c]
    put("VideoMind (transcript variant)", c, model="yeliudev/VideoMind-7B (Qwen2-VL-7B + LoRA roles); grounder = generation, max 256 new tokens, <= 150 frames at 1 fps; verifier = one scoring forward (Yes/No logits), <= 64 frames at 2 fps",
        test_videos=r["videos_found"], grounder_generations=r["grounder_generations"], verifier_forwards=r["verifier_forwards"],
        calls_total=r["calls_total"], calls_per_video=round(r["calls_per_video"], 3), verifier_hist=r["verifier_hist"],
        training_calls=0, gpu_s={"wall_s_sum_test_videos": round(r["wall_s_sum"]), "source": "per-video wall_s in raw.jsonl"},
        source=L1 + r["file"].split("Hate-follow-up/")[1])
    r = hf["prism_av/" + c]
    put("PRISM (transcript variant)", c, model="Qwen/Qwen3-VL-Embedding-2B, one embedding forward per window (7 sampled frames, every 16th native frame, stride 1; the embedder repeats them to 64 frames) + <= 128 subtitle tokens",
        test_videos=r["videos_found"], window_embedding_forwards=r["window_embedding_forwards"], per_video=round(r["per_video"], 3),
        videos_zero_windows=r["videos_zero_windows"], text_embedding_forwards_per_corpus=r["text_embedding_forwards_per_score_run"],
        one_off_calls={"description_generation_Qwen3-VL-8B": 11, "note": "10 class prompts + 1 normal prompt, greedy, max 1500 new tokens, text only, once for all corpora (make_descriptions.py:89-99)"},
        gpu_s={"wall_s_sum_test_videos": round(r["wall_s_sum"]), "hosts_by_video_path_prefix": r["hosts_by_video_path_prefix"],
               "source": "per-video wall_s in extract_meta.jsonl (/data/jehc223 = uoa-campus3 H200, /home/jehc223 = uoa-lab3 RTX 5090)"},
        source=L1 + r["file"].split("Hate-follow-up/")[1])

lv = lo["lavad_visual/hatemm"]; la = hf["lavad/hatemm"]; ld = hf["lavad/dehate"]
put("LAVAD-AV", "hatemm", model="BLIP-2 opt-6.7b-coco (1 caption per 1 fps frame) + Llama-2-13b-chat NF4 (text only; summary + score per 1 fps centre, max_seq_len 512) + ImageBind-Huge",
    test_videos=214, centres=la["av_score"]["entries"], centres_per_video=round(la["av_score"]["entries"] / 214, 3),
    blip2_caption_passes=lv["blip2_captions"]["entries"], llm_summary_prompts=lv["summary"]["entries"],
    llm_av_score_prompts=la["av_score"]["entries"], llm_visual_score_prompts_not_used_by_av_row=lv["score"]["entries"],
    llm_prompts_per_video_summary_plus_av_score=round((lv["summary"]["entries"] + la["av_score"]["entries"]) / 214, 3),
    imagebind={"vision_per_frame_clean": lv["clean"]["entries"], "video_per_centre_refine": lv["refined"]["entries"], "text_index": "deduplicated captions and summaries, not counted"},
    cache_note="identical prompts are served from a cache: AV scoring 215 videos 29243 prompts = 26895 generations + 2348 cache hits (prompt_stats_HateMM.json); visual chain cache split exists only for the 4-corpus campaign run",
    training_calls=0,
    gpu_s={"av_scoring_215_videos": round(56.2 * 60), "av_source": L1 + "runs/20261008_baselines/lavad_av/prompt_stats_HateMM.json wall_min 56.2 (Slurm 369, sc474399, elapsed 00:56:23)",
           "visual_chain": "not separable: August campaign ran 4 corpora in one chain, 8.3 h productive GPU time for 643 videos / 67,647 centres (Retrieval-hate archive/idea-stage/REPRO_CAMPAIGN_RESULTS.md section K run record)",
           "visual_chain_ESTIMATED_s": round(8.3 * 3600 * 29243 / 67647), "formula": "8.3 h * 29243 / 67647 centres"},
    source="uoa-lab2:~/Retrieval-hate/data/lavad/{clean,summary,score,refined}/HateMM, data/captions/blip2_1fps/HateMM; " + L1 + "runs/20261008_baselines/lavad_av/work/score/HateMM")
put("LAVAD-AV", "dehate", model="as HateMM",
    test_videos=1151, centres=ld["av_score"]["entries"], centres_per_video=round(ld["av_score"]["entries"] / 1151, 3),
    blip2_caption_passes=ld["visual_clean"]["entries"], llm_summary_prompts=ld["visual_summary"]["entries"],
    llm_av_score_prompts=ld["av_score"]["entries"], llm_visual_score_prompts_not_used_by_av_row=ld["visual_score"]["entries"],
    llm_prompts_per_video_summary_plus_av_score=round((ld["visual_summary"]["entries"] + ld["av_score"]["entries"]) / 1151, 3),
    llm_generations_after_cache={"summary": 86569, "visual_score": 65859, "av_score": 104741,
                                 "source": "slurm_24603.out lines '[done] summarize[summary] ... calls=110449 gen=86569', '[done] score[verbatim] ... gen=65859'; prompt_stats_DeHate.json gen 104741"},
    imagebind={"vision_per_frame_clean": ld["visual_clean"]["entries"], "video_per_centre_refine": ld["visual_refined"]["entries"]},
    training_calls=0,
    gpu_s={"host": "uoa-campus2 A100-80GB", "caption": round(91.2 * 60), "clean": round(97.8 * 60), "summarize": round(1160.1 * 60),
           "visual_score_not_used_by_av_row": round(197.5 * 60), "refine": round(400.1 * 60), "av_score": round(298.3 * 60),
           "source": L1 + "runs/20261008_baselines/lavad/slurm_24603.out '[done] ... wall=' lines; lavad_av/prompt_stats_DeHate.json wall_min (Slurm 24651)"},
    source=L1 + "runs/20261008_baselines/lavad/work/{clean,summary,score,refined}/DeHate, lavad_av/work/score/DeHate")

cl = {"hatemm": hf["clara/hatemm"]["main"], "hateclipseg": hf["clara/hateclipseg"]["main"]}
for c in ("hatemm", "hateclipseg"):
    r = cl[c]; n_test = len(json.load(open(S / "baseline_cohort_ids.json"))[c]["test"])
    put("CLARA", c, model="Qwen/Qwen3-VL-8B-Instruct rationale: 2 generations per video (step A description, step B decision), 20 frames each, temperature 0.2, top-p 0.9, max 2048 new tokens; the test-window classifier itself calls no VLM",
        rationale_files=r["files"], files_by_this_repo_split=r["by_this_repo_split"], files_with_error_no_call=r["error_files"],
        calls_with_output_by_this_repo_split=r["calls_with_output"],
        test_calls=r["calls_with_output"]["test"], test_calls_per_video=round(r["calls_with_output"]["test"] / n_test, 3),
        training_calls_train_plus_val=r["calls_with_output"]["train"] + r["calls_with_output"]["val"],
        aux_non_vlm="Whisper large-v3 encoder, ViT, BERT, PaddleOCR per clip / window (not counted)",
        source=L1 + r["dir"].split("Hate-follow-up/")[1])
T["hatemm"]["CLARA"]["gpu_s"] = {"rationale_1066_videos": 6455, "source": L1 + "runs/20261008_baselines/clara/slurm_clara-win8_324.out line 'DONE rationale: 1066 written, 6455s'",
                                 "test_share_ESTIMATED_s": round(6455 * 214 / 1066), "formula": "6455 * 214 / 1066"}
T["hateclipseg"]["CLARA"]["gpu_s"] = {"rationale_394_videos": 3024, "source": L1 + "runs/20261008_baselines/clara/slurm_clara-win8_324.out line 'DONE rationale: 394 written, 3024s' (2026-10-08; reused unchanged by the 2026-11-15 rerun, Slurm 2333 = embed + train only, 00:09:45)",
                                      "test_share_ESTIMATED_s": round(3024 * 79 / 394), "formula": "3024 * 79 / 394"}
T["hateclipseg"]["CLARA"]["note"] = "trained on this repository's split (251 / 63); rationales exist for all 394 videos (1 video in neither split)"
r = lo["clara/dehate"]
put("CLARA", "dehate", model="as HateMM", rationale_files=r["files"], files_by_their_split_used_for_training=r["by_their_split_used_for_training"],
    files_by_this_repo_split=r["by_this_repo_split"], files_with_error_no_call=r["error_files"],
    calls_with_output_by_their_split=r["calls_with_output_by_their_split"],
    test_calls=r["calls_with_output_by_their_split"]["test"], test_calls_per_video=2.0,
    training_calls_train_plus_val=r["calls_with_output_by_their_split"]["train"] + r["calls_with_output_by_their_split"]["val"],
    gpu_s={"rationale_6499_videos_three_jobs": ts("19:40:52", "05:41:39") + ts("05:41:49", "06:30:39") + ts("06:30:52", "16:45:12"),
           "source": "uoa-lab2:~/Hate-follow-up/runs/20261008_baselines/clara/DeHate/rationale/run.log (Slurm 318: 896 videos, 328: 1138, 329: 4465 in 36833 s); includes requests lost to vLLM preemption and to the two job cancellations",
           "test_share_ESTIMATED_formula": "total * 1151 / 6499"},
    source="uoa-lab2:~/Hate-follow-up/data/clara_rationale/DeHate/Qwen")
T["dehate"]["CLARA"]["gpu_s"]["test_share_ESTIMATED_s"] = round(T["dehate"]["CLARA"]["gpu_s"]["rationale_6499_videos_three_jobs"] * 1151 / 6499)

v = lo["vera/dehate"]
put("VERA", "dehate", model="OpenGVLab/InternVL2-8B generation, 8 frames per 10 s window, one window per second, greedy, max 256 new tokens",
    test_videos=v["test_videos"], test_generation_calls=v["test_generation_calls"], per_video=round(v["per_video"], 3),
    one_off_calls={"prompt_bank_selection": v["selection_calls_total"], "videos": 668, "banks": 3,
                   "note": "one whole-video call (8 frames) per validation video per bank; video labels only; no verbalized-learning / prompt-optimisation run was done (released UCF and XD banks + one hand-written hate bank)"},
    gpu_s={"job_2425_first_leg_node_fail": ts("00:51:08", "07:01:30"), "job_2425_second_leg": ts("14:40:16", "01:15:38"),
           "source": "sacct -D -j 2425 -n -o JobID,Elapsed,State,NodeList,Start,End on uoa-lab2; whole-job elapsed (selection + test + postprocess + evaluation), no per-stage time in the log"},
    source="uoa-lab2:~/Retrieval-hate/runs/20261118_dehate_vera_cmhkf/vera/{final/raw/<vid>.json,selection/val_*.jsonl}")
for c in C:
    put("SAGE", c, model="no VLM / LLM (XLM-R, MFCC, VideoMAE-base)", vlm_calls=0)
put("CMHKF", "dehate", model="no VLM / LLM (CLIP + VGGish features, CLIP text prompts)", vlm_calls=0)

claims = {"hatemm": {"VideoMind": 5.98, "EventVAD": 20.56, "MARS": 70.1, "LAVAD": 136.0},
          "hateclipseg": {"VideoMind": 6.00, "EventVAD": 35.57, "MARS": 121.7},
          "dehate": {"VideoMind": 5.98, "MARS": 50.0, "VERA": 84.1}}
mine = {"hatemm": {"VideoMind": T["hatemm"]["VideoMind (transcript variant)"]["calls_per_video"],
                   "EventVAD": T["hatemm"]["EventVAD on Qwen3-VL-8B"]["generation_per_video"],
                   "MARS": T["hatemm"]["MARS on Qwen3-VL-8B"]["generation_per_video"],
                   "LAVAD": T["hatemm"]["LAVAD-AV"]["centres_per_video"]},
        "hateclipseg": {"VideoMind": T["hateclipseg"]["VideoMind (transcript variant)"]["calls_per_video"],
                        "EventVAD": T["hateclipseg"]["EventVAD on Qwen3-VL-8B"]["generation_per_video"],
                        "MARS": T["hateclipseg"]["MARS on Qwen3-VL-8B"]["generation_per_video"]},
        "dehate": {"VideoMind": T["dehate"]["VideoMind (transcript variant)"]["calls_per_video"],
                   "MARS": T["dehate"]["MARS on Qwen3-VL-8B"]["generation_per_video"], "VERA": T["dehate"]["VERA"]["per_video"]}}
out = {"date": "2026-12-12", "host": "uoa-lab2 (counting scripts run here and, read-only over ssh, on uoa-lab1)",
       "scripts": "experiments/20261212_halt_revision/m2_ledger_e4/baseline_*.py",
       "cohorts": "this repository's test cohorts, 214 / 79 / 1151 (hate_common.data splits restricted to videos with GT; load_fixed_cohort itself fails on uoa-lab2 because the feature cache is gone)",
       "claimed_vs_counted_mean_calls_per_test_video": {c: {k: {"claimed": claims[c][k], "counted": mine[c][k]} for k in claims[c]} for c in claims},
       "claimed_source": "paper/scripts/plot_fig3_row.py:26-31 and plot_efficiency.py:33-52 (literals)",
       "table": T, "raw": {"mars_eventvad_q3vl": me, "hf_20261008": hf, "local": lo}}
p = ROOT / "runs/20261212_halt_revision/m2_ledger_e4/baseline_calls.json"
p.write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out["claimed_vs_counted_mean_calls_per_test_video"]))
for c in C:
    for m, r in T[c].items():
        print(c, "|", m, "|", json.dumps({k: v for k, v in r.items() if k not in ("model", "source", "frames_hist", "finish_reasons")})[:900])
