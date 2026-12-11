"""[M2] step 1: lifetime comparison and break-even of HALT against the VLM baselines. CPU; reads the three JSONs of
this directory's other scripts (halt_ledger.json, dense_frames_uoa-lab*.json, baseline_calls.json), writes
comparison.json and prints the tables. No hashes.

Lifetime calls after N deployed test videos: HALT = one_off + m * N with one_off = all training + validation answers the
code reads (halt_ledger.py) and m = mean test calls at K = 8; a baseline = one_off_b + d * N. Break-even
N* = (one_off - one_off_b) / (d - m), defined only for d > m. Per-video means are those of the corpus's test cohort.
The frame-weighted variant counts frames sent to the VLM instead of calls (HALT 4 per call, qtree.F_FRAMES).
"""
import json, math, socket, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "runs/20261212_halt_revision/m2_ledger_e4"
H = json.load(open(OUT / "halt_ledger.json"))
B = json.load(open(OUT / "baseline_calls.json"))["table"]
DS = {"HateMM": "hatemm", "HateClipSeg": "hateclipseg", "DeHate": "dehate"}
SET = {"vlm__w4": "Qwen3-VL-8B 4 s", "vlm": "Qwen3-VL-8B 8 s", "vlm__w16": "Qwen3-VL-8B 16 s",
       "vlm__w32": "Qwen3-VL-8B 32 s", "vlm__wall": "Qwen3-VL-8B All", "vlm__notext": "Qwen3-VL-8B 8 s no-text",
       "vlm_internvl__w4": "InternVL3.5-8B 4 s", "vlm_internvl": "InternVL3.5-8B 8 s",
       "vlm_internvl__w16": "InternVL3.5-8B 16 s", "vlm_internvl__w32": "InternVL3.5-8B 32 s",
       "vlm_internvl__wall": "InternVL3.5-8B All", "vlm_internvl__notext": "InternVL3.5-8B 8 s no-text"}
# rows of baseline_calls.json whose entries have method-specific keys: (name, one-off calls, calls per test video,
# frames per call or None). CLARA one-off = rationale generations on train + val; VERA one-off = prompt-bank selection
# on validation; LAVAD = Llama-2 prompts (summary + AV score per 1 fps centre; the BLIP-2 caption per centre is extra);
# VideoMind = 1 grounder generation + verifier forwards; PRISM = embedding forwards (no generation).
EXTRA = {"hatemm": [("CLARA (Qwen3-VL-8B rationales, 2 per video)", 1702, 2.0, None),
                    ("VideoMind", 0, 5.977, None), ("LAVAD-AV (Llama-2 prompts)", 0, 272.36, None),
                    ("EventVAD original (VideoLLaMA2.1)", 0, 25.08, 16), ("PRISM (embedding forwards)", 0, 240.2, None)],
         "hateclipseg": [("CLARA (Qwen3-VL-8B rationales, 2 per video)", 628, 2.0, None), ("VideoMind", 0, 6.0, None),
                         ("PRISM (embedding forwards)", 0, 443.6, None)],
         "dehate": [("CLARA (Qwen3-VL-8B rationales, 2 per video)", 10696, 2.0, None), ("VideoMind", 0, 5.977, None),
                    ("LAVAD-AV (Llama-2 prompts)", 0, 191.92, None), ("EventVAD original (VideoLLaMA2.1)", 0, 16.86, 16),
                    ("VERA (InternVL2-8B, 10 s window per second)", 2004, 96.30, 8),
                    ("PRISM (embedding forwards)", 0, 185.1, None)]}
dense = {c: {} for c in H}
for h in ("uoa-lab1", "uoa-lab3"):
    for r in json.load(open(OUT / ("dense_frames_%s.json" % h)))["rows"]:
        c = DS[r["dataset"]]
        if r["arm"] in SET and r["test_videos_found"] == r["test_videos_expected"]:
            dense[c][SET[r["arm"]]] = r
res = {}
lines = ["host %s | %s | break_even.py" % (socket.gethostname(), time.strftime("%Y-%m-%d %H:%M:%S %z"))]
for c in H:
    L = H[c]["ledger"]
    n_test = L["videos_train_val_test"][2]
    one_off, m = L["needed_one_off_train_plus_val"], L["e_test_mean_calls_K8"]
    spc = L["gpu"]["seconds_per_call"]
    rows = []
    for name in SET.values():
        r = dense[c][name]
        il = r["infer_log"]
        rows.append({"method": name, "one_off": 0, "per_video": r["mean_calls_per_video"],
                     "frames_per_call": r["mean_frames_per_call"], "test_calls": r["calls"],
                     "gpu_s_per_call": il["seconds_per_call"], "gpu_s_test_run": il["seconds"],
                     "gpu_run_videos": il["videos"], "source": r["file"]})
    for name, t in B[c].items():
        gen = t.get("generation_per_video")
        allp = t.get("all_vlm_passes_per_video")
        if gen is None and allp is None:
            continue
        rows.append({"method": name, "one_off": t.get("training_calls") or 0, "per_video": gen if gen is not None else allp,
                     "per_video_all_passes": allp, "frames_per_call": t.get("mean_frames_per_call"),
                     "source": t.get("source")})
    for name, o, d, f in EXTRA[c]:
        rows.append({"method": name, "one_off": o, "per_video": d, "frames_per_call": f,
                     "source": "baseline_calls.json (raw counts; transcribed in EXTRA)"})
    for r in rows:
        d = r["per_video"]
        r["lifetime_at_test_cohort"] = r["one_off"] + d * n_test
        r["halt_over_baseline_at_test_cohort"] = (one_off + m * n_test) / max(r["lifetime_at_test_cohort"], 1e-9)
        r["break_even_videos"] = math.ceil((one_off - r["one_off"]) / (d - m)) if d > m else None
        f = r.get("frames_per_call")
        r["break_even_videos_frames"] = (math.ceil((4 * one_off - f * r["one_off"]) / (f * d - 4 * m))
                                         if f and f * d > 4 * m else None)
    res[c] = {"halt": {"one_off_calls": one_off, "test_mean_calls_K8": m, "test_videos": n_test,
                       "lifetime_at_test_cohort": one_off + m * n_test, "seconds_per_call_batched": spc,
                       "one_off_gpu_hours": one_off * spc / 3600}, "baselines": rows}
    lines.append("== %s: HALT one-off %d calls (%.2f GPU-h), %.3f calls/test video, lifetime on the %d test videos %d" % (
        c, one_off, one_off * spc / 3600, m, n_test, one_off + m * n_test))
    for r in rows:
        lines.append("  %-62s one-off %6d | %7.2f calls/video (%s frames/call) | lifetime@test %8.0f | HALT/baseline %6.2fx | "
                     "break-even N %s (frames %s)" % (
                         r["method"][:62], r["one_off"], r["per_video"],
                         "%.2f" % r["frames_per_call"] if r.get("frames_per_call") else "n/a",
                         r["lifetime_at_test_cohort"], r["halt_over_baseline_at_test_cohort"],
                         r["break_even_videos"], r["break_even_videos_frames"]))
json.dump(res, open(OUT / "comparison.json", "w"), indent=1)
open(OUT / "break_even.log", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
