"""Count VLM passes of MARS-on-Qwen3-VL-8B and EventVAD-on-Qwen3-VL-8B from their raw output files in
~/Hate-follow-up/runs (read-only; run remotely with the cohort ids prepended):

  cat <scratch_dir>/ids.py baseline_mars_eventvad_q3vl.py | ssh -o BatchMode=yes uoa-lab1 'python3 -'

(ids.py from baseline_dump_cohorts.py.) Prints one JSON object to stdout. Nothing is written remotely. No hashes.
"""
import json, os, re, collections
try:
    IDS
except NameError:
    raise SystemExit("prepend IDS = {...}")
HF = os.path.expanduser("~/Hate-follow-up/runs")
SRC = {
    ("mars", "hatemm"): "20261113_lf_baselines/mars/HateMM",
    ("mars", "dehate"): "20261113_lf_baselines/mars/DeHate",
    ("mars", "hateclipseg"): "20261115_rh_hcs_split/lf/mars/HateClipSeg",
    ("eventvad_q3vl", "hatemm"): "20261113_lf_baselines/eventvad/HateMM",
    ("eventvad_q3vl", "dehate"): "20261113_lf_baselines/eventvad/DeHate",
    ("eventvad_q3vl", "hateclipseg"): "20261115_rh_hcs_split/lf/eventvad/HateClipSeg",
}
out = {}
for (m, c), rel in SRC.items():
    d = os.path.join(HF, rel)
    ids = set(IDS[c])
    unit_file = "windows.jsonl" if m == "mars" else "events.jsonl"
    key = "windows" if m == "mars" else "events"
    r = {"dir": d, "unit_file": unit_file}
    seen, n_all_v, n_all_u = {}, 0, 0
    nfr = collections.Counter(); finish = collections.Counter(); gen = 0; errs = 0; no_prefix = 0
    for line in open(os.path.join(d, unit_file)):
        x = json.loads(line)
        n_all_v += 1; n_all_u += len(x[key])
        if x["video_id"] not in ids:
            continue
        seen[x["video_id"]] = len(x[key])
        errs += bool(x.get("error"))
        for u in x[key]:
            nfr[u["n_frames"]] += 1
            if m == "mars":
                gen += len(u["answers"])
                for f in u["finish"]:
                    finish[f] += 1
                no_prefix += u["t4_prefix"] is None
            else:
                gen += 1
                finish[u["finish"]] += 1
    ro = 0; ro_v = 0
    for line in open(os.path.join(d, "readout.jsonl")):
        x = json.loads(line)
        if x["video_id"] not in ids:
            continue
        ro_v += 1
        vals = x["z"] if m == "mars" else x["score"]
        ro += sum(v is not None for v in vals)
    n = len(seen); U = sum(seen.values())
    r.update({
        "file_videos_all": n_all_v, "file_units_all": n_all_u,
        "cohort_videos": len(ids), "cohort_videos_found": n, "missing": sorted(ids - set(seen))[:5],
        "videos_with_error": errs, "units": U, "units_per_video": U / n,
        "generation_calls": gen, "generation_per_video": gen / n,
        "readout_forwards": ro, "readout_per_video": ro / n, "readout_videos": ro_v,
        "all_passes_per_video": (gen + ro) / n,
        "frames_per_call_hist": dict(sorted(nfr.items())), "mean_frames_per_call": sum(k * v for k, v in nfr.items()) / max(1, U),
        "finish_reasons": dict(finish), "mars_windows_without_label_position": no_prefix,
        "logs": {}})
    for lg in ("run.log", "infer.log", "readout.log"):
        p = os.path.join(d, lg)
        if os.path.isfile(p):
            L = open(p).read().splitlines()
            keep = [l for l in L if not re.search(r"chunk \d+/\d+", l)]
            secs = [float(re.search(r"([\d.]+) s$", l).group(1)) for l in L if re.search(r"chunk \d+/\d+", l)]
            r["logs"][lg] = {"lines": keep[:12], "n_chunk_lines": len(secs), "sum_chunk_seconds": sum(secs),
                             "first": L[0] if L else None, "last": L[-1] if L else None}
    out["%s/%s" % (m, c)] = r
print(json.dumps(out, indent=1))
