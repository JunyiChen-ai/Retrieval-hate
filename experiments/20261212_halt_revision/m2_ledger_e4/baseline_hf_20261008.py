"""Count model passes and per-video wall time of the Hate-follow-up baselines EventVAD (VideoLLaMA2, transcript
variant), VideoMind, PRISM, LAVAD (visual chain + AV scoring) and CLARA (rationales) from their raw output files on
uoa-lab1 (read-only). Run with the cohort ids prepended on stdin:

  cat <scratch>/ids.py baseline_hf_20261008.py | ssh -o BatchMode=yes uoa-lab1 'python3 -'

IDS = {corpus: [test ids]}, IDS_ALL = {corpus: {train, val, test}} (this repository's cohorts). One JSON to stdout.
Nothing is written. No hashes.
"""
import json, os, glob
HF = os.path.expanduser("~/Hate-follow-up")
B = HF + "/runs/20261008_baselines/"
R = HF + "/runs/20261115_rh_hcs_split/"
DS = {"hatemm": "HateMM", "hateclipseg": "HateClipSeg", "dehate": "DeHate"}
out = {}


def rows(*paths):
    d = {}
    for p in paths:
        if os.path.isfile(p):
            for line in open(p):
                if line.strip():
                    r = json.loads(line)
                    d[r["video_id"]] = r          # later files win
    return d


def hist(xs):
    h = {}
    for x in xs:
        h[x] = h.get(x, 0) + 1
    return dict(sorted(h.items()))


# ---- EventVAD segmentation (CLIP ViT-B/16 on every decoded frame, RAFT on every adjacent pair)
for c in DS:
    ids = IDS[c]
    src = [B + "eventvad/%s/events.jsonl" % DS[c]] + ([R + "eventvad/HateClipSeg/events.jsonl"] if c == "hateclipseg" else [])
    ev = rows(*src)
    miss = [v for v in ids if v not in ev]
    got = [ev[v] for v in ids if v in ev]
    nfr = sum(int(r["n_frames"]) for r in got)
    out["eventvad_segmentation/" + c] = {
        "files": src, "videos": len(got), "missing": len(miss), "errors": sum(bool(r.get("error")) for r in got),
        "events": sum(len(r["events"]) for r in got), "clip_frame_passes": nfr, "raft_pair_passes": nfr - len(got),
        "clip_passes_per_video": nfr / max(1, len(got)), "wall_s_sum": sum(float(r.get("wall_s", 0)) for r in got),
        "feature_s_sum": sum(float(r.get("timings", {}).get("features", 0)) for r in got),
        "videos_with_wall_s": sum("wall_s" in r for r in got)}

# ---- EventVAD original scorer (VideoLLaMA2.1-7B-16F), transcript variant = main-table row "EventVAD"
for c in ("hatemm", "dehate", "hateclipseg"):
    p = B + "eventvad_av/%s/event_scores.jsonl" % DS[c]
    sc = rows(p)
    ids = [v for v in IDS[c] if v in sc]
    got = [sc[v] for v in ids]
    n_ev = sum(len(r["events"]) for r in got)
    n_ext = sum(e.get("extraction") is not None for r in got for e in r["events"])
    out["eventvad_av_videollama2/" + c] = {
        "file": p, "file_videos_all": len(sc), "cohort": len(IDS[c]), "videos_found": len(ids),
        "note": "HateClipSeg: other project's 118-video cohort only; no main-table cell" if c == "hateclipseg" else "",
        "errors": sum(bool(r.get("error")) for r in got), "generation_calls_events": n_ev,
        "extraction_calls_rule_B": n_ext, "calls_total": n_ev + n_ext, "calls_per_video": (n_ev + n_ext) / max(1, len(ids)),
        "events_per_video": n_ev / max(1, len(ids)), "score_wall_s_sum": sum(float(r["wall_s"]) for r in got),
        "all_file_events": sum(len(r["events"]) for r in sc.values()),
        "all_file_extraction": sum(e.get("extraction") is not None for r in sc.values() for e in r["events"])}
    pr = rows(B + "eventvad_av/%s/predictions.jsonl" % DS[c])
    out["eventvad_av_videollama2/" + c]["predictions_calls_field_sum"] = sum(pr[v]["calls"] for v in ids if v in pr)

# ---- VideoMind (transcript variant)
for c in DS:
    p = (R if c == "hateclipseg" else B) + "videomind_av/%s/raw.jsonl" % DS[c]
    raw = rows(p)
    ids = [v for v in IDS[c] if v in raw]
    got = [raw[v] for v in ids]
    ver = sum(len(r["probs"]) for r in got)
    out["videomind_av/" + c] = {
        "file": p, "file_videos_all": len(raw), "videos_found": len(ids), "cohort": len(IDS[c]),
        "errors": sum(bool(r.get("error")) for r in got),
        "grounder_generations": len(got), "verifier_forwards": ver, "calls_total": len(got) + ver,
        "calls_per_video": (len(got) + ver) / max(1, len(got)), "verifier_hist": hist(len(r["probs"]) for r in got),
        "grounder_failed": sum(not r["grounder_success"] for r in got),
        "wall_s_sum": sum(float(r["wall_s"]) for r in got),
        "all_file_calls_per_video": sum(1 + len(r["probs"]) for r in raw.values()) / max(1, len(raw))}

# ---- PRISM (transcript variant): one Qwen3-VL-Embedding-2B forward per window
for c in DS:
    p = (R if c == "hateclipseg" else B) + "prism_av/%s/extract_meta.jsonl" % DS[c]
    m = rows(p)
    ids = [v for v in IDS[c] if v in m]
    got = [m[v] for v in ids]
    nw = sum(int(r.get("n_windows") or 0) for r in got)
    st = json.load(open(os.path.dirname(p) + "/score_stats.json"))
    out["prism_av/" + c] = {
        "file": p, "file_videos_all": len(m), "videos_found": len(ids), "cohort": len(IDS[c]),
        "missing": [v for v in IDS[c] if v not in m][:5],
        "errors": sum(bool(r.get("error")) for r in got), "window_embedding_forwards": nw,
        "per_video": nw / max(1, len(ids)), "videos_zero_windows": sum(not int(r.get("n_windows") or 0) for r in got),
        "wall_s_sum": sum(float(r.get("wall_s") or 0) for r in got),
        "hosts_by_video_path_prefix": hist(os.sep.join(str(r.get("video_path", "")).split(os.sep)[:3]) for r in got),
        "text_embedding_forwards_per_score_run": st["text"]["n_text"], "score_stats_n_windows_all": st.get("n_windows"),
        "score_stats_f2": st.get("n_f2")}
d = json.load(open(HF + "/experiments/20261008_baselines/prism/hate_descriptions.json"))
out["prism_descriptions"] = {"file": "experiments/20261008_baselines/prism/hate_descriptions.json",
                             "generator": d.get("generator"), "top_keys": list(d.keys())}

# ---- LAVAD: per-centre files of the visual chain (HateClipSeg, DeHate on this host) and of the AV scoring
def lav(root, stage, D, ids):
    n, k, miss = 0, 0, 0
    for v in ids:
        p = "%s/%s/%s/%s.json" % (root, stage, D, v)
        if not os.path.isfile(p):
            miss += 1
            continue
        n += 1
        k += len(json.load(open(p)))
    return {"videos": n, "missing": miss, "entries": k}

for c in ("hatemm", "dehate"):
    D = DS[c]
    r = {"visual_chain_work": B + "lavad/work", "av_work": B + "lavad_av/work"}
    for st in ("clean", "summary", "score", "refined"):
        r["visual_" + st] = lav(B + "lavad/work", st, D, IDS[c])
    r["av_score"] = lav(B + "lavad_av/work", "score", D, IDS[c])
    r["av_prompt_stats_all_videos"] = json.load(open(B + "lavad_av/prompt_stats_%s.json" % D))
    out["lavad/" + c] = r

# ---- CLARA rationales (2 Qwen3-VL-8B generations per video)
for c in DS:
    D = DS[c]
    r = {}
    for tag, root in (("main", HF + "/data/clara_rationale/%s/Qwen" % D),
                      ("rh_split", HF + "/data/rh_hcs_split/clara_rationale/%s/Qwen" % D)):
        if not os.path.isdir(root):
            r[tag] = {"dir": root, "exists": False}
            continue
        files = sorted(glob.glob(root + "/*_rationale.json"))
        split_of = {v: s for s, vs in IDS_ALL[c].items() for v in vs}
        cnt, err, calls, nolink = {}, {}, {}, 0
        for f in files:
            v = os.path.basename(f)[:-len("_rationale.json")]
            s = split_of.get(v, "other")
            j = json.load(open(f))
            cnt[s] = cnt.get(s, 0) + 1
            if j.get("error"):
                err[s] = err.get(s, 0) + 1
            raw = j.get("raw") or {}
            calls[s] = calls.get(s, 0) + (raw.get("step_a") is not None) + (raw.get("step_b") is not None)
        r[tag] = {"dir": root, "is_symlink": os.path.islink(root) or os.path.islink(os.path.dirname(root)),
                  "files": len(files), "by_this_repo_split": cnt, "error_files": err, "calls_with_output": calls,
                  "cohort_missing": {s: sum(1 for v in vs if not os.path.isfile("%s/%s_rationale.json" % (root, v)))
                                     for s, vs in IDS_ALL[c].items()}}
    for sp in (HF + "/data/weaksup_video_splits/%s.json" % D,):
        if os.path.isfile(sp):
            j = json.load(open(sp))
            r["their_split_sizes"] = {k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in j.items()}
    out["clara/" + c] = r
print(json.dumps(out, indent=1))
