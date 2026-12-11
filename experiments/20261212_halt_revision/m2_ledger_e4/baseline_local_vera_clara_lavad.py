"""Local (uoa-lab2) counts, CPU, read-only on inputs:
- VERA on DeHate: runs/20261118_dehate_vera_cmhkf/vera (selection jsonl, final/raw/<vid>.json).
- CLARA DeHate rationales: ~/Hate-follow-up/data/clara_rationale/DeHate/Qwen (generated on this host).
- LAVAD HateMM visual chain (August campaign): data/lavad/{clean,summary,score,refined}/HateMM, data/captions/blip2_1fps.
Usage: python baseline_local_vera_clara_lavad.py <scratch_dir>. Prints one JSON. No hashes.
"""
import json, os, glob, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
C = json.load(open(Path(sys.argv[1]) / "baseline_cohort_ids.json"))    # written by baseline_dump_cohorts.py
out = {}

# ---- VERA
V = ROOT / "runs/20261118_dehate_vera_cmhkf/vera"
test = C["dehate"]["test"]; secs = C["dehate"]["test_seconds"]
n, w, miss, mism = 0, 0, 0, 0
for v in test:
    p = V / "final/raw" / (v + ".json")
    if not p.is_file():
        miss += 1; continue
    r = json.load(open(p))
    n += 1; w += len(r["segments"]); mism += len(r["segments"]) != secs[v]
sel = {}
for f in sorted(glob.glob(str(V / "selection/val_*.jsonl"))):
    ids = [json.loads(l)["video_id"] for l in open(f) if l.strip()]
    sel[os.path.basename(f)] = {"rows": len(ids), "distinct_videos": len(set(ids)),
                                "in_this_repo_val_559": len(set(ids) & set(C["dehate"]["val"]))}
out["vera/dehate"] = {"raw_dir": str(V / "final/raw"), "files_in_dir": len(os.listdir(V / "final/raw")),
                      "test_videos": n, "missing": miss, "test_generation_calls": w, "per_video": w / n,
                      "videos_where_windows_ne_gt_seconds": mism, "gt_seconds_total": sum(secs.values()),
                      "selection": sel, "selection_calls_total": sum(x["rows"] for x in sel.values()),
                      "selected": json.load(open(V / "selection/selected_prompt.json")).get("selected")}

# ---- CLARA DeHate rationales
root = os.path.expanduser("~/Hate-follow-up/data/clara_rationale/DeHate/Qwen")
their = json.load(open(os.path.expanduser("~/Hate-follow-up/data/weaksup_video_splits/DeHate.json")))
vid = lambda x: x if isinstance(x, str) else (x.get("video_id") or x.get("id"))
tsplit = {vid(v): s for s in ("train", "val", "test") for v in their[s]}
mine = {v: s for s in ("train", "val", "test") for v in C["dehate"][s]}
cnt, cnt_t, err, calls = {}, {}, 0, {}
for f in glob.glob(root + "/*_rationale.json"):
    v = os.path.basename(f)[:-len("_rationale.json")]
    j = json.load(open(f))
    s, st = mine.get(v, "other"), tsplit.get(v, "other")
    cnt[s] = cnt.get(s, 0) + 1; cnt_t[st] = cnt_t.get(st, 0) + 1
    err += bool(j.get("error"))
    raw = j.get("raw") or {}
    calls[st] = calls.get(st, 0) + (raw.get("step_a") is not None) + (raw.get("step_b") is not None)
out["clara/dehate"] = {"dir": root, "files": sum(cnt.values()), "by_this_repo_split": cnt, "by_their_split_used_for_training": cnt_t,
                       "error_files": err, "calls_with_output_by_their_split": calls,
                       "their_split_sizes": {k: len(v) for k, v in their.items() if isinstance(v, list)}}

# ---- LAVAD HateMM visual chain
ids = C["hatemm"]["test"]
r = {}
for st in ("clean", "summary", "score", "refined"):
    k = m = 0
    for v in ids:
        p = ROOT / "data/lavad" / st / "HateMM" / (v + ".json")
        if p.is_file():
            k += len(json.load(open(p)))
        else:
            m += 1
    r[st] = {"entries": k, "missing_videos": m}
cap = ROOT / "data/captions/blip2_1fps"
r["captions_dir_listing"] = sorted(os.listdir(cap))[:6]
k = m = 0
for v in ids:
    cands = glob.glob(str(cap / "**" / (v + ".json")), recursive=True)
    cands = [c for c in cands if "HateMM" in c] or cands
    if cands:
        k += len(json.load(open(cands[0])))
    else:
        m += 1
r["blip2_captions"] = {"entries": k, "missing_videos": m}
r["all_215_summary_entries"] = sum(len(json.load(open(f))) for f in glob.glob(str(ROOT / "data/lavad/summary/HateMM/*.json")))
out["lavad_visual/hatemm"] = r
print(json.dumps(out, indent=1))
