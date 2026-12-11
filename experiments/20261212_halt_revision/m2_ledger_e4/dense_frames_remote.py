"""[E3] item 1 + dense-baseline calls: per-call frame counts and calls per test video of the plain per-window
Qwen3-VL-8B / InternVL3.5-8B rows, read from the units.jsonl the baseline script wrote (field n_frames = len(files)
passed to the model, ~/Hate-follow-up/experiments/20261113_lf_baselines/naive_prompt.py:226-228), restricted to this
repository's test ids. Runs on the remote host with the system python3, reads only, prints one JSON on stdout:

  (echo "IDS = <json of {corpus: [test ids]}>"; cat dense_frames_remote.py) | ssh -o BatchMode=yes <host> 'python3 -'
"""
import collections, glob, json, os, re, socket
HF = os.path.expanduser("~/Hate-follow-up/runs")
DS = {"HateMM": "hatemm", "HateClipSeg": "hateclipseg", "DeHate": "dehate"}
out = {"host": socket.gethostname(), "rows": []}
for root in ("20261113_lf_baselines/naive", "20261115_rh_hcs_split/lf/naive"):
    for p in sorted(glob.glob(os.path.join(HF, root, "*", "*", "units.jsonl"))):
        arm, ds = p.split(os.sep)[-3], p.split(os.sep)[-2]
        if not arm.startswith(("vlm", )) or arm.startswith(("vlm_text", "vlm_tax")) or ds not in DS:
            continue
        ids = set(IDS[DS[ds]])                                  # noqa: F821 (prepended)
        hist, per_video, lens, seen, errs = collections.Counter(), [], collections.Counter(), set(), 0
        for line in open(p):
            r = json.loads(line)
            if r["video_id"] not in ids or r["video_id"] in seen:
                continue
            seen.add(r["video_id"])
            errs += bool(r.get("error"))
            per_video.append(len(r["units"]))
            for u in r["units"]:
                hist[int(u.get("n_frames", -1))] += 1
        row = {"file": p.replace(os.path.expanduser("~"), "~"), "arm": arm, "dataset": ds, "test_videos_found": len(seen),
               "test_videos_expected": len(ids), "error_videos": errs, "calls": sum(per_video),
               "mean_calls_per_video": sum(per_video) / max(len(per_video), 1),
               "n_frames_hist": {str(k): v for k, v in sorted(hist.items())},
               "mean_frames_per_call": sum(k * v for k, v in hist.items()) / max(sum(hist.values()), 1),
               "total_frames": sum(k * v for k, v in hist.items())}
        lg = os.path.join(os.path.dirname(p), "infer.log")
        if os.path.isfile(lg):                                  # "chunk i/n: V videos, W windows, F failed videos, S s"
            V = W = S = 0
            for line in open(lg, errors="replace"):
                m = re.search(r"chunk \d+/\d+: (\d+) videos, (\d+) windows, \d+ failed videos, (\d+) s", line)
                if m:
                    V += int(m.group(1)); W += int(m.group(2)); S += int(m.group(3))
            row["infer_log"] = {"videos": V, "windows": W, "seconds": S, "seconds_per_call": S / W if W else None}
        out["rows"].append(row)
print(json.dumps(out))
