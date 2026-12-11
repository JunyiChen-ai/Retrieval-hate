"""[E6] stage 1 (env HateVideo, GPU): the non-VLM part of HALT, timed one video at a time, and the question order.

Per corpus: fixes the video list (HateMM, DeHate: 50 test videos drawn with numpy default_rng(20261212) from the sorted
test ids that also have a dense-prompting manifest row; HateClipSeg: all test videos), loads the official seed-234
checkpoint (Reading O of m1/stage_a.py select_trials: the trial with the highest test (AP + ROC) / 2 at 8 calls) and
for every video measures, with torch.cuda.synchronize() around each part:
  feature_read_ms   qtl.data.Store for the video: reads the cached VGGish + BERT rows (disk; no extraction)
  prior_ms          policy.video_prior_nodes: reads the cached five-crop I3D rows and runs the backbone forward
                    (second scores, video logit, node potentials)
  policy_ms         cpolicy.run_batch for this one video, K = 8, order="frame_eig_chain", plan="wave", prior weights of
                    the checkpoint, answers read from the cache (data/vlm_tree/<Corpus>/soft_both_p1*.jsonl): tree and
                    answer tables, 9 inside-outside passes, 8 question selections. No VLM time is in it.
Each part is run REPS times per video after a warm-up on the first videos; the per-video value is the median.
The asked nodes (in asking order) go to plan_<corpus>.json; vlm_timing.py executes exactly these calls.

    python halt_policy.py --corpus hatemm
Output: runs/20261212_halt_revision/e6_latency/videos_<corpus>.json, plan_<corpus>.json
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "20261212_halt_revision" / "m1"))
from qtl import cpolicy, data as qdata, policy                         # noqa: E402
from qtl.backbones import make_model                                  # noqa: E402
from qtl.checkpoint import load_prior_weight, load_trial              # noqa: E402
import hier_evidence_common as hc                                     # noqa: E402
from stage_a import select_trials                                     # noqa: E402  (same experiment, m1/)

OUT = ROOT / "runs" / "20261212_halt_revision" / "e6_latency"
SNAP = ROOT / "runs" / "20261212_halt_revision" / "e2_same_vlm_dense" / "_hf_code_16104f5"
DS = {"hatemm": "HateMM", "hateclipseg": "HateClipSeg", "dehate": "DeHate"}
N_SAMPLE = {"hatemm": 50, "hateclipseg": None, "dehate": 50}
SAMPLE_SEED = 20261212
K = 8
REPS = 5
WARMUP = 5


def video_list(corpus, test_ids):
    path = OUT / f"videos_{corpus}.json"
    if path.exists():
        return json.loads(path.read_text())["videos"]
    dur = {}
    for line in open(SNAP / "data" / "rh_hcs_split" / "cohort" / f"{DS[corpus]}_manifest.jsonl"):
        r = json.loads(line)
        if r.get("dataset") == DS[corpus]:
            dur[r["video_id"]] = float(r["duration"])
    tree = set()
    for line in open(ROOT / "data" / "vlm_tree" / DS[corpus] / "manifest_words.jsonl"):
        r = json.loads(line)
        if r["split"] == "test":
            tree.add(r["id"])
    pool = sorted(v for v in test_ids if v in dur and v in tree
                  and (ROOT / "data" / "frames_1fps" / DS[corpus] / v).is_dir())
    n = N_SAMPLE[corpus]
    if n is None or n >= len(pool):
        vids = pool
    else:
        rng = np.random.default_rng(SAMPLE_SEED)
        vids = sorted(pool[i] for i in rng.choice(len(pool), size=n, replace=False))
    rec = {"corpus": corpus, "seed": SAMPLE_SEED if n is not None else None, "n_test_ids": len(test_ids),
           "n_pool": len(pool), "n": len(vids), "videos": vids, "duration_s": {v: dur[v] for v in vids},
           "created": datetime.now().astimezone().isoformat(), "host": socket.gethostname()}
    path.write_text(json.dumps(rec, indent=1) + "\n")
    return vids


def sync(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", choices=tuple(DS), required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--check", type=int, default=0,
                    help="code check only: the first N videos, one repetition, output under <out>/_check")
    a = ap.parse_args()
    global OUT, REPS, WARMUP
    if a.check:
        OUT, REPS, WARMUP = OUT / "_check", 1, 1
    torch.set_num_threads(a.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f"plan_{a.corpus}.json"
    if out_path.exists():
        print("exists", out_path, flush=True)
        return
    print("host", socket.gethostname(), datetime.now().astimezone().isoformat(), "corpus", a.corpus,
          "load", os.getloadavg(), flush=True)
    labels, ids, gt, _ = hc.load_fixed_cohort(a.corpus)
    vids = video_list(a.corpus, list(ids["test"]))
    if a.check:
        vids = vids[:a.check]
    qdata.configure_source("soft_both", 8)
    answers, _ = qdata.load_answers(a.corpus, "soft_both")
    trial_s = [t for t, tags in select_trials(a.corpus).items() if "O234" in tags]
    assert len(trial_s) == 1, trial_s
    p = Path(trial_s[0])
    trial = ROOT / p.relative_to(p.parents[5]) if p.is_absolute() else ROOT / p
    summary, cfg, model, am, chain = load_trial(trial, a.device, answers, ids, model_factory=make_model)
    w = load_prior_weight(trial)
    print("trial", trial.relative_to(ROOT), "prior_weight", w, "videos", len(vids), flush=True)

    def one(v):
        sync(a.device)
        t0 = time.perf_counter()
        store = qdata.Store(a.corpus, [v], ["bert"])
        t1 = time.perf_counter()
        with torch.no_grad():
            pri = policy.video_prior_nodes(model, store, v, a.device)
        sync(a.device)
        t2 = time.perf_counter()
        run = cpolicy.run_batch(model, store, [v], am, chain, answers, cfg["categories"], K, a.device,
                                order="frame_eig_chain", plan="wave", prior_weight=w, priors={v: pri})[v]
        sync(a.device)
        t3 = time.perf_counter()
        return store, run, (1e3 * (t1 - t0), 1e3 * (t2 - t1), 1e3 * (t3 - t2))

    for v in vids[:WARMUP]:
        one(v)
    rows = {}
    for v in vids:
        ts, run, store = [], None, None
        for _ in range(REPS):
            store, run, t = one(v)
            ts.append(t)
        tr = cpolicy._vt(store.T[v]).tr
        asked = [[int(tr["a"][n]), int(tr["b"][n])] for n in run["asked"]]
        med = np.median(np.asarray(ts), axis=0)
        rows[v] = {"T": int(store.T[v]), "label": int(labels[v]), "asked": asked,
                   "cached_answer": [answers[v].get((x, y)) is not None for x, y in asked],
                   "feature_read_ms": float(med[0]), "prior_ms": float(med[1]), "policy_ms": float(med[2]),
                   "reps_ms": [[float(x) for x in t] for t in ts]}
    res = {"corpus": a.corpus, "host": socket.gethostname(), "created": datetime.now().astimezone().isoformat(),
           "device": a.device, "gpu": torch.cuda.get_device_name(0) if a.device.startswith("cuda") else None,
           "torch_threads": a.threads, "trial": str(trial.relative_to(ROOT)), "K": K, "reps": REPS,
           "order": "frame_eig_chain", "plan": "wave", "prior_weight": w, "load_end": os.getloadavg(),
           "videos": rows}
    out_path.write_text(json.dumps(res, indent=1) + "\n")
    m = lambda k: float(np.mean([r[k] for r in rows.values()]))
    print(f"{a.corpus}: {len(rows)} videos, mean calls {np.mean([len(r['asked']) for r in rows.values()]):.2f}, "
          f"feature read {m('feature_read_ms'):.1f} ms, backbone + prior {m('prior_ms'):.1f} ms, "
          f"inside-outside + selection {m('policy_ms'):.1f} ms", flush=True)
    print("DONE", a.corpus, flush=True)


if __name__ == "__main__":
    main()
