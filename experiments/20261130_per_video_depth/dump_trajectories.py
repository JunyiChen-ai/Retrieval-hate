"""Per-video trajectories of the revision-7 checkpoints under every fixed first level (README section 2, stage A).

For every trial of a finished search (default: the revision-7 search, runs/20261110_prior_weight/search_first_level;
nothing is retrained) and every first-level depth d in 0..floor(log2 max_calls), the question policy of revision 7
(cpolicy.run_batch: the nodes of tree depth d first in EIG order, then greedy EIG; stored label-free weight c) is
replayed on the cached answers of the validation and test videos, and the per-video results are stored so that any
rule that chooses d per video from label-free quantities can be evaluated afterwards without another replay.

Output <out-root>/<corpus>/seed<seed>/trial<k>.npz, per split sp in (val, test), videos in the cohort's order:
  <sp>_vids, <sp>_T, <sp>_label, <sp>_gt (per-second labels, concatenated; evaluation and error analysis only),
  <sp>_g (video logit), <sp>_s (per-second logits, concatenated, unweighted), abc (the stored prior weights),
  <sp>_d<d>_scores (len(budgets), sum T) float32 - the scores after B calls, rounded to 6 decimals as the score
  files of train.py are (round again to 6 decimals after loading), <sp>_d<d>_asked (n, max_calls, 2) the [a, b) of
  the asked nodes in order (-1 = no call), <sp>_d<d>_eig (n, max_calls), <sp>_d<d>_pG (n, max_calls + 1).
The log gives, per trial, the largest difference between the replayed test metrics (hc.frame_metrics, the unified
core evaluator) and the search's own summary.json at every budget and depth the search stored.
    python experiments/20261130_per_video_depth/dump_trajectories.py --corpus hatemm --seed 234 --device cpu
"""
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from qtl import cpolicy, data as qdata, policy, qtree                   # noqa: E402
from qtl.backbones import make_model                                    # noqa: E402
from qtl.checkpoint import load_prior_weight, load_trial                # noqa: E402
import hier_evidence_common as hc                                       # noqa: E402

METS = ("pooled_ap", "pooled_roc", "within_roc")
BUDGETS = (0, 1, 2, 4, 8, 16, 32)


def replay(model, store, vids, am, chain, answers, cfg, max_calls, w, first_depth, device):
    runs = {}
    order = sorted(vids, key=lambda v: store.T[v])
    for i in range(0, len(order), int(cfg["eval_chunk"])):
        chunk = order[i:i + int(cfg["eval_chunk"])]
        first = [set(qtree.depth_nodes(store.T[v], first_depth).tolist()) for v in chunk] if first_depth else None
        with torch.no_grad():
            runs.update(cpolicy.run_batch(model, store, chunk, am, chain, answers, cfg["categories"], max_calls,
                                          device, order="eig", prior_weight=w, first=first))
    return runs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", choices=("hatemm", "hateclipseg", "dehate"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--max-calls", type=int, default=32)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--src", default="runs/20261110_prior_weight/search_first_level")
    ap.add_argument("--out-root", default="runs/20261130_per_video_depth/traj")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    od = (ROOT / a.out_root / a.corpus / f"seed{a.seed}").resolve()
    od.mkdir(parents=True, exist_ok=True)
    (od / "run.pid").write_text(str(os.getpid()))
    print("host", socket.gethostname(), datetime.now().astimezone().isoformat(), "max_calls", a.max_calls, "src",
          a.src, flush=True)
    trials = sorted((ROOT / a.src / a.corpus / f"seed{a.seed}").glob("trial*/model.pth"),
                    key=lambda p: int(p.parent.name[5:]))
    assert len(trials) in (5, 20) and (trials[0].parents[1] / "search.DONE").exists(), "the search has not finished"
    labels, ids, gt, _ = hc.load_fixed_cohort(a.corpus)
    vids_of = {"val": list(ids["val"]), "test": list(ids["test"])}
    hate = {sp: {v for v in vs if labels[v] == 1} for sp, vs in vids_of.items()}
    qdata.configure_source("soft_both", 8)
    answers, _ = qdata.load_answers(a.corpus, "soft_both")
    store = qdata.Store(a.corpus, vids_of["val"] + vids_of["test"], ["bert"])
    budgets = [B for B in BUDGETS if B <= a.max_calls]
    depths = list(range(int(np.floor(np.log2(a.max_calls))) + 1))
    pri = {}
    plain_prior = policy.video_prior_nodes
    policy.video_prior_nodes = lambda model, store_, v, device: pri[v]   # the backbone runs once per video and trial
    for mp in trials:
        trial = mp.parent
        out = od / f"{trial.name}.npz"
        if out.exists():
            continue
        t0 = time.time()
        summary, cfg, model, am, chain = load_trial(trial, a.device, answers, ids, model_factory=make_model)
        assert int(summary["seed"]) == a.seed and cfg["answer_source"] == "soft_both"
        w = load_prior_weight(trial)
        assert w is not None, "a revision-7 checkpoint stores its prior weights"
        pri.clear()
        with torch.no_grad():
            for v in vids_of["val"] + vids_of["test"]:
                pri[v] = plain_prior(model, store, v, a.device)
        arr = {"budgets": np.asarray(budgets), "abc": np.asarray(w, dtype=np.float64)}
        worst = 0.0
        for sp, vids in vids_of.items():
            arr[f"{sp}_vids"] = np.asarray(vids)
            arr[f"{sp}_T"] = np.asarray([store.T[v] for v in vids], dtype=np.int64)
            arr[f"{sp}_label"] = np.asarray([labels[v] for v in vids], dtype=np.int8)
            arr[f"{sp}_gt"] = np.concatenate([np.asarray(gt[sp][v]) for v in vids]).astype(np.int8)
            arr[f"{sp}_g"] = np.asarray([pri[v][1] for v in vids], dtype=np.float64)
            arr[f"{sp}_s"] = np.concatenate([pri[v][0] for v in vids]).astype(np.float32)
            for d in depths:
                runs = replay(model, store, vids, am, chain, answers, cfg, a.max_calls, w, d, a.device)
                sc = np.stack([np.concatenate([np.round(runs[v]["scores"][min(B, len(runs[v]["eig"]))], 6)
                                               for v in vids]) for B in budgets])
                asked = np.full((len(vids), a.max_calls, 2), -1, dtype=np.int16)
                eig = np.zeros((len(vids), a.max_calls), dtype=np.float32)
                pG = np.zeros((len(vids), a.max_calls + 1), dtype=np.float32)
                for i, v in enumerate(vids):
                    r, tr = runs[v], qtree.tree(store.T[v])
                    n = len(r["asked"])
                    asked[i, :n, 0], asked[i, :n, 1] = tr["a"][r["asked"]], tr["b"][r["asked"]]
                    eig[i, :n] = r["eig"]
                    pG[i, :n + 1] = r["p_G"]
                    pG[i, n + 1:] = r["p_G"][-1]
                arr[f"{sp}_d{d}_scores"], arr[f"{sp}_d{d}_asked"] = sc.astype(np.float32), asked
                arr[f"{sp}_d{d}_eig"], arr[f"{sp}_d{d}_pG"] = eig, pG
                if sp == "test":                 # reproduction of the search's stored numbers
                    for bi, B in enumerate(budgets):
                        ref = summary["fixed"].get(str(B), {}).get("depths", {}).get(str(d))
                        if ref is None:
                            continue
                        off = np.cumsum([0] + [store.T[v] for v in vids])
                        m = hc.frame_metrics({v: sc[bi, off[i]:off[i + 1]] for i, v in enumerate(vids)}, gt[sp],
                                             hate[sp])
                        worst = max(worst, max(abs(float(m[k]) - float(ref["test"][k])) for k in METS))
        np.savez_compressed(out, **arr)
        print(a.corpus, a.seed, trial.name, "%.0fs" % (time.time() - t0),
              "largest difference to the search's test numbers %.6f" % worst, flush=True)
    print("DONE", a.corpus, a.seed, flush=True)


if __name__ == "__main__":
    main()
