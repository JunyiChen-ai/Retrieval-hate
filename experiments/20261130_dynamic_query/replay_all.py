"""Full 180-checkpoint replay of chain-calibrated Frame-Level EIG + disjoint-wave selection
(cpolicy.run_batch order='frame_eig_chain', plan='wave') on the revision-7 checkpoints.

Because the policy is budget-free / anytime, one 32-call trajectory per video yields all budgets
(1, 2, 4, 8, 16, 32) simultaneously. Metrics use the unified core evaluator (hc.frame_metrics) with
scores rounded to 6 decimals, matching train.py and experiments/20261130_per_video_depth/replay_rule.py.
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from qtl import cpolicy, data as qdata, policy, qtree                 # noqa: E402
from qtl.backbones import make_model                                  # noqa: E402
from qtl.checkpoint import load_prior_weight, load_trial              # noqa: E402
import hier_evidence_common as hc                                     # noqa: E402

METS = ("pooled_ap", "pooled_roc", "within_roc")
BUDGETS = (1, 2, 4, 8, 16, 32)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", choices=("hatemm", "hateclipseg", "dehate"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--src", default="runs/20261110_prior_weight/search_first_level")
    ap.add_argument("--out-root", default="runs/20261130_dynamic_query/replay")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    od = (ROOT / a.out_root / a.corpus / f"seed{a.seed}").resolve()
    od.mkdir(parents=True, exist_ok=True)
    (od / "run.pid").write_text(str(os.getpid()))
    print("host", socket.gethostname(), datetime.now().astimezone().isoformat(), "corpus", a.corpus, "seed", a.seed, flush=True)

    trials = sorted((ROOT / a.src / a.corpus / f"seed{a.seed}").glob("trial*/model.pth"),
                    key=lambda p: int(p.parent.name[5:]))
    assert len(trials) == 20 and (trials[0].parents[1] / "search.DONE").exists()
    labels, ids, gt, _ = hc.load_fixed_cohort(a.corpus)
    vids_of = {"val": list(ids["val"]), "test": list(ids["test"])}
    hate = {sp: {v for v in vs if labels[v] == 1} for sp, vs in vids_of.items()}
    qdata.configure_source("soft_both", 8)
    answers, _ = qdata.load_answers(a.corpus, "soft_both")
    store = qdata.Store(a.corpus, vids_of["val"] + vids_of["test"], ["bert"])

    for mp in trials:
        trial = mp.parent
        out = od / f"{trial.name}.json"
        if out.exists():
            continue
        t0 = time.time()
        summary, cfg, model, am, chain = load_trial(trial, a.device, answers, ids, model_factory=make_model)
        assert int(summary["seed"]) == a.seed and cfg["answer_source"] == "soft_both"
        w = load_prior_weight(trial)
        assert w is not None
        pri = {}
        with torch.no_grad():
            for v in vids_of["val"] + vids_of["test"]:
                pri[v] = policy.video_prior_nodes(model, store, v, a.device)
        res = {
            "trial": str(trial), "corpus": a.corpus, "seed": a.seed, "host": socket.gethostname(),
            "created": datetime.now().astimezone().isoformat(), "prior_weight": list(w),
            "order": "frame_eig_chain", "plan": "wave", "budgets": {},
        }
        arr = {"budgets": np.asarray(BUDGETS)}
        for sp, vids in vids_of.items():
            runs = {}
            chunk = 64
            for i in range(0, len(vids), chunk):
                runs.update(cpolicy.run_batch(
                    model, store, vids[i:i + chunk], am, chain, answers, cfg["categories"],
                    max(BUDGETS), a.device, order="frame_eig_chain", plan="wave",
                    prior_weight=w, priors=pri))
            # Save per-video depths of first 8 asked nodes for A3 analysis
            d8 = np.full((len(vids), 8), -1, dtype=np.int16)
            for idx, v in enumerate(vids):
                tr = qtree.tree(store.T[v])
                ak = runs[v]["asked"][:8]
                if ak:
                    d8[idx, :len(ak)] = tr["depth"][ak]
            arr[f"{sp}_vids"] = np.asarray(vids)
            arr[f"{sp}_T"] = np.asarray([store.T[v] for v in vids])
            arr[f"{sp}_label"] = np.asarray([labels[v] for v in vids], dtype=np.int8)
            arr[f"{sp}_pG0"] = np.asarray([runs[v]["p_G"][0] for v in vids])
            arr[f"{sp}_d8"] = d8

            for B in BUDGETS:
                sc = {}
                calls = []
                depths = []
                for v in vids:
                    sv = runs[v]["scores"]
                    k = min(B, len(sv) - 1)
                    sc[v] = np.round(np.asarray(sv[k], dtype=np.float64), 6)
                    ak = runs[v]["asked"][:B]
                    calls.append(len(ak))
                    if ak:
                        tr = qtree.tree(store.T[v])
                        depths.extend(tr["depth"][ak].tolist())
                m = hc.frame_metrics(sc, gt[sp], hate[sp])
                r = res["budgets"].setdefault(str(B), {})
                r[sp] = {k: float(m[k]) for k in METS}
                r[f"{sp}_mean_calls"] = float(np.mean(calls))
                r[f"{sp}_mean_depth"] = float(np.mean(depths)) if depths else 0.0
        np.savez_compressed(od / f"{trial.name}.npz", **arr)
        out.write_text(json.dumps(res, indent=1) + "\n")
        m8 = res["budgets"]["8"]["test"]
        print(f"{a.corpus} s{a.seed} {trial.name} {time.time() - t0:.0f}s | b8 test "
              f"AP {m8['pooled_ap']:.4f} ROC {m8['pooled_roc']:.4f} within {m8['within_roc']:.4f} "
              f"(depth {res['budgets']['8']['test_mean_depth']:.2f})", flush=True)
    print("DONE", a.corpus, a.seed, flush=True)


if __name__ == "__main__":
    main()
