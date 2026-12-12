"""Replay of policies (policies.py REG) on revision-7 checkpoints, test split, cached answers; CPU, no retraining.

    python experiments/20261212_halt_revision/adaptive_policy/replay.py --corpus hatemm --sets O V \
        --policies halt oneshot uniform [--seeds 234] [--tag name]

--sets: O (fixed official trials), V (validation-selected trials), ALL (the 20 trials of every seed).
Output per (trial, policy): runs/20261212_halt_revision/adaptive_policy/<corpus>/seed<s>_trial<k>__<policy>.json
(evaluator metrics at K = 4, 8, 16, mean calls) and .npz (per-second scores as the evaluator saw them, calls, asked
intervals; for the paired bootstrap; stays on the run host). Recording policies also write .rec.npz."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
import socket
import time

import numpy as np
import torch

import ap_common as A
from ap_common import C
import policies as P


def run_one(ctx, name, od, tname):
    anytime, labels, make = P.REG[name]
    cp = ctx.cp
    res = {"trial": str(ctx.trial.relative_to(C.ROOT)), "seed": ctx.seed, "corpus": cp.corpus, "policy": name,
           "split": cp.split, "uses_labels": labels, "anytime": anytime, "host": socket.gethostname(),
           "created": datetime.now().astimezone().isoformat(), "prior_weight_abc": list(ctx.loaded[4]),
           "budgets": {}}
    arrays = {}
    t0 = time.time()
    ctx.rec = []
    todo = [(max(A.KS), A.KS)] if anytime else [(K, (K,)) for K in A.KS]
    for K, report in todo:
        spec = make(ctx, K)
        mc = spec.get("max_calls", K)
        runs = spec["runs"] if "runs" in spec else C.run_policy(
            cp, ctx.loaded, cp.vids, mc, "cpu", per_video=spec.get("per_video"), **spec["kw"])
        for B in report:
            if B > mc and anytime:
                continue
            eb = spec.get("eval_B", B) if not anytime else B                               # per-video budgets: evaluate the final scores
            res["budgets"][str(B)] = A.strip(C.evaluate(cp, runs, cp.vids, eb))
            if "info" in spec:
                res["budgets"][str(B)]["info"] = spec["info"]
            sc, calls, pg = A.pack(cp, runs, eb)
            arrays[f"s{B}"], arrays[f"c{B}"], arrays[f"pg{B}"] = sc, calls, pg
            arrays[f"asked{B}"] = A.asked_array(cp, runs, min(eb, 64))
        del runs
    res["seconds"] = time.time() - t0
    np.savez_compressed(od / f"{tname}__{name}.npz", **arrays)
    if ctx.rec:
        np.savez_compressed(od / f"{tname}__{name}.rec.npz", vids=np.asarray([r[0] for r in ctx.rec]),
                            rows=np.asarray([r[1:] for r in ctx.rec], dtype=np.float64))
    (od / f"{tname}__{name}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"{cp.corpus} {tname} {name} {res['seconds']:.0f}s | " + " | ".join(
        f"K={k} AP {r['pooled_ap']:.4f} ROC {r['pooled_roc']:.4f} W {r['within_roc']:.4f} calls {r['mean_calls']:.2f}"
        for k, r in res["budgets"].items()), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", choices=C.CORPORA, required=True)
    ap.add_argument("--policies", nargs="+", required=True)
    ap.add_argument("--sets", nargs="+", default=["O", "V"], choices=["O", "V", "ALL"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(C.SEEDS))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    for p in a.policies:
        assert p in P.REG, p
    torch.set_num_threads(a.threads)
    od = A.OUT / a.corpus
    od.mkdir(parents=True, exist_ok=True)
    (A.OUT / f"run_{a.tag}_{a.corpus}_{'-'.join(map(str, a.seeds))}.pid").write_text(str(os.getpid()))
    print("host", socket.gethostname(), datetime.now().astimezone().isoformat(), "corpus", a.corpus, a.sets,
          a.seeds, a.policies, flush=True)
    ts = A.trial_sets(a.corpus)
    trials = []
    for s in a.seeds:
        for name in a.sets:
            for t in (ts[name][s] if name == "ALL" else [ts[name][s]]):
                if (s, t) not in trials:
                    trials.append((s, t))
    cp = C.Corpus(a.corpus)
    for seed, trial in trials:
        tname = A.trial_name(trial)
        todo = [p for p in a.policies if not (od / f"{tname}__{p}.json").exists()]
        if not todo:
            continue
        ctx = P.Ctx(cp, cp.load(trial, "cpu"), seed, trial)
        for name in todo:
            run_one(ctx, name, od, tname)
    print("DONE", a.corpus, a.tag, a.seeds, flush=True)


if __name__ == "__main__":
    main()
