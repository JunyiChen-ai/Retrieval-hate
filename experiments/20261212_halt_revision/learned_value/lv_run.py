"""Replays of the learned-value study (README.md) on revision-7 checkpoints with the cached answers; CPU only.

    python experiments/20261212_halt_revision/learned_value/lv_run.py --corpus hatemm --split test --sets O V \
        --policies halt oneshot uniform orc_dll orc_ref_kish rec_halt rec_random lv:gb.ref_kish.z.r1

Policies (all with cpolicy's wave plan except uniform):
  halt, oneshot, uniform      the baselines of ../adaptive_policy (same arguments), K = 4 / 8 / 16 / 32
  orc_<target>, orc_dll       answer-reading greedy on a label-free target / on the label log-likelihood (diagnosis),
                              16 calls
  rec_halt, rec_random        HALT's / a random trajectory, 16 calls, with every candidate's features, label-free
                              targets and (validation / test) realised gains stored as rows
  rec_lv:<variant>            the same along the learned scorer's own trajectory (round 2 rows)
  lv:<variant>                the learned scorer (needs the model of lv_fit.py), 32 calls
Output: runs/20261212_halt_revision/learned_value/<split>/<corpus>/seed<s>_trial<k>__<policy>.json (+ .npz scores);
rows in .../rows/<corpus>/seed<s>_trial<k>__<split>__<policy>.npz. The training split has no per-second labels:
only rows are written."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
import socket
import time

import joblib
import numpy as np
import torch

import lv as V
from lv import A, C, P


def model_path(corpus, tname, variant):
    return V.OUT / "models" / corpus / f"{tname}__{variant}.joblib"


def make(ctx, name, K, tname):
    """-> (run_batch keyword arguments, per-video arguments, largest budget, probe or None)."""
    if name in ("halt", "oneshot", "uniform"):
        spec = P.REG[name][2](ctx, K)
        return spec["kw"], spec.get("per_video"), K, None
    if name.startswith("orc_"):
        return {"plan": "wave", "order": V.Probe(ctx, name[4:], rec=False)}, None, V.REC_CALLS, None
    if name.startswith("rec_"):
        b = name[4:]
        rng = None
        if b == "random":
            rng = np.random.default_rng([20261213, int(ctx.seed), int(ctx.trial.name[5:])])
        elif b.startswith("lv:"):
            b = joblib.load(model_path(ctx.cp.corpus, tname, b[3:]))
        pr = V.Probe(ctx, b, rec=True, rng=rng)
        return {"plan": "wave", "order": pr}, None, V.REC_CALLS, pr
    if name.startswith("lv:"):
        sc = joblib.load(model_path(ctx.cp.corpus, tname, name[3:]))
        return {"plan": "wave", "order": V.Learned(ctx, sc)}, None, max(V.KS), None
    raise ValueError(name)


def run_one(ctx, name, od, rd, tname):
    cp = ctx.cp
    res = {"trial": str(ctx.trial.relative_to(C.ROOT)), "seed": ctx.seed, "corpus": cp.corpus, "policy": name,
           "split": cp.split, "n_videos": len(cp.vids), "host": socket.gethostname(),
           "uses_labels": name == "orc_dll", "reads_unasked_answers": name.startswith("orc_"),
           "created": datetime.now().astimezone().isoformat(), "budgets": {}}
    arrays = {}
    t0 = time.time()
    todo = [(K, (K,)) for K in V.KS] if name == "uniform" else [(None, V.KS)]
    for K, report in todo:
        kw, per_video, mc, probe = make(ctx, name, K if K else max(V.KS), tname)
        runs = C.run_policy(cp, ctx.loaded, cp.vids, mc, "cpu", per_video=per_video, **kw)
        if probe is not None:
            np.savez_compressed(rd / f"{tname}__{cp.split}__{name.replace(':', '-')}.npz", feats=np.asarray(V.FEATS),
                                targets=np.asarray(V.TARGETS), vids=np.asarray(cp.vids), **probe.arrays())
        if cp.gt:
            for B in report:
                if B > mc:
                    continue
                res["budgets"][str(B)] = A.strip(C.evaluate(cp, runs, cp.vids, B))
                sc, calls, pg = A.pack(cp, runs, B)
                arrays[f"s{B}"], arrays[f"c{B}"], arrays[f"pg{B}"] = sc, calls, pg
                arrays[f"asked{B}"] = A.asked_array(cp, runs, min(B, 32))
        del runs
    res["seconds"] = time.time() - t0
    stem = f"{tname}__{name.replace(':', '-')}"
    if arrays:
        np.savez_compressed(od / f"{stem}.npz", **arrays)
    (od / f"{stem}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"{cp.corpus} {cp.split} {tname} {name} {res['seconds']:.0f}s | " + " | ".join(
        f"K={k} AP {r['pooled_ap']:.4f} ROC {r['pooled_roc']:.4f} W {r['within_roc']:.4f} calls {r['mean_calls']:.2f}"
        for k, r in res["budgets"].items()), flush=True)


def trials_of(corpus, sets, seeds):
    ts = A.trial_sets(corpus)
    out = []
    for s in seeds:
        for name in sets:
            for t in (ts[name][s] if name == "ALL" else [ts[name][s]]):
                if (s, t) not in out:
                    out.append((s, t))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", choices=C.CORPORA, required=True)
    ap.add_argument("--split", choices=["train", "val", "test"], default="test")
    ap.add_argument("--policies", nargs="+", required=True)
    ap.add_argument("--sets", nargs="+", default=["O", "V"], choices=["O", "V", "ALL"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(C.SEEDS))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    od, rd = V.OUT / a.split / a.corpus, V.OUT / "rows" / a.corpus
    od.mkdir(parents=True, exist_ok=True)
    rd.mkdir(parents=True, exist_ok=True)
    (V.OUT / f"run_{a.tag}_{a.corpus}_{'-'.join(map(str, a.seeds))}.pid").write_text(str(os.getpid()))
    print("host", socket.gethostname(), datetime.now().astimezone().isoformat(), "corpus", a.corpus, a.split, a.sets,
          a.seeds, a.policies, flush=True)
    cp = V.Corp(a.corpus, a.split, V.TRAIN_MAX_VIDEOS if a.split == "train" else None)
    for seed, trial in trials_of(a.corpus, a.sets, a.seeds):
        tname = A.trial_name(trial)
        todo = [p for p in a.policies if not (od / f"{tname}__{p.replace(':', '-')}.json").exists()]
        if not todo:
            continue
        ctx = P.Ctx(cp, cp.load(trial, "cpu"), seed, trial)
        for name in todo:
            run_one(ctx, name, od, rd, tname)
    print("DONE", a.corpus, a.split, a.tag, a.seeds, flush=True)


if __name__ == "__main__":
    main()
