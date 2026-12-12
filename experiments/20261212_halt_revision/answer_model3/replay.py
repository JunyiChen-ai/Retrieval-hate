"""Replay of (answer model, question policy) pairs on revision-7 checkpoints with the cached answers; CPU, the prior
network frozen, no VLM call.

    python replay.py --corpus hatemm --sets O V --variants ck.ad ck.os ck.un ord7L.ad ord7L.os ord7L.un ord7L.ad.k
        [--splits test val] [--max-budget 32|full] [--seeds 234] [--tag name]
    python replay.py --corpus hatemm --check        (mixpolicy with the checkpoint's table against cpolicy.run_batch)

Variant = <model spec>.<policy>[.k]: model spec as fits.py (ck = checkpoint table = current HALT's model); policy
ad = adaptive (frame-EIG with the class in the expectation, wave plan), os = one-shot (the same score before any call,
fixed, wave plan), un = Uniform + Tree (2^d equal windows; one run per budget); .k = m1's kish:0.5 likelihood weights.
Budgets 1, 2, 4, 8, 16, 32 and, with --max-budget full, the full tree (un: 4, 8, 16, 32; at the full tree the three
policies coincide). Output per (trial, variant): <corpus>/<trial>__<variant>.json (evaluator metrics per split and
budget, calibration diagnostics, the fitted answer model) and .npz (test scores as the evaluator saw them; run host
only)."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
import socket
import time

import numpy as np
import torch

import am3
import common as C
import fits
import mixpolicy as MP

UN_K = (4, 8, 16, 32)


def batches(cp, vids):
    order = sorted(vids, key=lambda v: -cp.store.T[v])
    return [order[i:i + 64] for i in range(0, len(order), 64)]


def run(cp, loaded, mw, vids, max_calls, order, allowed=None, ll_weight=None, plan="wave", hook=None):
    """mw = (answer model, prior weights (a, b, c)) of fits.build."""
    cfg, _, _, chain, _, pri = loaded
    model, w = mw
    runs = {}
    for vb in batches(cp, vids):
        runs.update(MP.run_batch(cp.store, vb, model, chain, cp.answers, max_calls, pri, prior_weight=w, order=order,
                                 plan=plan, allowed=None if allowed is None else [allowed[v] for v in vb],
                                 ll_weight=ll_weight, hook=hook))
    return runs


def run_variant(cp, loaded, model, pol, kish, split, max_b):
    """-> {budget key: metrics}, {budget key: arrays}."""
    vids = cp.vids[split]
    lw = MP.kish(0.5) if kish else None
    mets, arrs = {}, {}
    if pol in ("ad", "os"):
        runs = run(cp, loaded, model, vids, max_b, "frame_eig_chain" if pol == "ad" else "oneshot", ll_weight=lw)
        for B in C.BUDGETS:
            if B > max_b:
                continue
            m, arr = C.evaluate(cp, split, runs, B)
            m["calib"] = C.calib(cp, split, runs, B)
            mets[C.bkey(B)], arrs[C.bkey(B)] = m, arr
        asked = np.full((len(vids), 32, 2), -1, dtype=np.int16)          # the first 32 asked intervals per video
        for i, v in enumerate(vids):
            tr = C.qtree.tree(cp.store.T[v])
            for j, n in enumerate(runs[v]["asked"][:32]):
                asked[i, j] = (tr["a"][n], tr["b"][n])
        arrs["asked"] = asked
    else:
        for K in UN_K:
            if K > max_b:
                continue
            allowed = {v: C.uniform_nodes(cp.store.T[v], K) for v in vids}
            runs = run(cp, loaded, model, vids, K, "first", allowed=allowed, ll_weight=lw, plan=None)
            m, arr = C.evaluate(cp, split, runs, K)
            m["calib"] = C.calib(cp, split, runs, K)
            mets[str(K)], arrs[str(K)] = m, arr
    return mets, arrs


def check(cp, trial):
    loaded = cp.load(trial)
    cfg, model, am, chain, w, pri = loaded
    vids = cp.vids["test"]
    t0 = time.time()
    mine = run(cp, loaded, (am3.Single(am, cfg["categories"]), w), vids, 16, "frame_eig_chain")
    t1 = time.time()
    ref = {}
    for vb in batches(cp, vids):
        ref.update(C.cpolicy.run_batch(model, cp.store, vb, am, chain, cp.answers, cfg["categories"], 16, "cpu",
                                       order="frame_eig_chain", plan="wave", prior_weight=w, priors=pri))
    t2 = time.time()
    same = sum(mine[v]["asked"] == ref[v]["asked"] for v in vids)
    dmax = max(float(np.abs(np.asarray(a) - np.asarray(b)).max()) for v in vids
               for a, b in zip(mine[v]["scores"], ref[v]["scores"]) if mine[v]["asked"] == ref[v]["asked"])
    for B in (4, 8, 16):
        m1, _ = C.evaluate(cp, "test", mine, B)
        m2, _ = C.evaluate(cp, "test", ref, B)
        print("K", B, "mixpolicy", [round(m1[k], 6) for k in C.METS], "cpolicy", [round(m2[k], 6) for k in C.METS])
    print(f"check {cp.corpus} {C.trial_name(trial)}: same question sequence in {same}/{len(vids)} videos; "
          f"max |score difference| on those {dmax:.2e}; seconds mixpolicy {t1 - t0:.0f} cpolicy {t2 - t1:.0f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", choices=C.CORPORA, required=True)
    ap.add_argument("--variants", nargs="+", default=[])
    ap.add_argument("--sets", nargs="+", default=["O", "V"], choices=["O", "V", "ALL"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(C.SEEDS))
    ap.add_argument("--splits", nargs="+", default=["test", "val"])
    ap.add_argument("--max-budget", default="32")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--part", default="0/1", help="i/n: this process takes the trials with index % n == i")
    a = ap.parse_args()
    torch.set_num_threads(1)
    max_b = C.FULL if a.max_budget == "full" else int(a.max_budget)
    od = C.OUT / a.corpus
    od.mkdir(parents=True, exist_ok=True)
    pi, pn = (int(x) for x in a.part.split("/"))
    (C.OUT / f"run_{a.tag}_{a.corpus}_{'-'.join(map(str, a.seeds))}_{pi}of{pn}.pid").write_text(str(os.getpid()))
    print("host", socket.gethostname(), datetime.now().astimezone().isoformat(), vars(a), flush=True)
    ts = C.trial_sets(a.corpus)
    trials = []
    for s in a.seeds:
        for name in a.sets:
            assert name != "ALL" or len(ts["ALL"][s]) == 20, (s, len(ts["ALL"][s]))
            for t in (ts[name][s] if name == "ALL" else [ts[name][s]]):
                if (s, t) not in trials:
                    trials.append((s, t))
    trials = [t for i, t in enumerate(trials) if i % pn == pi]
    cp = C.Corpus(a.corpus)
    if a.check:
        for seed, trial in trials[:1]:
            check(cp, trial)
        return
    sfx = "" if max_b == 32 else f"@{a.max_budget}"
    for seed, trial in trials:
        tname = C.trial_name(trial)
        todo = [v for v in a.variants if not (od / f"{tname}__{v}{sfx}.json").exists()]
        if not todo:
            continue
        loaded = cp.load(trial)
        models = {}
        for var in todo:
            parts = var.split(".")
            spec, pol, kish = parts[0], parts[1], len(parts) > 2 and parts[2] == "k"
            assert pol in ("ad", "os", "un") and (len(parts) == 2 or kish), var
            t0 = time.time()
            if spec not in models:
                models[spec] = fits.build(cp, spec, loaded)
            model = models[spec]
            res = {"trial": str(trial.relative_to(C.ROOT)), "seed": seed, "corpus": a.corpus, "variant": var,
                   "host": socket.gethostname(), "created": datetime.now().astimezone().isoformat(),
                   "prior_weight_saved": list(loaded[4]), "prior_weight_used": list(model[1]),
                   "max_budget": a.max_budget, "model": model[0].to_json() if hasattr(model[0], "to_json") else None, "splits": {}}
            arrays = {}
            for sp in a.splits:
                mets, arrs = run_variant(cp, loaded, model, pol, kish, sp, max_b)
                res["splits"][sp] = mets
                if sp == "test":
                    if "asked" in arrs:
                        arrays["asked"] = arrs.pop("asked")
                    for k, (sc, calls, pg) in arrs.items():
                        arrays[f"s{k}"], arrays[f"c{k}"], arrays[f"pg{k}"] = sc, calls, pg
            res["seconds"] = time.time() - t0
            np.savez_compressed(od / f"{tname}__{var}{sfx}.npz", **arrays)
            (od / f"{tname}__{var}{sfx}.json").write_text(json.dumps(res, indent=1) + "\n")
            print(f"{a.corpus} {tname} {var} {res['seconds']:.0f}s | " + " | ".join(
                f"{sp} " + " ".join(f"K={k} {100 * r['pooled_ap']:.1f}/{100 * r['pooled_roc']:.1f}/{100 * r['within_roc']:.1f}"
                                    for k, r in res["splits"][sp].items() if k in ("4", "8", "16", "32", "full"))
                for sp in a.splits), flush=True)
    print("DONE", a.corpus, a.tag, a.seeds, a.part, flush=True)


if __name__ == "__main__":
    main()
