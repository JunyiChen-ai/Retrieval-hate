"""CPU replays on stored revision-7 checkpoints (no training, no VLM call: the cached answers are read) for E1 / E5.

Per corpus and seed, on the checkpoints listed in TRIALS:
  halt        official HALT (cpolicy.run_batch order="frame_eig_chain", plan="wave", stored prior weight) on the
              Reading-O checkpoint of Table 1, one trajectory of up to 512 calls per video (= every queryable node,
              "Full"), validation and test: the three official metrics at K = 1, 2, 4, 8, 16, 32, Full, the mean
              number of calls, the posterior P(G = 1 | answers, X) after K calls for every video (E1 video level),
              and the test scores at K = 8 (checked against runs/20261130_dynamic_query/scores_O).
  node_eig    same checkpoint, plain node-level EIG, greedy (order="eig", stored prior weight), 8 calls, test scores.
  no_c        same checkpoint, official policy with the prior as the network gives it (prior_weight=None, c = 1).
  node_eig on the checkpoints of the paper's "Node EIG" row (best trial per seed of fixed d = 0) and
  r7_c1 on the revision-7 test-selected checkpoints (order="eig", prior_weight=None, first level d kept): the
              paper's "w/o Weight c" row; base = the trial's stored scores_test_fixed8.jsonl.
Scores are rounded to 6 decimals and scored by hc.frame_metrics (the unified evaluator), as in
experiments/20261130_dynamic_query/replay_all.py.
    python experiments/20261212_halt_revision/e1_e5/replay_o.py --corpus hatemm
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
from qtl import cpolicy, data as qdata, policy, qtree                 # noqa: E402
from qtl.backbones import make_model                                  # noqa: E402
from qtl.checkpoint import load_prior_weight, load_trial              # noqa: E402
import hier_evidence_common as hc                                     # noqa: E402

SRC = ROOT / "runs/20261110_prior_weight/search_first_level"
OUT = ROOT / "runs/20261212_halt_revision/e1_e5/replay"
METS = ("pooled_ap", "pooled_roc", "within_roc")
BUDGETS = (1, 2, 4, 8, 16, 32, 512)
SEEDS = (234, 2025, 3407)


def trials_of(corpus):
    """{seed: {trial: [variants]}} from the summaries of the earlier runs (nothing is selected here)."""
    o = json.load(open(ROOT / "runs/20261130_dynamic_query/summary.json"))[corpus]["budgets"]["8"]["O_trials"]
    r7 = json.load(open(SRC / f"summary_{corpus}.json"))["test_selected"]
    f0 = json.load(open(ROOT / f"runs/20261130_per_video_depth/summary_{corpus}.json"))["budgets"]["8"]["fixed0"]
    f0t = dict(zip(f0["seeds_of_trials"], f0["O_trials"]))
    out = {}
    for s in SEEDS:
        d = out.setdefault(s, {})
        d.setdefault(int(o[f"seed{s}"]), []).extend(["halt", "node_eig", "no_c"])
        d.setdefault(int(f0t[f"seed{s}"]), []).append("node_eig")
        d.setdefault(int(r7["trials"][f"seed{s}"]), []).append("r7_c1")
    return {s: {k: sorted(set(v)) for k, v in d.items()} for s, d in out.items()}, r7


def run(model, store, vids, am, chain, answers, cfg, max_calls, device, pri, **kw):
    runs = {}
    for i in range(0, len(vids), 64):
        runs.update(cpolicy.run_batch(model, store, vids[i:i + 64], am, chain, answers, cfg["categories"],
                                      max_calls, device, priors=pri, **kw))
    return runs


def at(runs, vids, B):
    sc, pg, calls = {}, [], []
    for v in vids:
        sv = runs[v]["scores"]
        k = min(B, len(sv) - 1)
        sc[v] = np.round(np.asarray(sv[k], dtype=np.float64), 6)
        pg.append(runs[v]["p_G"][min(k, len(runs[v]["p_G"]) - 1)])
        calls.append(min(B, len(runs[v]["asked"])))
    return sc, np.asarray(pg), float(np.mean(calls))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", choices=("hatemm", "hateclipseg", "dehate"), required=True)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = "cpu"
    od = OUT / a.corpus
    od.mkdir(parents=True, exist_ok=True)
    print("host", socket.gethostname(), datetime.now().astimezone().isoformat(), "corpus", a.corpus, "pid",
          os.getpid(), flush=True)
    plan, r7 = trials_of(a.corpus)
    print("plan", json.dumps(plan), flush=True)
    labels, ids, gt, _ = hc.load_fixed_cohort(a.corpus)
    vids_of = {"val": list(ids["val"]), "test": list(ids["test"])}
    hate = {sp: {v for v in vs if labels[v] == 1} for sp, vs in vids_of.items()}
    qdata.configure_source("soft_both", 8)
    answers, _ = qdata.load_answers(a.corpus, "soft_both")
    store = qdata.Store(a.corpus, vids_of["val"] + vids_of["test"], ["bert"])

    for seed in SEEDS:
        for k, variants in sorted(plan[seed].items()):
            trial = SRC / a.corpus / f"seed{seed}" / f"trial{k}"
            summary, cfg, model, am, chain = load_trial(trial, dev, answers, ids, model_factory=make_model)
            assert int(summary["seed"]) == seed and cfg["answer_source"] == "soft_both"
            w = load_prior_weight(trial)
            assert w is not None
            pri = {}
            with torch.no_grad():
                for v in vids_of["val"] + vids_of["test"]:
                    pri[v] = policy.video_prior_nodes(model, store, v, dev)
            for var in variants:
                out = od / f"seed{seed}_trial{k}_{var}.json"
                if out.exists():
                    continue
                t0 = time.time()
                res = {"corpus": a.corpus, "seed": seed, "trial": str(trial), "variant": var,
                       "host": socket.gethostname(), "created": datetime.now().astimezone().isoformat(),
                       "prior_weight": list(w), "budgets": {}}
                if var == "halt":
                    kw = dict(order="frame_eig_chain", plan="wave", prior_weight=w)
                    budgets, splits = BUDGETS, ("val", "test")
                elif var == "node_eig":
                    kw = dict(order="eig", prior_weight=w)
                    budgets, splits = (8,), ("val", "test")
                elif var == "no_c":
                    kw = dict(order="frame_eig_chain", plan="wave", prior_weight=None)
                    budgets, splits = (8,), ("val", "test")
                else:                                       # r7_c1: c = 1, the first level d of revision 7 kept
                    d = int(summary["fixed"]["8"]["first_level"])
                    assert d == int(r7["d"][f"seed{seed}"])
                    res["first_level"] = d
                    kw = dict(order="eig", prior_weight=None)
                    budgets, splits = (8,), ("val", "test")
                arr = {}
                for sp in splits:
                    vids = vids_of[sp]
                    kws = dict(kw)
                    if var == "r7_c1" and res["first_level"]:
                        kws["first"] = [set(qtree.depth_nodes(store.T[v], min(res["first_level"], 3)).tolist())
                                        for v in vids]
                    if "first" in kws:                      # `first` is per chunk: run chunk by chunk
                        runs = {}
                        for i in range(0, len(vids), 64):
                            runs.update(cpolicy.run_batch(model, store, vids[i:i + 64], am, chain, answers,
                                                          cfg["categories"], max(budgets), dev, priors=pri,
                                                          **{**kws, "first": kws["first"][i:i + 64]}))
                    else:
                        runs = run(model, store, vids, am, chain, answers, cfg, max(budgets), dev, pri, **kws)
                    arr[f"{sp}_vids"] = np.asarray(vids)
                    arr[f"{sp}_label"] = np.asarray([labels[v] for v in vids], dtype=np.int8)
                    arr[f"{sp}_pG0"] = np.asarray([runs[v]["p_G"][0] for v in vids])
                    for B in budgets:
                        sc, pg, calls = at(runs, vids, B)
                        m = hc.frame_metrics(sc, gt[sp], hate[sp])
                        r = res["budgets"].setdefault(str(B), {})
                        r[sp] = {x: float(m[x]) for x in METS}
                        r[f"{sp}_mean_calls"] = calls
                        arr[f"{sp}_pG_{B}"] = pg
                        if sp == "test" and B == 8:
                            hc.write_scores(str(od / f"seed{seed}_trial{k}_{var}_scores_test_fixed8.jsonl"), sc)
                np.savez_compressed(od / f"seed{seed}_trial{k}_{var}.npz", **arr)
                out.write_text(json.dumps(res, indent=1) + "\n")
                m8 = res["budgets"]["8"]["test"]
                print(f"{a.corpus} s{seed} trial{k} {var} {time.time() - t0:.0f}s | b8 test AP {m8['pooled_ap']:.4f} "
                      f"ROC {m8['pooled_roc']:.4f} within {m8['within_roc']:.4f}", flush=True)
    print("DONE", a.corpus, flush=True)


if __name__ == "__main__":
    main()
