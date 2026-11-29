"""The per-video rule (src/qtl/vpolicy.py, README section 4) on the checkpoints of a finished search: nothing is
retrained; the policy is run with its own code path (vpolicy.first_questions, vpolicy.run) on the cached answers of
the validation and test videos at 1 / 2 / 4 / 8 / 16 / 32 calls under the checkpoint's stored prior weight.

Output <out-root>/<corpus>/seed<seed>/trial<k>.json: per budget the test and validation metrics (hc.frame_metrics,
the unified core evaluator; scores rounded to 6 decimals as in the score files of train.py), the mean number of
calls and the share of videos in tree mode; trial<k>.npz: per test / validation video its length, label, the greedy
first question [a, b) and depth, the prior P(G) and its first level at every budget (diagnostics of README section
5). The numbers must equal those obtained by taking each video's scores from the stored fixed-depth trajectories
(summarize_rule.py reports the largest difference).
    python experiments/20261130_per_video_depth/replay_rule.py --corpus hatemm --seed 234 --device cpu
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
from qtl import data as qdata, policy, qtree, vpolicy                   # noqa: E402
from qtl.backbones import make_model                                    # noqa: E402
from qtl.checkpoint import load_prior_weight, load_trial                # noqa: E402
import hier_evidence_common as hc                                       # noqa: E402

METS = ("pooled_ap", "pooled_roc", "within_roc")
BUDGETS = (1, 2, 4, 8, 16, 32)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", choices=("hatemm", "hateclipseg", "dehate"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--src", default="runs/20261110_prior_weight/search_first_level")
    ap.add_argument("--out-root", default="runs/20261130_per_video_depth/rule")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    od = (ROOT / a.out_root / a.corpus / f"seed{a.seed}").resolve()
    od.mkdir(parents=True, exist_ok=True)
    (od / "run.pid").write_text(str(os.getpid()))
    print("host", socket.gethostname(), datetime.now().astimezone().isoformat(), "src", a.src, flush=True)
    trials = sorted((ROOT / a.src / a.corpus / f"seed{a.seed}").glob("trial*/model.pth"),
                    key=lambda p: int(p.parent.name[5:]))
    assert len(trials) in (5, 20) and (trials[0].parents[1] / "search.DONE").exists(), "the search has not finished"
    labels, ids, gt, _ = hc.load_fixed_cohort(a.corpus)
    vids_of = {"val": list(ids["val"]), "test": list(ids["test"])}
    hate = {sp: {v for v in vs if labels[v] == 1} for sp, vs in vids_of.items()}
    qdata.configure_source("soft_both", 8)
    answers, _ = qdata.load_answers(a.corpus, "soft_both")
    store = qdata.Store(a.corpus, vids_of["val"] + vids_of["test"], ["bert"])
    pri = {}
    plain_prior = policy.video_prior_nodes
    policy.video_prior_nodes = lambda model, store_, v, device: pri[v]   # the backbone runs once per video and trial
    for mp in trials:
        trial = mp.parent
        out = od / f"{trial.name}.json"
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
        res = {"trial": str(trial), "corpus": a.corpus, "seed": a.seed, "host": socket.gethostname(), "src": a.src,
               "created": datetime.now().astimezone().isoformat(), "prior_weight": list(w), "budgets": {}}
        arr = {"budgets": np.asarray(BUDGETS)}
        for sp, vids in vids_of.items():
            fq = vpolicy.first_questions(model, store, vids, am, chain, answers, cfg, a.device, w)
            first = np.full((len(vids), 3), -1, dtype=np.int64)          # a, b, depth of the greedy first question
            for i, v in enumerate(vids):
                if fq[v] is not None:
                    tr = qtree.tree(store.T[v])
                    first[i] = tr["a"][fq[v]], tr["b"][fq[v]], tr["depth"][fq[v]]
            levels = np.zeros((len(vids), len(BUDGETS)), dtype=np.int64)
            calls = np.zeros((len(vids), len(BUDGETS)), dtype=np.int64)
            pg0 = np.zeros(len(vids))
            for bi, B in enumerate(BUDGETS):
                runs, level = vpolicy.run(model, store, vids, am, chain, answers, cfg, B, a.device, w, fq)
                sc = {v: np.round(np.asarray(runs[v]["scores"][-1], dtype=np.float64), 6) for v in vids}
                m = hc.frame_metrics(sc, gt[sp], hate[sp])
                levels[:, bi] = [level[v] for v in vids]
                calls[:, bi] = [len(runs[v]["asked"]) for v in vids]
                pg0 = np.asarray([runs[v]["p_G"][0] for v in vids])
                r = res["budgets"].setdefault(str(B), {})
                r[sp] = {k: float(m[k]) for k in METS}
                r[f"{sp}_mean_calls"] = float(calls[:, bi].mean())
                r[f"{sp}_tree_mode_share"] = float((levels[:, bi] == 0).mean())
            arr.update({f"{sp}_vids": np.asarray(vids), f"{sp}_T": np.asarray([store.T[v] for v in vids]),
                        f"{sp}_label": np.asarray([labels[v] for v in vids], dtype=np.int8), f"{sp}_first": first,
                        f"{sp}_level": levels, f"{sp}_calls": calls, f"{sp}_pG0": pg0})
        np.savez_compressed(od / f"{trial.name}.npz", **arr)
        out.write_text(json.dumps(res, indent=1) + "\n")
        print(a.corpus, a.seed, trial.name, "%.0fs" % (time.time() - t0), "8 calls test",
              [round(res["budgets"]["8"]["test"][k], 4) for k in METS], "tree mode %.2f"
              % res["budgets"]["8"]["test_tree_mode_share"], flush=True)
    print("DONE", a.corpus, a.seed, flush=True)


if __name__ == "__main__":
    main()
