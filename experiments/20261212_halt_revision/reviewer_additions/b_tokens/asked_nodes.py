"""[Reviewer additions, part B, step 1] The nodes HALT actually asks at K = 8 on every test video (CPU).

Per corpus: the official seed-234 checkpoint (Reading O of m1/stage_a.py select_trials: the trial with the highest test
(AP + ROC) / 2 at 8 calls of the official policy, from runs/20261130_dynamic_query/replay) is loaded and the official
policy is replayed on the whole test cohort: cpolicy.run_batch, K = 8, order="frame_eig_chain", plan="wave", the
checkpoint's prior weights, answers from the cache (data/vlm_tree/<Corpus>/soft_both_p1*.jsonl) -- the call of
m1/stage_a.py (variant "base") and of e6_latency/halt_policy.py. The asked nodes [a, b) (seconds), in asking order, are
written per video, together with the test metrics of the K = 8 scores (unified evaluator hc.frame_metrics, scores
rounded to 6 decimals as in the official replay) so that the replay can be checked against the official replay file.

    python asked_nodes.py --corpus hatemm --device cpu
Output: runs/20261212_halt_revision/reviewer_additions/b_tokens/asked_<corpus>.json
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import socket
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "20261212_halt_revision" / "m1"))
from qtl import cpolicy, data as qdata, policy                         # noqa: E402
from qtl.backbones import make_model                                  # noqa: E402
from qtl.checkpoint import load_prior_weight, load_trial              # noqa: E402
import hier_evidence_common as hc                                     # noqa: E402
from stage_a import select_trials                                     # noqa: E402  (same experiment, m1/)

OUT = ROOT / "runs" / "20261212_halt_revision" / "reviewer_additions" / "b_tokens"
K = 8
METS = ("pooled_ap", "pooled_roc", "within_roc")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", choices=("hatemm", "hateclipseg", "dehate"), required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    print("host", socket.gethostname(), datetime.now().astimezone().isoformat(), "corpus", a.corpus, flush=True)
    labels, ids, gt, _ = hc.load_fixed_cohort(a.corpus)
    vids = list(ids["test"])
    hate = {v for v in vids if labels[v] == 1}
    qdata.configure_source("soft_both", 8)
    answers, _ = qdata.load_answers(a.corpus, "soft_both")
    trial_s = [t for t, tags in select_trials(a.corpus).items() if "O234" in tags]
    assert len(trial_s) == 1, trial_s
    p = Path(trial_s[0])
    trial = ROOT / p.relative_to(p.parents[5]) if p.is_absolute() else ROOT / p
    summary, cfg, model, am, chain = load_trial(trial, a.device, answers, ids, model_factory=make_model)
    w = load_prior_weight(trial)
    store = qdata.Store(a.corpus, vids, ["bert"])
    pri = {}
    with torch.no_grad():
        for v in vids:
            pri[v] = policy.video_prior_nodes(model, store, v, a.device)
    runs = {}
    for i in range(0, len(vids), 64):
        runs.update(cpolicy.run_batch(model, store, vids[i:i + 64], am, chain, answers, cfg["categories"], K, a.device,
                                      order="frame_eig_chain", plan="wave", prior_weight=w, priors=pri))
    rows, sc = {}, {}
    for v in vids:
        tr = cpolicy._vt(store.T[v]).tr
        asked = [[int(tr["a"][n]), int(tr["b"][n])] for n in runs[v]["asked"]]
        sv = runs[v]["scores"]
        sc[v] = np.round(np.asarray(sv[min(K, len(sv) - 1)], dtype=np.float64), 6)
        rows[v] = {"T": int(store.T[v]), "label": int(labels[v]), "asked": asked}
    m = hc.frame_metrics(sc, gt["test"], hate)
    off = json.loads((ROOT / "runs/20261130_dynamic_query/replay" / a.corpus / "seed234" / f"{trial.name}.json").read_text())
    res = {"corpus": a.corpus, "host": socket.gethostname(), "created": datetime.now().astimezone().isoformat(),
           "trial": str(trial.relative_to(ROOT)), "K": K, "order": "frame_eig_chain", "plan": "wave", "prior_weight": w,
           "test_metrics_K8": {k: float(m[k]) for k in METS},
           "official_replay_test_K8": {k: off["budgets"]["8"]["test"][k] for k in METS},
           "n_videos": len(vids), "mean_calls": float(np.mean([len(r["asked"]) for r in rows.values()])),
           "videos": rows}
    (OUT / f"asked_{a.corpus}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(a.corpus, "videos", len(vids), "mean calls", res["mean_calls"], "test K=8", res["test_metrics_K8"],
          "official", res["official_replay_test_K8"], flush=True)
    print("DONE", a.corpus, flush=True)


if __name__ == "__main__":
    main()
