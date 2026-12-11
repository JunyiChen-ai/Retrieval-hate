"""[M2] replay of the official HALT policy (cpolicy.run_batch order="frame_eig_chain", plan="wave") on the
checkpoints of a sparse-training search, as experiments/20261130_dynamic_query/replay_all.py does on the revision-7
checkpoints. The answers are loaded with the trial's own sparse training nodes (data.sparse_keys) so that the level
edges and the length standardisation are those of training; validation / test videos keep the full cache (the policy
reads only the nodes it asks). One 32-call trajectory per video gives budgets 1..32; unified evaluator, scores
rounded to 6 decimals."""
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
from qtl import cpolicy, data as qdata, policy                         # noqa: E402
from qtl.backbones import make_model                                  # noqa: E402
from qtl.checkpoint import load_prior_weight, load_trial              # noqa: E402
import hier_evidence_common as hc                                     # noqa: E402

METS = ("pooled_ap", "pooled_roc", "within_roc")
BUDGETS = (1, 2, 4, 8, 16, 32)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", choices=("hatemm", "hateclipseg", "dehate"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--src", required=True, help="search root, e.g. runs/20261212_halt_revision/m2/tc8/search")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    od = (ROOT / a.out_root / a.corpus / f"seed{a.seed}").resolve()
    od.mkdir(parents=True, exist_ok=True)
    (od / "run.pid").write_text(str(os.getpid()))
    print("host", socket.gethostname(), datetime.now().astimezone().isoformat(), a.corpus, a.seed, flush=True)
    sd = ROOT / a.src / a.corpus / f"seed{a.seed}"
    trials = sorted(sd.glob("trial*/model.pth"), key=lambda p: int(p.parent.name[5:]))
    assert (sd / "search.DONE").exists() and len(trials) == json.loads((sd / "budget.json").read_text())["n_trials"]
    labels, ids, gt, _ = hc.load_fixed_cohort(a.corpus)
    vids_of = {"val": list(ids["val"]), "test": list(ids["test"])}
    hate = {sp: {v for v in vs if labels[v] == 1} for sp, vs in vids_of.items()}
    cfg0 = json.loads((trials[0].parent / "summary.json").read_text())["cfg"]
    source = cfg0.get("answer_source", "soft_both")       # the search's own answer cache (e2_halt_qwen3: soft_both_q3)
    assert qdata.is_soft(source) and not qdata.is_soft5(source) and int(cfg0.get("soft_levels", 8)) == 8
    qdata.configure_source(source, 8)
    keep = None
    if int(cfg0.get("train_calls", 0)) > 0:
        keep = qdata.sparse_keys(a.corpus, source, ids["train"], int(cfg0["train_calls"]), a.seed)
    answers, _ = qdata.load_answers(a.corpus, source, keep=keep)
    store = qdata.Store(a.corpus, vids_of["val"] + vids_of["test"], ["bert"])
    for mp in trials:
        trial = mp.parent
        out = od / f"{trial.name}.json"
        if out.exists():
            continue
        t0 = time.time()
        summary, cfg, model, am, chain = load_trial(trial, a.device, answers, ids, model_factory=make_model)
        assert int(summary["seed"]) == a.seed and int(cfg.get("train_calls", 0)) == int(cfg0.get("train_calls", 0))
        assert cfg["answer_source"] == source
        w = load_prior_weight(trial)
        assert w is not None
        pri = {}
        with torch.no_grad():
            for v in vids_of["val"] + vids_of["test"]:
                pri[v] = policy.video_prior_nodes(model, store, v, a.device)
        res = {"trial": str(trial.relative_to(ROOT)), "corpus": a.corpus, "seed": a.seed,
               "host": socket.gethostname(), "created": datetime.now().astimezone().isoformat(),
               "prior_weight": list(w), "train_calls": int(cfg.get("train_calls", 0)),
               "val_calls": int(cfg.get("val_calls", 0)), "vlm_calls": summary.get("vlm_calls"),
               "answer_source": source,
               "order": "frame_eig_chain", "plan": "wave", "budgets": {}}
        for sp, vids in vids_of.items():
            runs = {}
            for i in range(0, len(vids), 64):
                runs.update(cpolicy.run_batch(model, store, vids[i:i + 64], am, chain, answers, cfg["categories"],
                                              max(BUDGETS), a.device, order="frame_eig_chain", plan="wave",
                                              prior_weight=w, priors=pri))
            for B in BUDGETS:
                sc = {v: np.round(np.asarray(runs[v]["scores"][min(B, len(runs[v]["scores"]) - 1)],
                                             dtype=np.float64), 6) for v in vids}
                m = hc.frame_metrics(sc, gt[sp], hate[sp])
                r = res["budgets"].setdefault(str(B), {})
                r[sp] = {k: float(m[k]) for k in METS}
                r[f"{sp}_mean_calls"] = float(np.mean([min(B, len(runs[v]["asked"])) for v in vids]))
            if sp == "test":
                np.savez_compressed(od / f"{trial.name}_test_scores_b8.npz", **{
                    v: np.round(np.asarray(runs[v]["scores"][min(8, len(runs[v]["scores"]) - 1)]), 6) for v in vids})
        out.write_text(json.dumps(res, indent=1) + "\n")
        m8 = res["budgets"]["8"]["test"]
        print(f"{a.corpus} s{a.seed} {trial.name} {time.time() - t0:.0f}s | b8 test AP {m8['pooled_ap']:.4f} "
              f"ROC {m8['pooled_roc']:.4f} within {m8['within_roc']:.4f}", flush=True)
    print("DONE", a.corpus, a.seed, flush=True)


if __name__ == "__main__":
    main()
