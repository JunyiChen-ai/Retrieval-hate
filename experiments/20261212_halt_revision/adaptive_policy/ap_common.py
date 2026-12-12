"""Shared pieces of the adaptive-policy study (README.md): trial sets (O, V, all 60), the replay of one policy on one
checkpoint, storage of per-second scores for the paired bootstrap. Checkpoint loading, batched cpolicy.run_batch and
the evaluation (hc.frame_metrics, scores rounded to 6 decimals) are the controls' code
(experiments/20261212_halt_revision/controls/common.py, same experiment), so the baselines here are the controls'
baselines."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "controls"))
import common as C                                                    # noqa: E402
import run_controls as RC                                             # noqa: E402  (uniform_nodes, OneShot)
from common import cpolicy                                            # noqa: E402
from qtl import ctree, qtree                                          # noqa: E402,F401

OUT = C.ROOT / "runs/20261212_halt_revision/adaptive_policy"
SRC = C.ROOT / "runs/20261110_prior_weight/search_first_level"
REPLAY = C.ROOT / "runs/20261130_dynamic_query/replay"
KS = (4, 8, 16)


def trial_sets(corpus):
    """{"O": {seed: trial dir}, "V": {seed: trial dir}, "ALL": {seed: [20 trial dirs]}}. O / V: per seed the trial with
    the largest test / validation (AP + ROC) at 8 calls of the official policy among the seed's 20 trials
    (runs/20261130_dynamic_query/replay), the rule of m1/stage_a.py select_trials and controls/common.py o_trials."""
    out = {"O": {}, "V": {}, "ALL": {}}
    for s in C.SEEDS:
        rs = []
        for f in sorted((REPLAY / corpus / f"seed{s}").glob("trial*.json")):
            r = json.loads(f.read_text())
            rs.append((Path(r["trial"]).name, r["budgets"]["8"]))
        assert len(rs) == 20, (corpus, s, len(rs))
        for tag, sp in (("O", "test"), ("V", "val")):
            best = max(rs, key=lambda t: t[1][sp]["pooled_ap"] + t[1][sp]["pooled_roc"])
            out[tag][s] = SRC / corpus / f"seed{s}" / best[0]
        out["ALL"][s] = sorted((p.parent for p in (SRC / corpus / f"seed{s}").glob("trial*/model.pth")),
                               key=lambda p: int(p.name[5:]))
        assert len(out["ALL"][s]) == 20
    return out


def trial_name(trial):
    return f"{trial.parent.name}_{trial.name}"                        # seed<s>_trial<k>


def strip(m):
    """Metrics of C.evaluate without the reliability bins (small files)."""
    m = dict(m)
    d = dict(m.get("diagnostic", {}))
    for k in ("calib_second", "calib_video"):
        if k in d:
            d[k] = {a: b for a, b in d[k].items() if a != "bins"}
    m["diagnostic"] = d
    return m


def pack(cp, runs, B):
    """Arrays of one budget for the bootstrap: the scores the evaluator saw (rounded to 6 decimals, stored as
    integers of 1e-6), calls and P(G = 1) per video, in the order of cp.vids."""
    sc, calls, pg = [], [], []
    for v in cp.vids:
        sv = runs[v]["scores"]
        k = min(B, len(sv) - 1)
        sc.append(np.rint(np.round(np.asarray(sv[k], dtype=np.float64), 6) * 1e6).astype(np.int32))
        calls.append(min(B, len(runs[v]["asked"])))
        pg.append(float(runs[v]["p_G"][k]))
    return np.concatenate(sc), np.asarray(calls, dtype=np.int16), np.asarray(pg, dtype=np.float32)


def asked_array(cp, runs, B):
    """(videos, B, 2) the asked intervals in order, -1 where the video got fewer calls."""
    out = np.full((len(cp.vids), B, 2), -1, dtype=np.int16)
    for i, v in enumerate(cp.vids):
        tr = qtree.tree(cp.store.T[v])
        for j, n in enumerate(runs[v]["asked"][:B]):
            out[i, j] = (tr["a"][n], tr["b"][n])
    return out
