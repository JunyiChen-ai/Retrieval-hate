"""E5 (3): validation (and test) K-scaling curves of the official HALT policy, K in {1, 2, 4, 8, 16, 32, Full}.

Two sets of checkpoints, three metrics (official evaluator, through hc.frame_metrics in the replays):
  O    the three checkpoints behind Table 1 (Reading O: per seed the trial with the best test AP + ROC at K = 8 among
       the 20 revision-7 trials); K = 1 ... 32 and Full (every queryable node, 512-call cap) from replay_o.py
       (runs/20261212_halt_revision/e1_e5/replay/<corpus>/seed<s>_trial<k>_halt.json); K <= 32 is cross-checked
       against the earlier GPU replay (runs/20261130_dynamic_query/replay/<corpus>/seed<s>/trial<k>.json).
  A    all 60 revision-7 checkpoints per corpus (no selection of any kind), K = 1 ... 32, from the earlier replay.
  V    per seed the trial with the best VALIDATION AP + ROC at K = 8 (a selection that uses no test data), its
       validation and test curves, K = 1 ... 32, from the earlier replay.
    python experiments/20261212_halt_revision/e1_e5/e5_kcurve.py
Output runs/20261212_halt_revision/e1_e5/e5_kcurve.json
"""
from __future__ import annotations

import json
import socket
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C                                         # noqa: E402

OLD = C.ROOT / "runs/20261130_dynamic_query/replay"
NEW = C.OUT / "replay"
MK = ("pooled_ap", "pooled_roc", "within_roc")
KS = ("1", "2", "4", "8", "16", "32")


def vec(d):
    return [d[k] for k in MK]


def curve(js, ks, split):
    a = np.array([[vec(j["budgets"][k][split]) for k in ks] for j in js])       # (n, K, 3)
    calls = np.array([[j["budgets"][k][f"{split}_mean_calls"] for k in ks] for j in js]).mean(0)
    return {"K": ["Full" if k == "512" else int(k) for k in ks], "mean": a.mean(0).tolist(),
            "sd": (a.std(0, ddof=1) if len(js) > 1 else np.zeros_like(a[0])).tolist(), "mean_calls": calls.tolist(),
            "n_checkpoints": len(js)}


def reading(cv):
    """Where the validation curve peaks and what the next doubling of K buys."""
    m = np.array(cv["mean"])
    out = {}
    for mi, name in enumerate(C.METS):
        k = cv["K"]
        i8 = k.index(8)
        out[name] = {"argmax_K": k[int(np.argmax(m[:, mi]))], "at_K8": float(m[i8, mi]),
                     "max": float(m[:, mi].max()), "K8_minus_max": float(m[i8, mi] - m[:, mi].max()),
                     "gain_4_to_8": float(m[i8, mi] - m[i8 - 1, mi]), "gain_8_to_16": float(m[i8 + 1, mi] - m[i8, mi]),
                     "gain_16_to_32": float(m[i8 + 2, mi] - m[i8 + 1, mi]),
                     "monotone_1_to_8": bool(np.all(np.diff(m[:i8 + 1, mi]) >= 0))}
    return out


def main():
    print("host", socket.gethostname(), datetime.now().astimezone().isoformat(), "e5_kcurve", flush=True)
    o_trials = json.load(open(C.ROOT / "runs/20261130_dynamic_query/summary.json"))
    res = {}
    for c in C.CORPORA:
        ot = o_trials[c]["budgets"]["8"]["O_trials"]
        new = [json.load(open(NEW / c / f"seed{s}_trial{ot[f'seed{s}']}_halt.json")) for s in C.SEEDS]
        old = {s: [json.load(open(OLD / c / f"seed{s}" / f"trial{k}.json")) for k in range(20)] for s in C.SEEDS}
        chk = max(abs(n["budgets"][k][sp][m] - old[s][ot[f"seed{s}"]]["budgets"][k][sp][m])
                  for n, s in zip(new, C.SEEDS) for k in KS for sp in ("val", "test") for m in MK)
        vt = {s: max(range(20), key=lambda k: old[s][k]["budgets"]["8"]["val"]["pooled_ap"]
                     + old[s][k]["budgets"]["8"]["val"]["pooled_roc"]) for s in C.SEEDS}
        r = {"O_trials": ot, "V_trials": {f"seed{s}": vt[s] for s in C.SEEDS},
             "cpu_replay_vs_gpu_replay_max_abs_diff_K_le_32": chk}
        for sp in ("val", "test"):
            r[f"O_{sp}"] = curve(new, KS + ("512",), sp)
            r[f"A_{sp}"] = curve([j for s in C.SEEDS for j in old[s]], KS, sp)
            r[f"V_{sp}"] = curve([old[s][vt[s]] for s in C.SEEDS], KS, sp)
        r["validation_reading"] = {x: reading(r[f"{x}_val"]) for x in ("O", "A", "V")}
        res[c] = r
        print(f"\n== {c}  CPU replay vs earlier GPU replay, K <= 32: max abs diff {chk:.2e}; O trials {ot}; "
              f"V trials {r['V_trials']}")
        for x in ("O", "A", "V"):
            for sp in ("val", "test"):
                cv = r[f"{x}_{sp}"]
                print("  %s %-4s " % (x, sp) + " | ".join(
                    "K=%s %.1f/%.1f/%.1f" % (k, *(100 * np.array(v))) for k, v in zip(cv["K"], cv["mean"])))
            print("     val argmax K: " + ", ".join("%s %s (K8 - max %+.1f; 8->16 %+.1f)" % (
                m, d["argmax_K"], 100 * d["K8_minus_max"], 100 * d["gain_8_to_16"])
                for m, d in r["validation_reading"][x].items()))
    C.dump(C.OUT / "e5_kcurve.json", res)


if __name__ == "__main__":
    main()
