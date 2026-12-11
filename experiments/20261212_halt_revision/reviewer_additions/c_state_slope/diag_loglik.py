"""[Reviewer additions, part C] Post-hoc diagnostic on test: held-out answer log-likelihood by node length, shared
versus state-specific length slope (CPU; test labels are used only to measure, nothing is fitted or selected here).

Nodes: every cached answer of every test video (all queryable tree nodes, >= 4 s; data/vlm_tree soft_both_p1, binned
into the 8 training-quantile levels as in training). True state of a node from the per-second test labels: z = 1 if
the node contains at least one hateful second, else z = 0 (all nodes of non-hateful videos are z = 0).
Score of a node: log P(o_n | z_n, u_n) under an answer model = log softmax(theta_z + omega_z u_n)[o_n], natural log.
Answer models (theta, omega read from the checkpoint file's "am" entry; the network is not needed):
  shared  the per-seed selected trial of the shared-slope search (runs/20261110_prior_weight/search_first_level; trial
          = highest test (AP + ROC) / 2 at K = 8 in runs/20261130_dynamic_query/replay). Fitted before training on
          training answers, so it is the same table for every trial and seed of a corpus (checked).
  state   the per-seed selected trial of the state-specific search (runs/.../c_state_slope/search, selection from
          .../c_state_slope/replay): theta_1, omega_1 learned jointly; theta_0, omega_0 as in `shared` (checked).
Reported per corpus, seed, true state and length bucket ([4,8), [8,16), [16,32), [32,64), [64,128), >= 128 s; and all):
number of nodes, mean log-likelihood per node under both models, and the difference state - shared. z = 0 nodes get
the same value under both by construction. The roots of hateful videos are listed separately (z = 1 known in training).

    python diag_loglik.py
Output: runs/20261212_halt_revision/reviewer_additions/c_state_slope/diag_loglik.json
"""
from __future__ import annotations

from datetime import datetime
import importlib.util
import json
from pathlib import Path
import socket
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from qtl import data as qdata, qtree                                   # noqa: E402
import hier_evidence_common as hc                                     # noqa: E402

RUN = ROOT / "runs/20261212_halt_revision/reviewer_additions/c_state_slope"
REF_REPLAY = ROOT / "runs/20261130_dynamic_query/replay"
spec = importlib.util.spec_from_file_location(
    "e2q3_summarize", ROOT / "experiments/20261212_halt_revision/e2_halt_qwen3/summarize.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
EDGES = (4, 8, 16, 32, 64, 128)


def bucket(length):
    return int(np.searchsorted(EDGES, length, side="right")) - 1       # 0..5


def bucket_name(i):
    return f"[{EDGES[i]},{EDGES[i + 1]})" if i + 1 < len(EDGES) else f">={EDGES[i]}"


def trial_dir(replay_file):
    """The trial directory named in a replay file (absolute paths of another machine are re-rooted)."""
    p = Path(json.loads((ROOT / replay_file).read_text())["trial"])
    return ROOT / p.relative_to(p.parents[5]) if p.is_absolute() else ROOT / p


def load_am(trial, len_mu, len_sd):
    st = torch.load(trial / "model.pth", map_location="cpu", weights_only=False)["am"]
    am = qtree.AnswerModel(st["theta"].numpy(), len_mu, len_sd, True, 2, [0], st["omega"].numpy())
    am.load_state_dict(st, strict=True)
    return am.eval()


def main():
    res = {"host": socket.gethostname(), "created": datetime.now().astimezone().isoformat(), "corpora": {}}
    for corpus in ("hatemm", "hateclipseg", "dehate"):
        labels, ids, gt, _ = hc.load_fixed_cohort(corpus)
        qdata.configure_source("soft_both", 8)
        answers, _ = qdata.load_answers(corpus, "soft_both")
        loglen = np.log([b - a for v in ids["train"] for (a, b) in answers[v]])
        O, Ln, Z, Rt = [], [], [], []
        for v in ids["test"]:
            y = np.asarray(gt["test"][v]) > 0
            T = max(b for (_, b) in answers[v])
            for (a, b), o in answers[v].items():
                if o is None:
                    continue
                O.append(o)
                Ln.append(b - a)
                Z.append(int(labels[v] == 1 and bool(y[a:b].any())))
                Rt.append(int(labels[v] == 1 and a == 0 and b == T))
        O, Ln, Z, Rt = np.stack(O), np.asarray(Ln, dtype=np.float64), np.asarray(Z), np.asarray(Rt)
        B = np.asarray([bucket(x) for x in Ln])
        groups = [(f"z{z} {bucket_name(i)}", (Z == z) & (B == i)) for z in (0, 1) for i in range(len(EDGES))]
        groups += [("z0 all", Z == 0), ("z1 all", Z == 1), ("z1 hateful roots", Rt == 1), ("all nodes", Z >= 0)]
        ref = S.read(REF_REPLAY, corpus)
        new = S.read(RUN / "replay", corpus)
        assert all(ref[s]["n_trials"] == new[s]["n_trials"] for s in S.SEEDS), "trial counts differ between the arms"
        out = {"n_test_videos": len(ids["test"]), "n_nodes": int(len(O)), "seeds": {}}
        shared0 = None
        for s in S.SEEDS:
            t_sh, t_st = trial_dir(ref[s]["O"]["file"]), trial_dir(new[s]["O"]["file"])
            am_sh = load_am(t_sh, loglen.mean(), loglen.std())
            am_st = load_am(t_st, loglen.mean(), loglen.std())
            assert torch.equal(am_sh.omega[:, 0], am_sh.omega[:, 1]), "the reference trial has one shared slope"
            assert torch.allclose(am_sh.theta[:, 0], am_st.theta[:, 0]) and torch.allclose(am_sh.omega[:, 0], am_st.omega[:, 0])
            if shared0 is None:
                shared0 = am_sh
            assert torch.allclose(shared0.theta, am_sh.theta) and torch.allclose(shared0.omega, am_sh.omega)
            with torch.no_grad():
                ll = {k: am.loglik(torch.as_tensor(O), torch.as_tensor(Ln)).double().numpy()[np.arange(len(O)), 2 * Z]
                      for k, am in (("shared", am_sh), ("state", am_st))}
            rows = {}
            for name, m in groups:
                if m.any():
                    rows[name] = {"n": int(m.sum()), "shared": float(ll["shared"][m].mean()),
                                  "state": float(ll["state"][m].mean()),
                                  "diff": float((ll["state"][m] - ll["shared"][m]).mean())}
            out["seeds"][str(s)] = {"shared_trial": str(t_sh.relative_to(ROOT)), "state_trial": str(t_st.relative_to(ROOT)),
                                    "omega_shared": am_sh.omega[0].tolist(), "omega_state": am_st.omega[0].tolist(),
                                    "theta_shared": am_sh.theta[0].tolist(), "theta_state": am_st.theta[0].tolist(),
                                    "groups": rows}
        names = [n for n, _ in groups if n in out["seeds"][str(S.SEEDS[0])]["groups"]]
        out["mean_over_seeds"] = {}
        for n in names:
            g = [out["seeds"][str(s)]["groups"][n] for s in S.SEEDS]
            d = np.array([x["diff"] for x in g])
            out["mean_over_seeds"][n] = {"n": g[0]["n"], "shared": float(np.mean([x["shared"] for x in g])),
                                         "state": float(np.mean([x["state"] for x in g])),
                                         "diff_mean": float(d.mean()), "diff_std": float(d.std()),
                                         "diff_per_seed": d.tolist()}
            r = out["mean_over_seeds"][n]
            print(f"{corpus:11s} {n:18s} n {r['n']:7d} | shared {r['shared']:.4f} | state {r['state']:.4f} | "
                  f"diff {r['diff_mean']:+.4f} ± {r['diff_std']:.4f}", flush=True)
        res["corpora"][corpus] = out
        (RUN / "diag_loglik.json").write_text(json.dumps(res, indent=1) + "\n")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
