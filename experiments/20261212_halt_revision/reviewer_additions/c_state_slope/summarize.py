"""[Reviewer additions, part C] State-specific vs shared length slope: table from the official-policy replay files
(<root>/<corpus>/seed<s>/trial<k>.json, written by m2/replay.py resp. experiments/20261130_dynamic_query/replay_all.py
with the unified evaluator). No metric is computed here.

Reading (both arms the same): per seed the trial with the highest test (pooled AP + pooled ROC) / 2 at K = 8; the
K = 16 row is the same trial read at K = 16; 3-seed mean and standard deviation (population, ddof = 0) -- the functions
`read` and `agg` of e2_halt_qwen3/summarize.py (same experiment), loaded by path. Also listed: the validation-selected
trial, and the learned state-1 slopes of the selected trials (summary.json "length_slope_fit" of the search).

    python summarize.py
Writes runs/20261212_halt_revision/reviewer_additions/c_state_slope/summary.json.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "runs/20261212_halt_revision/reviewer_additions/c_state_slope"
REF = ROOT / "runs/20261130_dynamic_query/replay"
spec = importlib.util.spec_from_file_location(
    "e2q3_summarize", ROOT / "experiments/20261212_halt_revision/e2_halt_qwen3/summarize.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def main():
    res = {}
    for c in ("hatemm", "hateclipseg", "dehate"):
        for tag, root in (("shared", REF), ("state", RUN / "replay")):
            n = [len(list((root / c / f"seed{s}").glob("trial*.json"))) for s in S.SEEDS]
            if min(n) == 0:
                print(f"{c} [{tag}]: replay files per seed {n} -- not complete, skipped")
                continue
            ps = S.read(root, c)
            res.setdefault(c, {})[tag] = {"root": str(root.relative_to(ROOT)), "per_seed": ps}
            print(f"\n{c} [{tag}] {root.relative_to(ROOT)} | trials per seed {[ps[s]['n_trials'] for s in S.SEEDS]}")
            for pick in ("O", "val"):
                for K in (8, 16):
                    m, sd = S.agg(ps, pick, K)
                    res[c][tag][f"{pick}_K{K}"] = {"mean": dict(zip(S.METS, m.tolist())),
                                                   "std": dict(zip(S.METS, sd.tolist()))}
                    print(f"  {pick:>3} K={K:<2} AP {100 * m[0]:.1f} ± {100 * sd[0]:.1f} | ROC {100 * m[1]:.1f} ± "
                          f"{100 * sd[1]:.1f} | W-AUC {100 * m[2]:.1f} ± {100 * sd[2]:.1f} | trials "
                          f"{[ps[s][pick]['trial'] for s in S.SEEDS]} | per seed AP/ROC/W "
                          + " ; ".join("/".join(f"{100 * ps[s][pick][f'K{K}'][k]:.1f}" for k in S.METS) for s in S.SEEDS))
            if tag == "state":
                for s in S.SEEDS:
                    t = ps[s]["O"]["trial"]
                    f = RUN / "search" / c / f"seed{s}" / t / "summary.json"
                    if f.exists():
                        fit = json.loads(f.read_text())["length_slope_fit"]
                        res[c][tag]["per_seed"][s]["O"]["length_slope_fit"] = fit
                        om = np.asarray(fit["omega"])
                        print(f"  seed {s} {t}: omega_0 {np.round(om[0] - om[0].mean(), 2).tolist()} | omega_1 "
                              f"{np.round(om[1] - om[1].mean(), 2).tolist()}")
        if "shared" in res.get(c, {}) and "state" in res[c]:
            nt = {t: [res[c][t]["per_seed"][s]["n_trials"] for s in S.SEEDS] for t in ("shared", "state")}
            if nt["shared"] != nt["state"]:      # review finding 1: best-of-n is only comparable for equal n
                print(f"  trials per seed differ {nt}: no difference computed (replay unfinished or other budget)")
                res[c]["trial_count_mismatch"] = nt
                continue
            for K in (8, 16):
                d = {k: res[c]["state"][f"O_K{K}"]["mean"][k] - res[c]["shared"][f"O_K{K}"]["mean"][k] for k in S.METS}
                res[c][f"delta_O_K{K}"] = d
                print(f"  state - shared, K={K}: " + " ".join(f"{k} {100 * v:+.1f}" for k, v in d.items()))
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "summary.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
