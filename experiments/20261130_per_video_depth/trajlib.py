"""Readers of the stage-A trajectory files (dump_trajectories.py) shared by the analysis scripts of this directory.

A Trial holds one checkpoint's per-video trajectories under every fixed first level. `mix(split, choice, B)` gives
the metrics (hc.frame_metrics, the unified core evaluator; scores rounded to 6 decimals) when video i takes its
scores after B calls from the trajectory of first level choice[i]."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import hier_evidence_common as hc                                       # noqa: E402

METS = ("pooled_ap", "pooled_roc", "within_roc")
SEEDS = ("seed234", "seed2025", "seed3407")
CORPORA = ("hatemm", "hateclipseg", "dehate")
TRAJ = ROOT / "runs/20261130_per_video_depth/traj"
SEARCH = ROOT / "runs/20261110_prior_weight/search_first_level"


class Trial:
    def __init__(self, corpus, seed, k, traj=TRAJ, search=SEARCH):
        self.corpus, self.seed, self.k = corpus, seed, int(k)
        self.z = np.load(Path(traj) / corpus / seed / f"trial{k}.npz")
        self.summary = json.loads((Path(search) / corpus / seed / f"trial{k}" / "summary.json").read_text())
        self.budgets = [int(b) for b in self.z["budgets"]]
        self.c = float(self.z["abc"][2])
        self._cache = {}

    def split(self, sp):
        if sp not in self._cache:
            z = self.z
            T = z[f"{sp}_T"].astype(np.int64)
            off = np.concatenate([[0], np.cumsum(T)])
            vids = [str(v) for v in z[f"{sp}_vids"]]
            gt_all = z[f"{sp}_gt"]
            self._cache[sp] = dict(
                T=T, off=off, vids=vids, label=z[f"{sp}_label"].astype(int), g=z[f"{sp}_g"], s=z[f"{sp}_s"],
                gt={v: gt_all[off[i]:off[i + 1]] for i, v in enumerate(vids)},
                hate={v for v, y in zip(vids, z[f"{sp}_label"]) if y == 1}, scores={})
        return self._cache[sp]

    def scores(self, sp, d):
        S = self.split(sp)
        if d not in S["scores"]:
            S["scores"][d] = np.round(self.z[f"{sp}_d{d}_scores"].astype(np.float64), 6)
        return S["scores"][d]

    def arr(self, sp, d, name):
        return self.z[f"{sp}_d{d}_{name}"]

    def max_depth(self, B):
        return int(np.floor(np.log2(B))) if B >= 1 else 0

    def mix(self, sp, choice, B):
        """choice: (n,) first level per video (or one int for all)."""
        S = self.split(sp)
        bi = self.budgets.index(int(B))
        choice = np.broadcast_to(np.asarray(choice, dtype=np.int64), (len(S["vids"]),))
        sc = {}
        for d in np.unique(choice):
            sd = self.scores(sp, int(d))[bi]
            for i in np.where(choice == d)[0]:
                sc[S["vids"][i]] = sd[S["off"][i]:S["off"][i + 1]]
        m = hc.frame_metrics(sc, S["gt"], S["hate"])
        return np.array([float(m[k]) for k in METS])

    def calls(self, sp, choice, B):
        S = self.split(sp)
        choice = np.broadcast_to(np.asarray(choice, dtype=np.int64), (len(S["vids"]),))
        n = np.zeros(len(choice))
        for d in np.unique(choice):
            a = self.arr(sp, int(d), "asked")[:, :B, 0]
            n[choice == d] = (a[choice == d] >= 0).sum(1)
        return n

    def validated(self, B):
        """Revision 7: the depth chosen on validation at budget B, as stored by the search."""
        return int(self.summary["fixed"][str(B)]["first_level"])

    def stored(self, B, d=None):
        F = self.summary["fixed"][str(B)]
        r = F["test"] if d is None else F["depths"][str(d)]["test"]
        return np.array([float(r[k]) for k in METS])


def load(corpus, traj=TRAJ):
    out = {}
    for seed in SEEDS:
        files = sorted((Path(traj) / corpus / seed).glob("trial*.npz"), key=lambda p: int(p.stem[5:]))
        for p in files:
            out[(seed, int(p.stem[5:]))] = Trial(corpus, seed, int(p.stem[5:]), traj)
    return out


def g3(v):
    return " / ".join(("%.3f" % x).replace("0.", ".", 1) if 0 <= x < 1 else "%.3f" % x for x in v)


def f3(v):
    return " / ".join("%+.3f" % x for x in v)


def readings(trials, value, ref_obj=None):
    """value: {(seed, k): (3,) metrics}. Returns the three readings of README section 1:
    S = mean over the revision-7 test-selected trials (ref_obj: {(seed, k): objective of revision 7}),
    O = mean over each seed's own best trial by AP + ROC, A = mean over all trials."""
    keys = list(value)
    seeds = sorted({k[0] for k in keys})
    own = [max((k for k in keys if k[0] == s), key=lambda k: value[k][0] + value[k][1]) for s in seeds]
    out = {"O": np.mean([value[k] for k in own], 0), "A": np.mean([value[k] for k in keys], 0),
           "O_trials": [k[1] for k in own], "O_std": np.std([value[k] for k in own], 0), "seeds": seeds}
    if ref_obj is not None:
        sel = [max((k for k in keys if k[0] == s), key=lambda k: ref_obj[k]) for s in seeds]
        out["S"] = np.mean([value[k] for k in sel], 0)
        out["S_std"] = np.std([value[k] for k in sel], 0)
        out["S_trials"] = [k[1] for k in sel]
    return out


def rule_levels(trial, sp, B):
    """First level per video under the rule of README section 4 (qtl.vpolicy.first_level), from the first asked node
    of the stored greedy trajectory (first level 0)."""
    from qtl import qtree, vpolicy
    S = trial.split(sp)
    a0 = trial.arr(sp, 0, "asked")[:, 0]
    out = np.zeros(len(S["vids"]), dtype=np.int64)
    for i, T in enumerate(S["T"]):
        node = None if a0[i, 0] < 0 else qtree.tree(int(T))["index"][(int(a0[i, 0]), int(a0[i, 1]))]
        out[i] = vpolicy.first_level(int(T), node, B)
    return out


def first_question(trial, sp):
    """Length (seconds) and tree depth of each video's greedy first question (-1 when the video has none)."""
    from qtl import qtree
    S = trial.split(sp)
    a0 = trial.arr(sp, 0, "asked")[:, 0]
    L = np.where(a0[:, 0] >= 0, a0[:, 1] - a0[:, 0], -1).astype(np.int64)
    dep = np.array([int(qtree.tree(int(T))["depth"][qtree.tree(int(T))["index"][(int(a), int(b))]]) if a >= 0 else -1
                    for T, (a, b) in zip(S["T"], a0)], dtype=np.int64)
    return L, dep


def sweep_cap(T, B, lmin):
    """Deepest level d <= floor(log2 B) whose windows are all at least lmin seconds long (0 when none)."""
    D = int(np.floor(np.log2(B))) if B >= 1 else 0
    d = np.zeros(len(T), dtype=np.int64)
    for k in range(1, D + 1):
        d = np.where(np.floor(np.asarray(T) / 2.0 ** k) >= lmin, k, d)
    return d
