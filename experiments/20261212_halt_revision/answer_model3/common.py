"""Shared pieces of the three-state / per-video-class answer model study (README.md): corpus data (validation and
test cohorts, cached answers, backbone priors), trial sets (O, V, all 60), node states from the per-second labels,
evaluation. The three main metrics come from the unified evaluator (hc.frame_metrics, scores rounded to 6 decimals
as in experiments/20261130_dynamic_query/replay_all.py); everything else is a numpy / sklearn diagnostic.

Copied helpers (experiments do not import each other): trial selection = m1/stage_a.py select_trials and
adaptive_policy/ap_common.py trial_sets; uniform_nodes = controls/run_controls.py; evaluate = controls/common.py."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from qtl import cpolicy, ctree, data as qdata, policy, qtree          # noqa: E402,F401
from qtl.backbones import make_model                                  # noqa: E402
from qtl.checkpoint import load_prior_weight, load_trial              # noqa: E402
import hier_evidence_common as hc                                     # noqa: E402

METS = ("pooled_ap", "pooled_roc", "within_roc")
SEEDS = (234, 2025, 3407)
CORPORA = ("hatemm", "hateclipseg", "dehate")
FULL = 100000
BUDGETS = (1, 2, 4, 8, 16, 32, FULL)
OUT = ROOT / "runs/20261212_halt_revision/answer_model3"
SRC = ROOT / "runs/20261110_prior_weight/search_first_level"
REPLAY = ROOT / "runs/20261130_dynamic_query/replay"


def bkey(B):
    return "full" if B == FULL else str(B)


def trial_sets(corpus):
    """{"O": {seed: trial dir}, "V": {seed: trial dir}, "ALL": {seed: [20 trial dirs]}}. O / V: per seed the trial with
    the largest test / validation (AP + ROC) at 8 calls of the official policy among the seed's 20 trials
    (runs/20261130_dynamic_query/replay)."""
    out = {"O": {}, "V": {}, "ALL": {}}
    for s in SEEDS:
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
        # 20 per seed where all checkpoints are on the host (uoa-lab1); replay.py asserts it when ALL is used
    return out


def trial_name(trial):
    return f"{trial.parent.name}_{trial.name}"                        # seed<s>_trial<k>


class Corpus:
    """Cohorts, labels, cached answers (8 levels of soft_both) and features of the validation and test videos."""

    def __init__(self, corpus, features=True):
        self.corpus = corpus
        self.labels, self.ids, gt, _ = hc.load_fixed_cohort(corpus)
        self.vids = {sp: list(self.ids[sp]) for sp in ("val", "test")}
        self.gt = gt                                                  # {"val": {v: (T,)}, "test": ...}
        self.hate = {sp: {v for v in vs if self.labels[v] == 1} for sp, vs in self.vids.items()}
        qdata.configure_source("soft_both", 8)
        self.answers, self.T_ans = qdata.load_answers(corpus, "soft_both")
        loglen = np.log([b - a for v in self.ids["train"] for (a, b) in self.answers[v]])
        self.len_mu, self.len_sd = float(loglen.mean()), float(loglen.std())   # = checkpoint.load_trial
        self.store = qdata.Store(corpus, self.vids["val"] + self.vids["test"], ["bert"]) if features else None

    def T(self, v):
        return self.store.T[v] if (self.store is not None and v in self.store.T) else int(self.T_ans[v])

    def load(self, trial, device="cpu"):
        """The checkpoint's cfg, model, answer table, chain, prior weights (a, b, c) and the backbone priors of the
        validation and test videos."""
        _, cfg, model, am, chain = load_trial(trial, device, self.answers, self.ids, model_factory=make_model)
        assert abs(am.len_mu - self.len_mu) < 1e-9 and abs(am.len_sd - self.len_sd) < 1e-9
        w = load_prior_weight(trial)
        pri = {}
        with torch.no_grad():
            for v in self.vids["val"] + self.vids["test"]:
                pri[v] = policy.video_prior_nodes(model, self.store, v, device)
        return cfg, model, am, chain, w, pri

    def u(self, length):
        return (np.log(np.asarray(length, dtype=np.float64)) - self.len_mu) / self.len_sd

    def video_rows(self, v, split=None):
        """The answered queryable nodes of one video: levels o (n,), standardised log lengths u (n,), bounds a, b and,
        when `split` is "val" or "test", the node states from the per-second labels (0 = non-hateful video,
        1 = hateful video and no hateful second in the node, 2 = at least one hateful second); else None."""
        T = self.T(v)
        o, a_, b_ = [], [], []
        for (a, b), ans in self.answers[v].items():
            if ans is None or b - a < qtree.F_FRAMES or b > T:
                continue
            o.append(int(np.asarray(ans)[0])); a_.append(a); b_.append(b)
        o, a_, b_ = np.asarray(o, dtype=np.int64), np.asarray(a_, dtype=np.int64), np.asarray(b_, dtype=np.int64)
        st = None
        if split is not None:
            if self.labels[v] != 1:
                st = np.zeros(len(o), dtype=np.int64)
            else:
                cy = np.concatenate([[0.0], np.cumsum(np.asarray(self.gt[split][v], dtype=np.float64))])
                st = np.where(cy[b_] - cy[a_] > 0, 2, 1).astype(np.int64)
        return {"o": o, "u": self.u(b_ - a_) if len(o) else np.zeros(0), "a": a_, "b": b_, "state": st, "T": T}


def uniform_nodes(T, K):
    """Uniform + Tree question set of a video of T seconds for budget K (a power of two): the 2^d = K equal-length
    disjoint windows that are the tree's nodes of depth d = log2 K; when some of them are shorter than the 4 s a
    question needs, the deepest shallower depth whose nodes are all queryable (qtree.depth_nodes)."""
    d = int(round(np.log2(K)))
    assert 2 ** d == K
    tr = qtree.tree(T)
    nodes = [int(n) for n in qtree.depth_nodes(T, min(d, int(tr["depth"].max())))]
    return [n for n in nodes if tr["queryable"][n]]


def evaluate(cp, split, runs, B):
    """Evaluator metrics of the scores after min(B, calls the video received) calls, and the arrays the paired
    bootstrap needs (scores as the evaluator saw them, in the order of cp.vids[split])."""
    vids = cp.vids[split]
    sc, calls, pg = {}, [], []
    for v in vids:
        sv = runs[v]["scores"]
        k = min(B, len(sv) - 1)
        sc[v] = np.round(np.asarray(sv[k], dtype=np.float64), 6)
        calls.append(min(B, len(runs[v]["asked"])))
        pg.append(float(runs[v]["p_G"][k]))
    m = hc.frame_metrics(sc, {v: cp.gt[split][v] for v in vids}, cp.hate[split])
    r = {k: (None if m[k] is None else float(m[k])) for k in METS}
    r["mean_calls"] = float(np.mean(calls))
    arr = (np.concatenate([np.rint(sc[v] * 1e6).astype(np.int32) for v in vids]),
           np.asarray(calls, dtype=np.int16), np.asarray(pg, dtype=np.float32))
    return r, arr


def calib(cp, split, runs, B):
    """Diagnostic (not evaluator): per-second NLL and logistic recalibration slope of the scores, video NLL of P(G)."""
    from sklearn.linear_model import LogisticRegression
    vids = cp.vids[split]
    p, y, pg, yv = [], [], [], []
    for v in vids:
        k = min(B, len(runs[v]["scores"]) - 1)
        p.append(np.asarray(runs[v]["scores"][k], dtype=np.float64))
        y.append(np.asarray(cp.gt[split][v], dtype=np.float64))
        pg.append(runs[v]["p_G"][k]); yv.append(cp.labels[v])
    p, y = np.clip(np.concatenate(p), 1e-6, 1 - 1e-6), np.concatenate(y)
    pg, yv = np.clip(np.asarray(pg), 1e-6, 1 - 1e-6), np.asarray(yv, dtype=np.float64)
    lg = (np.log(p) - np.log1p(-p))[:, None]
    slope = float(LogisticRegression(C=1e6, max_iter=1000).fit(lg, y).coef_[0, 0])
    return {"sec_nll": float(-(y * np.log(p) + (1 - y) * np.log1p(-p)).mean()), "sec_slope": slope,
            "video_nll": float(-(yv * np.log(pg) + (1 - yv) * np.log1p(-pg)).mean())}
