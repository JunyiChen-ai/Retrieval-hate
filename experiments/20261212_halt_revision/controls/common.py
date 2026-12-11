"""Shared pieces of the reviewer control experiments (README.md): checkpoint selection, loading, batched runs of the
official policy code (cpolicy.run_batch), evaluation. The three main metrics come from the unified evaluator
(hc.frame_metrics, scores rounded to 6 decimals as in experiments/20261130_dynamic_query/replay_all.py). Everything
under "diagnostic" keys (positive-video-only AP, video ROC of P(G = 1 | answers), ECE, NLL, Brier, reliability bins)
is computed here with numpy / sklearn and is NOT evaluator output."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from qtl import cpolicy, data as qdata, policy                         # noqa: E402
from qtl.backbones import make_model                                  # noqa: E402
from qtl.checkpoint import load_prior_weight, load_trial              # noqa: E402
import hier_evidence_common as hc                                     # noqa: E402

METS = ("pooled_ap", "pooled_roc", "within_roc")
SEEDS = (234, 2025, 3407)
CORPORA = ("hatemm", "hateclipseg", "dehate")
FULL = 100000                                                         # budget "full" = every queryable node
OUT = ROOT / "runs/20261212_halt_revision/controls"
N_BINS = 15


def o_trials(corpus):
    """Per seed the official revision-7 checkpoint (tag O<seed>): the trial with the largest test (AP + ROC) at 8
    calls of the official policy among the seed's 20 trials (runs/20261130_dynamic_query/replay), the rule of
    experiments/20261212_halt_revision/m1/stage_a.py select_trials. Returns {seed: (trial directory, the stored test
    metrics at 8 calls)}."""
    out = {}
    for s in SEEDS:
        rs = []
        for f in sorted((ROOT / "runs/20261130_dynamic_query/replay" / corpus / f"seed{s}").glob("trial*.json")):
            r = json.loads(f.read_text())
            rs.append((r["trial"], r["budgets"]["8"]["test"]))
        assert len(rs) == 20, (corpus, s, len(rs))
        best = max(rs, key=lambda t: t[1]["pooled_ap"] + t[1]["pooled_roc"])
        p = Path(best[0])
        out[s] = (ROOT / (p.relative_to(p.parents[5]) if p.is_absolute() else p), best[1])
    return out


class Corpus:
    """Test cohort, cached answers and features of one corpus."""

    def __init__(self, corpus, split="test"):
        self.corpus, self.split = corpus, split
        self.labels, ids, gt, _ = hc.load_fixed_cohort(corpus)
        self.ids = ids
        self.vids = list(ids[split])
        self.gt = gt[split]
        self.hate = {v for v in self.vids if self.labels[v] == 1}
        qdata.configure_source("soft_both", 8)
        self.answers, _ = qdata.load_answers(corpus, "soft_both")
        self.store = qdata.Store(corpus, self.vids, ["bert"])

    def load(self, trial, device):
        """The checkpoint's model, answer model, chain, fitted prior weights (a, b, c) and the backbone priors of the
        split's videos."""
        _, cfg, model, am, chain = load_trial(trial, device, self.answers, self.ids, model_factory=make_model)
        w = load_prior_weight(trial)
        pri = {}
        with torch.no_grad():
            for v in self.vids:
                pri[v] = policy.video_prior_nodes(model, self.store, v, device)
        return cfg, model, am, chain, w, pri


def run_policy(cp, loaded, vids, max_calls, device, per_video=None, **kw):
    """cpolicy.run_batch over `vids` in batches of 64 (videos sorted by length, longest first, to keep the padded
    batches small; the result of a video does not depend on its batch). per_video: {argument name: {video: value}}
    for run_batch arguments that are lists over the batch (allowed, first)."""
    cfg, model, am, chain, w, pri = loaded
    kw.setdefault("prior_weight", w)
    order = sorted(vids, key=lambda v: -cp.store.T[v])
    runs = {}
    for i in range(0, len(order), 64):
        vb = order[i:i + 64]
        extra = {k: [d[v] for v in vb] for k, d in (per_video or {}).items()}
        runs.update(cpolicy.run_batch(model, cp.store, vb, am, chain, cp.answers, cfg["categories"], max_calls, device,
                                      priors=pri, **extra, **kw))
    return runs


def calibration(p, y):
    """Diagnostic, not evaluator. ECE with N_BINS equal-width bins on [0, 1] (sum over bins of the bin's share times
    |mean probability - fraction of positives|), mean negative log-likelihood (probabilities clipped to
    [1e-6, 1 - 1e-6]), Brier score, and the bins themselves (reliability diagram data)."""
    p = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(y, dtype=np.float64)
    idx = np.minimum((p * N_BINS).astype(np.int64), N_BINS - 1)
    cnt = np.bincount(idx, minlength=N_BINS).astype(np.float64)
    sp = np.bincount(idx, weights=p, minlength=N_BINS)
    sy = np.bincount(idx, weights=y, minlength=N_BINS)
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_p = np.where(cnt > 0, sp / cnt, np.nan)
        frac = np.where(cnt > 0, sy / cnt, np.nan)
    return {"ece": float(np.abs(sp - sy).sum() / len(p)),
            "nll": float(-(y * np.log(pc) + (1.0 - y) * np.log1p(-pc)).mean()),
            "brier": float(((p - y) ** 2).mean()), "mean_p": float(p.mean()), "base_rate": float(y.mean()),
            "n": int(len(p)),
            "bins": {"count": [int(c) for c in cnt],
                     "mean_p": [None if np.isnan(x) else float(x) for x in mean_p],
                     "frac_pos": [None if np.isnan(x) else float(x) for x in frac]}}


def evaluate(cp, runs, vids, B):
    """Metrics of the scores after min(B, calls the video received) calls, over `vids`."""
    hate = cp.hate & set(vids)
    sc, raw, calls, pg = {}, {}, [], []
    for v in vids:
        sv = runs[v]["scores"]
        k = min(B, len(sv) - 1)
        raw[v] = np.asarray(sv[k], dtype=np.float64)
        sc[v] = np.round(raw[v], 6)
        calls.append(min(B, len(runs[v]["asked"])))
        pg.append(float(runs[v]["p_G"][k]))
    m = hc.frame_metrics(sc, {v: cp.gt[v] for v in vids}, hate)
    r = {k: (None if m[k] is None else float(m[k])) for k in METS}
    r["mean_calls"] = float(np.mean(calls))
    r["max_calls"] = int(np.max(calls))
    y = np.asarray([cp.labels[v] for v in vids])
    pg = np.asarray(pg)
    ysec = np.concatenate([np.asarray(cp.gt[v]) for v in vids]).astype(np.float64)
    psec = np.concatenate([raw[v] for v in vids])
    d = {"video_roc_pG": float(roc_auc_score(y, pg)) if 0 < y.sum() < len(y) else None,
         "video_ap_pG": float(average_precision_score(y, pg)) if 0 < y.sum() < len(y) else None}
    pos = [v for v in vids if v in hate]
    yp = np.concatenate([np.asarray(cp.gt[v]) for v in pos])
    spos = np.concatenate([sc[v] for v in pos])
    d["pos_only_ap"] = float(average_precision_score(yp, spos))       # pooled AP over hateful videos' seconds only
    d["pos_only_roc"] = float(roc_auc_score(yp, spos))
    d["calib_second"] = calibration(psec, ysec)
    d["calib_video"] = calibration(pg, y)
    r["diagnostic"] = d
    return r


def budget_key(B):
    return "full" if B == FULL else str(B)
