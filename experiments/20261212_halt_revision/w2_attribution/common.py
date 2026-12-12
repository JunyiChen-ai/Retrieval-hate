"""Shared pieces of the W2 attribution experiments (README.md): trial selection, node states from the per-second
labels, strata, resampled answer sets (experiment A), calibration and asked-node statistics (experiments B, D).

Per-second labels are used here for DIAGNOSIS only (node states for the resampling and for the statistics); they never
enter the policy, the posterior or the checkpoint. The three main metrics come from the unified evaluator
(hc.frame_metrics, scores rounded to 6 decimals as in experiments/20261212_halt_revision/m1/stage_a.py). Calibration,
residual correlations and coverage are numpy diagnostics, not evaluator output.

select_trials, the kish weight and the calibration bins are copies of the small helpers of m1/stage_a.py and
controls/common.py (experiment directories do not import each other)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from qtl import qtree                                                 # noqa: E402

METS = ("pooled_ap", "pooled_roc", "within_roc")
BUDGETS = (1, 2, 4, 8, 16, 32, 64, 100000)                            # 100000 = full tree
SEEDS = (234, 2025, 3407)
CORPORA = ("hatemm", "hateclipseg", "dehate")
OUT = ROOT / "runs/20261212_halt_revision/w2_attribution"
N_BINS = 15
N_RESAMPLE = 5
LEN_BINS = ("4-7", "8-15", "16-31", "32-63", "64-127", "128+")
FRAC_BINS = ("(0,.25]", "(.25,.5]", "(.5,.75]", "(.75,1]")
MIN_STRATUM = 20                                                      # A1: a state-2 stratum smaller than this drops its fraction bin


def budget_key(B):
    return "full" if B == 100000 else str(B)


def select_trials(corpus):
    """{trial directory (as stored): [tags]}; O<seed> = the seed's trial with the largest test (AP + ROC) at 8 calls
    of the official policy, V<seed> = the same on validation (runs/20261130_dynamic_query/replay). Copy of
    m1/stage_a.py select_trials."""
    sel = {}
    for s in SEEDS:
        rs = []
        for f in sorted((ROOT / "runs/20261130_dynamic_query/replay" / corpus / f"seed{s}").glob("trial*.json")):
            r = json.loads(f.read_text())
            rs.append((r["trial"], r["budgets"]["8"]))
        assert len(rs) == 20, (corpus, s, len(rs))
        for tag, sp in (("O", "test"), ("V", "val")):
            best = max(rs, key=lambda t: t[1][sp]["pooled_ap"] + t[1][sp]["pooled_roc"])
            sel.setdefault(best[0], []).append(f"{tag}{s}")
    return sel


def trial_path(trial_s):
    p = Path(trial_s)
    return ROOT / p.relative_to(p.parents[5]) if p.is_absolute() else ROOT / p


# ------------------------------------------------------------------ weights (copy of m1/stage_a.py, rule kish)
def _cover(a, b, T):
    c = np.zeros(T + 1)
    np.add.at(c, a, 1.0)
    np.add.at(c, b, -1.0)
    return np.cumsum(c)[:T]                                           # asked nodes covering each second


def _mean_over(x, a, b):
    cs = np.concatenate([[0.0], np.cumsum(x)])
    return (cs[b] - cs[a]) / np.maximum(b - a, 1)


def kish(r):
    """m1 rule kish:r: weight 1 / (1 + (m_n - 1) r), m_n = mean over the node's seconds of the number of asked nodes
    covering the second."""
    return lambda a, b, w, T: 1.0 / (1.0 + (_mean_over(_cover(a, b, T), a, b) - 1.0) * r)


# ------------------------------------------------------------------ node states and strata (labels: diagnosis only)
def len_bin(length):
    """0: 4-7 s, 1: 8-15, 2: 16-31, 3: 32-63, 4: 64-127, 5: 128+ (queryable nodes are at least 4 s long)."""
    return int(min(max(int(np.floor(np.log2(max(int(length), 1)))) - 2, 0), len(LEN_BINS) - 1))


def frac_bin(f):
    return int(min(max(int(np.ceil(f * 4.0)) - 1, 0), 3))


def node_state(label, g, a, b):
    """(state, hateful fraction). 0: node of a non-hateful video; 1: node of a hateful video with no hateful second;
    2: node with at least one hateful second. g: the video's per-second labels."""
    if int(label) == 0:
        return 0, 0.0
    seg = np.asarray(g)[a:b]
    f = float(seg.mean()) if len(seg) else 0.0
    return (2 if f > 0.0 else 1), f


def node_table(vids, labels, gt, answers, T_of):
    """One row per ANSWERED cached node the policy can ask (a queryable node of qtree.tree(T)): dict of arrays vid
    (index into vids), a, b, level, state, frac, lbin, fbin. Rows in (video order, sorted (a, b)) order:
    deterministic."""
    rows = {k: [] for k in ("vid", "a", "b", "level", "state", "frac", "lbin", "fbin")}
    for i, v in enumerate(vids):
        index = qtree.tree(T_of[v])["index"]
        for (a, b) in sorted(answers[v]):
            o = answers[v][(a, b)]
            if o is None or (a, b) not in index or b - a < qtree.F_FRAMES:
                continue
            s, f = node_state(labels[v], gt[v], a, b)
            for k, x in (("vid", i), ("a", a), ("b", b), ("level", int(np.asarray(o)[0])), ("state", s), ("frac", f),
                         ("lbin", len_bin(b - a)), ("fbin", frac_bin(f) if s == 2 else -1)):
                rows[k].append(x)
    return {k: np.asarray(x, dtype=np.float64 if k == "frac" else np.int64) for k, x in rows.items()}


def _answers_from(vids, answers, nt, new_level):
    """Answer dict of the videos with the answered nodes' levels replaced by new_level (rows of nt); unanswered
    nodes (None) keep None."""
    out = {v: {k: (None if o is None else np.array(o, dtype=np.int64)) for k, o in answers[v].items()} for v in vids}
    for i, a, b, lv in zip(nt["vid"], nt["a"], nt["b"], new_level):
        out[vids[int(i)]][(int(a), int(b))] = np.array([int(lv)], dtype=np.int64)
    return out


def _strata_a1(nt, gbin=None):
    """Stratum id per row: state x length bin (x hateful-fraction bin for state 2 when the stratum then still has
    MIN_STRATUM rows). gbin (A5): per row the tercile of the video's prior P(G) within its label class; the strata
    are then additionally split by it."""
    key = nt["state"] * 100 + nt["lbin"] * 10
    if gbin is not None:
        key = key + 1000 * (np.asarray(gbin) + 1)
    fine = key + np.where(nt["state"] == 2, nt["fbin"] + 1, 0)
    uniq, inv, cnt = np.unique(fine, return_inverse=True, return_counts=True)
    return np.where(cnt[inv] >= MIN_STRATUM, fine, key)


def _rng(r_i, stratum):
    """One generator per (resample index, stratum), shared by A1 and A4 so that their state-0 and state-2 strata get
    the same permutation (paired arms)."""
    return np.random.default_rng([20261212, int(r_i), int(stratum)])


def resample_a1(vids, answers, nt, r_i, gbin=None):
    """A1: real answers permuted within strata (split x state x length bin [x hateful-fraction bin]) across videos.
    Keeps: the empirical answer distribution of every stratum exactly (so every difference between the real
    marginals and the answer table). Removes: every dependence between the answers of one video beyond what the
    stratum explains (nested-node dependence and per-video effects), AND the dependence between a video's answers and
    its own prior (the prior network's outputs stay the real video's).
    A5 = the same with gbin (tercile of the video's prior P(G) within its label class) added to the strata: answers
    move only between videos with a similar video-level prior, which keeps the coarse answer-prior dependence."""
    strata = _strata_a1(nt, gbin)
    new = nt["level"].copy()
    same_video, small = 0, 0
    for s in np.unique(strata):
        idx = np.where(strata == s)[0]
        src = idx[_rng(r_i, s).permutation(len(idx))]
        new[idx] = nt["level"][src]
        same_video += int((nt["vid"][idx] == nt["vid"][src]).sum())
        small += len(idx) if len(idx) < 5 else 0
    info = {"n_nodes": int(len(new)), "n_strata": int(len(np.unique(strata))),
            "share_source_same_video": same_video / max(len(new), 1), "share_in_strata_under_5": small / max(len(new), 1),
            "share_state2_without_fraction_bin": float(((strata % 10 == 0) & (nt["state"] == 2)).sum()
                                                       / max((nt["state"] == 2).sum(), 1)),
            "share_level_changed": float((new != nt["level"]).mean())}
    return _answers_from(vids, answers, nt, new), info


def resample_a4(vids, answers, nt, r_i):
    """A4: as A1 for states 0 and 2; the state-1 nodes (clean nodes of hateful videos) draw their answer, with
    replacement, from the real answers of the state-0 nodes (non-hateful videos) of the same length bin. Independent
    answers whose state-1 marginal equals the state-0 marginal, as the two-state answer table assumes. A1 minus A4 =
    effect of the state-1 / state-0 difference alone, without dependence."""
    strata = _strata_a1(nt)
    new = nt["level"].copy()
    for s in np.unique(strata):
        idx = np.where(strata == s)[0]
        if nt["state"][idx[0]] == 1:
            pool = np.where((nt["state"] == 0) & (nt["lbin"] == nt["lbin"][idx[0]]))[0]
            if len(pool) == 0:                                        # no non-hateful node of that length: any length
                pool = np.where(nt["state"] == 0)[0]
            new[idx] = nt["level"][pool[_rng(r_i, s).integers(0, len(pool), len(idx))]]
        else:                                                         # the same permutation as A1 (paired)
            new[idx] = nt["level"][idx[_rng(r_i, s).permutation(len(idx))]]
    info = {"n_nodes": int(len(new)), "n_state1": int((nt["state"] == 1).sum()),
            "share_level_changed": float((new != nt["level"]).mean())}
    return _answers_from(vids, answers, nt, new), info


def resample_a3(vids, answers, nt, rng):
    """A3 (partial): real answers permuted INSIDE each video among its nodes of the same state, length bin and (state
    2) hateful-fraction bin. Keeps: per-video effects (also the answer-prior dependence) and the per-video multiset of
    answers of every such group. Removes: which node of the group got which answer, i.e. the dependence of a node's
    answer on its own parent / children beyond the video effect; also any information about where inside the group's
    nodes the content sits (e.g. distance of a clean node to the hateful seconds). Groups of one node (the root of
    most videos, often the depth-1 nodes) are unchanged, so the arm is partial; a parent and its child can share a
    length bin (15 s and 8 s) and are then swapped with each other."""
    grp = nt["vid"] * 1000 + nt["state"] * 100 + nt["lbin"] * 10 + (nt["fbin"] + 1)
    order = np.argsort(grp, kind="stable")
    new = nt["level"].copy()
    bounds = np.flatnonzero(np.diff(grp[order])) + 1
    multi = 0
    for idx in np.split(order, bounds):
        if len(idx) > 1:
            new[idx] = nt["level"][idx[rng.permutation(len(idx))]]
            multi += len(idx)
    info = {"n_nodes": int(len(new)), "share_in_groups_of_2_or_more": multi / max(len(new), 1),
            "share_level_changed": float((new != nt["level"]).mean())}
    return _answers_from(vids, answers, nt, new), info


def resample_a2(vids, answers, nt, rng, table_row):
    """A2: every answered node's answer drawn independently from the checkpoint's own answer table given the node's
    true state and length. table_row(video index, a, b, state) -> (levels,) probabilities. Well specified AND
    independent: the reference for what the unchanged policy and posterior reach when the model's assumptions hold."""
    new = nt["level"].copy()
    u = rng.random(len(new))
    for j in range(len(new)):
        p = table_row(int(nt["vid"][j]), int(nt["a"][j]), int(nt["b"][j]), int(nt["state"][j]))
        new[j] = min(int((u[j] > np.cumsum(p)).sum()), len(p) - 1)
    info = {"n_nodes": int(len(new)), "share_level_changed": float((new != nt["level"]).mean())}
    return _answers_from(vids, answers, nt, new), info


# ------------------------------------------------------------------ calibration (diagnostic, not evaluator)
def calibration(p, y, bins=False):
    """ECE with N_BINS equal-width bins (controls/common.py), mean negative log-likelihood (probabilities clipped to
    [1e-6, 1 - 1e-6]), Brier score, and the slope / intercept of the logistic recalibration y ~ sigmoid(i + s logit p)
    (slope < 1: the probabilities are too extreme = over-confident; > 1: under-confident)."""
    p = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(y, dtype=np.float64)
    idx = np.minimum((p * N_BINS).astype(np.int64), N_BINS - 1)
    cnt = np.bincount(idx, minlength=N_BINS).astype(np.float64)
    sp = np.bincount(idx, weights=p, minlength=N_BINS)
    sy = np.bincount(idx, weights=y, minlength=N_BINS)
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    out = {"ece": float(np.abs(sp - sy).sum() / len(p)),
           "nll": float(-(y * np.log(pc) + (1.0 - y) * np.log1p(-pc)).mean()),
           "brier": float(((p - y) ** 2).mean()), "mean_p": float(p.mean()), "base_rate": float(y.mean()),
           "n": int(len(p))}
    out["slope"], out["intercept"] = _recal(np.log(pc) - np.log1p(-pc), y)
    hi, lo = p >= 0.9, p <= 0.1
    out["share_p_ge_0.9"], out["pos_rate_p_ge_0.9"] = float(hi.mean()), (float(y[hi].mean()) if hi.any() else None)
    out["share_p_le_0.1"], out["pos_rate_p_le_0.1"] = float(lo.mean()), (float(y[lo].mean()) if lo.any() else None)
    if bins:
        with np.errstate(invalid="ignore", divide="ignore"):
            out["bins"] = {"count": [int(c) for c in cnt],
                           "mean_p": [None if c == 0 else float(s / c) for s, c in zip(sp, cnt)],
                           "frac_pos": [None if c == 0 else float(s / c) for s, c in zip(sy, cnt)]}
    return out


def _recal(x, y, iters=100):
    """Logistic regression of y on (1, x) by Newton steps with step halving on the loss and a small ridge;
    (slope, intercept), or (None, None) when y is constant or the iteration did not converge."""
    if y.min() == y.max():
        return None, None
    X = np.stack([np.ones_like(x), x], axis=1)

    def loss(w):
        z = X @ w
        return float((np.logaddexp(0.0, z) - y * z).sum() + 0.5e-6 * (w @ w))
    w = np.zeros(2)
    cur = loss(w)
    for _ in range(iters):
        q = 1.0 / (1.0 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (q - y) + 1e-6 * w
        H = (X * (q * (1 - q))[:, None]).T @ X + 1e-6 * np.eye(2)
        step = np.linalg.solve(H, g)
        t = 1.0
        while t > 1e-8 and loss(w - t * step) > cur:
            t *= 0.5
        w = w - t * step
        new = loss(w)
        if cur - new < 1e-10 * max(abs(cur), 1.0):
            return float(w[1]), float(w[0])
        cur = new
    return None, None


# ------------------------------------------------------------------ asked-node statistics (experiment D)
class PairAcc:
    """Symmetrised Pearson correlation over unordered pairs (x, y): both orders counted."""

    def __init__(self):
        self.n = self.sx = self.sxx = self.sxy = 0.0

    def add(self, e, mask):
        """e (n,) residuals of one video's asked nodes; mask (n, n) bool, upper triangle of the pairs to count."""
        i, j = np.nonzero(mask)
        if len(i) == 0:
            return
        x, y = e[i], e[j]
        self.n += len(i)
        self.sx += float(x.sum() + y.sum())
        self.sxx += float((x * x).sum() + (y * y).sum())
        self.sxy += float((x * y).sum())

    def r(self):
        if self.n < 2:
            return None
        m = self.sx / (2 * self.n)
        var = self.sxx / (2 * self.n) - m * m
        return None if var <= 1e-12 else float((self.sxy / self.n - m * m) / var)


def asked_stats(runs, vids, T_of, B, level_of, resid_tab, resid_emp):
    """Statistics of the first B asked nodes per video. level_of(v) -> {(a, b): level or None}; resid_tab / resid_emp
    (v, a, b, level) -> residual of the answer against the answer table's expected level given the node's true state /
    against the mean level of the node's stratum (split x state x length bin) in the answers this run read.
    Coverage: per video the mean over its seconds of the number of asked nodes covering the second, the share of
    seconds covered at least once / at least twice; means over videos. Pairs: in a binary tree two nodes are either
    nested or disjoint; parent-child = nested with tree distance 1."""
    acc = {k: {"nested": PairAcc(), "parent_child": PairAcc(), "disjoint": PairAcc()} for k in ("tab", "emp")}
    cov_mean, cov1, cov2, n_calls, n_nested, n_pairs = [], [], [], [], 0, 0
    for v in vids:
        T = T_of[v]
        tr = qtree.tree(T)
        nodes = np.asarray(runs[v]["asked"][:B], dtype=np.int64)
        n_calls.append(len(nodes))
        if len(nodes) == 0:
            cov_mean.append(0.0); cov1.append(0.0); cov2.append(0.0)
            continue
        a, b = tr["a"][nodes], tr["b"][nodes]
        c = _cover(a, b, T)
        cov_mean.append(float(c.mean())); cov1.append(float((c >= 1).mean())); cov2.append(float((c >= 2).mean()))
        nested = ((a[:, None] <= a[None]) & (b[None] <= b[:, None])) | ((a[None] <= a[:, None]) & (b[:, None] <= b[None]))
        up = np.triu(np.ones((len(nodes), len(nodes)), dtype=bool), 1)
        n_nested += int((nested & up).sum())
        n_pairs += int(up.sum())
        lv = level_of(v)
        levels = [lv.get((int(x), int(y))) for x, y in zip(a, b)]
        ok = np.array([x is not None for x in levels])
        if ok.sum() < 2:
            continue
        par = tr["parent"][nodes]
        pc = (par[:, None] == nodes[None]) | (par[None] == nodes[:, None])
        okm = ok[:, None] & ok[None] & up
        for k, fn in (("tab", resid_tab), ("emp", resid_emp)):
            e = np.array([fn(v, int(x), int(y), l) if l is not None else 0.0 for x, y, l in zip(a, b, levels)])
            acc[k]["nested"].add(e, okm & nested)
            acc[k]["parent_child"].add(e, okm & pc)
            acc[k]["disjoint"].add(e, okm & ~nested)
    out = {"mean_calls": float(np.mean(n_calls)), "cover_mean": float(np.mean(cov_mean)),
           "share_seconds_covered": float(np.mean(cov1)), "share_seconds_covered_twice": float(np.mean(cov2)),
           "share_pairs_nested": n_nested / max(n_pairs, 1)}
    for k in acc:
        for t, pa in acc[k].items():
            out[f"r_{k}_{t}"] = pa.r()
            out[f"n_pairs_{t}"] = int(pa.n)
    return out
