"""Answer model with three node states and a per-video response class (README.md section 2).

Latent variables of a video: G (hateful or not), the per-second states y (chain prior of the checkpoint), and one
response class k in 1..C shared by all answers of the video. Node state s_n: 0 = G = 0, 1 = G = 1 and no hateful
second in the node, 2 = G = 1 and a hateful second in the node. Answer level o_n in 0..7 (the 8 train-quantile levels
of the soft P(Yes) the checkpoints read):

  kind "ord" (ordered logit):   P(o_n <= l | s, k) = sigmoid(tau_l - eta),
                                eta = alpha_s + beta_s u_n + sigma_s z_k,        alpha_0 = 0
  kind "ordf":                  "ord" for the hateful videos; a NON-hateful video has its own two-state Markov chain
                                of "elevated" seconds (free transitions p01, p10, stationary start, unconditioned),
                                and a node containing an elevated second answers with eta = alpha_e + beta_e u_n +
                                sigma_0 z_k (state e); four rows (0, e, 1, 2).
  kind "tilt" (tilted table):   P(o_n = l | s, k) = softmax_l(theta_{s,l} + (beta_s u_n + sigma_s z_k) c_l),
                                c_l = l / 7 - 1/2

u_n = standardised log node length (the checkpoints' standardisation). The class is a standard normal video variable
z shared by all answers of the video, with a scale per node state: sigma_0 in a non-hateful video; sigma_1 (hate-free
nodes) and sigma_2 (nodes with hate) in a hateful one (default sigma_2 = sigma_1: one offset per video; option "s":
sigma_2 free, i.e. the video component may load differently on the nodes with hate); the
normal is integrated on a grid of C equally spaced points z_k in [-3, 3] with normalised normal weights w_k, so the
classes are the grid points and C is a numerical accuracy setting (fits: 41 points; inference: C points). C = 1 (z = 0) is the model without the shared component: answers independent given the
node states, three rows.

Estimation (fit_*; no gradient reaches the prior network anywhere):
  stage 1, training videos with video label 0 (every node in state 0; video labels only):
      tau (or theta_0), beta_0, sigma_0 by maximum marginal likelihood, the class summed out per video; kind "ordf":
      also alpha_e, beta_e, p01, p10, the class and the elevated runs summed out (tree pass per class).
  stage 2 "lab", validation videos with per-second labels (node states known; user ruling 2026-09-29):
      alpha_1, alpha_2, beta_1, beta_2 (or theta_1, theta_2, beta_1, beta_2) and sigma_1 by maximum marginal
      likelihood of the hateful validation videos' answers, stage-1 parameters fixed.
  stage 2 "free" (label-free), validation videos, no label of any kind:
      the same parameters by maximum marginal likelihood of the validation answers under the checkpoint's frozen prior,
      P(o | x) = sum_G P(G | x) sum_k w_k sum_y P(y | G, x) prod_n P(o_n | s_n(y), k)   (exact, one tree pass per class).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from common import ctree, qdata, qtree

L = 8
CL = np.arange(L, dtype=np.float64) / (L - 1) - 0.5


FIT_C = 41                                       # grid of the labelled / stage-1 fits (fine: a video's ~60 answers
                                                 # make its likelihood in the offset much narrower than sigma)


def gh(C):
    """Grid for the standard normal class variable: C equally spaced points on [-3, 3] with normalised normal weights
    (C = 1: the point 0). The fits integrate with FIT_C points; a model used for inference carries C points."""
    if C == 1:
        return np.zeros(1), np.zeros(1)
    z = np.linspace(-3.0, 3.0, C)
    lw = -0.5 * z * z
    return z, lw - np.logaddexp.reduce(lw)


def _tau(t0, d):
    return torch.cat([t0[None], t0 + torch.cumsum(F.softplus(d), 0)])


class FreeChain:
    """Two-state Markov chain over the seconds with free transition probabilities (logits of 0 -> 1 and 1 -> 0) and
    the stationary initial distribution; the interface ctree._up needs. Unconditioned: its paths sum to 1."""
    closed, zero_inflated, normalized = False, False, False

    def __init__(self, l01, l10):
        self.l01, self.l10 = l01, l10

    def logA_for(self, forest):
        return torch.stack([torch.stack([F.logsigmoid(-self.l01), F.logsigmoid(self.l01)]),
                            torch.stack([F.logsigmoid(self.l10), F.logsigmoid(-self.l10)])])

    def logpi(self):
        p01, p10 = torch.sigmoid(self.l01), torch.sigmoid(self.l10)
        return torch.log(torch.stack([p10, p01]) / (p01 + p10))


def rows(kind, P, u, z):
    """log P(o = l | s, k): (C, n, S, L) torch double. P: dict of tensors; u (n,), z (C,). S = 3 states (0, 1, 2);
    kind "ordf": S = 4 states (0, e, 1, 2), e = node of a non-hateful video that contains an elevated second."""
    sg, al, be = P["sigma"], P.get("alpha"), P["beta"]                                   # (3,) per state
    if kind == "ordf":
        sg = torch.cat([sg[:1], sg[:1], sg[1:]])
        al = torch.cat([al[:1], P["alpha_e"].reshape(1), al[1:]])
        be = torch.cat([be[:1], P["beta_e"].reshape(1), be[1:]])
    off = be[None, None, :] * u[None, :, None] + sg[None, None, :] * z[:, None, None]    # C, n, S
    if kind in ("ord", "ordf"):
        eta = al[None, None, :] + off
        cum = torch.sigmoid(P["tau"][None, None, None, :] - eta[..., None])              # C, n, 3, L-1
        one, zero = torch.ones_like(cum[..., :1]), torch.zeros_like(cum[..., :1])
        p = torch.cat([cum, one], -1) - torch.cat([zero, cum], -1)
        return torch.log(p.clamp(min=1e-12))
    cl = torch.as_tensor(CL, dtype=u.dtype)
    return F.log_softmax(P["theta"][None, None, :, :] + off[..., None] * cl, dim=-1)


class AM3:
    """Fitted model. P: dict of numpy arrays (tau / theta, alpha, beta (3,), sigma (3,); kind "ordf" also alpha_e,
    beta_e, chain0). Grids: the labelled and stage-1 fits integrate the class on FIT_C = 41 points (kind "ordf"
    stage 1: FIT_CF = 15), the label-free fit (fit_free) and inference on the model's C points."""

    def __init__(self, kind, P, C, len_mu, len_sd, info=None):
        self.kind, self.C = kind, int(C)
        self.P = {k: np.asarray(v, dtype=np.float64) for k, v in P.items()}
        self.z, self.logw = gh(self.C)
        self.len_mu, self.len_sd = float(len_mu), float(len_sd)
        self.info = info or {}
        self.K = self.C
        self.neg_chain = None                    # kind "ordf": the elevated-run chain of a non-hateful video
        if kind == "ordf":
            self.neg_chain = FreeChain(torch.as_tensor(self.P["chain0"][0]), torch.as_tensor(self.P["chain0"][1]))

    def _Pt(self):
        return {k: torch.as_tensor(v) for k, v in self.P.items()}

    def tables(self, length):
        """(C, n, 3, L) log P(o | s, k) for node lengths (n,) in seconds."""
        u = torch.as_tensor((np.log(np.asarray(length, dtype=np.float64)) - self.len_mu) / self.len_sd)
        with torch.no_grad():
            return rows(self.kind, self._Pt(), u, torch.as_tensor(self.z)).numpy()

    def to_json(self):
        return {"kind": self.kind, "C": self.C, "P": {k: v.tolist() for k, v in self.P.items()},
                "len_mu": self.len_mu, "len_sd": self.len_sd, "info": self.info}

    @staticmethod
    def from_json(d):
        return AM3(d["kind"], d["P"], d["C"], d["len_mu"], d["len_sd"], d.get("info"))


class Single:
    """A checkpoint's own answer table (qtree.AnswerModel, two or three states) as a one-class model."""

    def __init__(self, am, cats):
        self.am, self.cats, self.C, self.K = am, list(cats), 1, 1
        self.neg_chain = None
        self.z, self.logw = np.zeros(1), np.zeros(1)

    def tables(self, length):
        with torch.no_grad():
            lp = self.am.level_logp(torch.as_tensor(np.asarray(length, dtype=np.float64))).double().cpu().numpy()
        lp = lp[:, self.cats]
        if lp.shape[2] == 2:
            lp = lp[:, :, [0, 0, 1]]
        return qtree.outcome_table(lp)[None]                              # 1, n, 3, O


# ------------------------------------------------------------------ fitting
def _lbfgs(params, closure_fn, max_iter=500):
    opt = torch.optim.LBFGS(params, max_iter=max_iter, tolerance_grad=1e-9, tolerance_change=1e-12,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = closure_fn()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        return float(closure_fn())


def _pack(videos):
    """videos: list of dicts with o, u, state (arrays). -> tensors o, u, s, video index, number of videos."""
    o = torch.as_tensor(np.concatenate([v["o"] for v in videos]))
    u = torch.as_tensor(np.concatenate([v["u"] for v in videos]))
    s = torch.as_tensor(np.concatenate([v["state"] for v in videos]))
    vi = torch.as_tensor(np.concatenate([np.full(len(v["o"]), i) for i, v in enumerate(videos)]))
    return o, u, s, vi, len(videos)


def video_loglik(kind, P, z, logw, o, u, s, vi, nv):
    """(nv,) log P(answers of the video | node states) with the class summed out."""
    lp = rows(kind, P, u, z)                                              # C, n, S, L
    n = len(o)
    if kind == "ordf":                           # states 1, 2 of a hateful video are rows 2, 3
        s = torch.where(s > 0, s + 1, s)
    ll = lp[:, torch.arange(n), s, o]                                     # C, n
    per = torch.zeros(len(z), nv, dtype=ll.dtype).index_add(1, vi, ll)    # C, nv
    return torch.logsumexp(per + logw[:, None], dim=0)


def _make(kind, raw):
    """Constrained parameters from the raw optimisation variables."""
    sg = F.softplus(raw["rsigma"])
    if float(raw["sep"]) == 0.0:                 # one scale for the two states of a hateful video
        sg = torch.stack([sg[0], sg[1], sg[1]])
    P = {"beta": raw["beta"], "sigma": sg}
    if kind in ("ord", "ordf"):
        P["tau"] = _tau(raw["t0"], raw["dt"])
        P["alpha"] = torch.cat([torch.zeros(1, dtype=torch.float64), raw["alpha12"]])
    else:
        P["theta"] = raw["theta"]
    if kind == "ordf":
        P["alpha_e"], P["beta_e"], P["chain0"] = raw["alpha_e"], raw["beta_e"], torch.stack([raw["l01"], raw["l10"]])
    return P


def _init_raw(kind):
    raw = {"beta": torch.zeros(3, dtype=torch.float64), "rsigma": torch.full((3,), 0.5, dtype=torch.float64),
           "sep": torch.tensor(0.0, dtype=torch.float64)}
    if kind in ("ord", "ordf"):
        raw["t0"] = torch.tensor(-1.5, dtype=torch.float64)
        raw["dt"] = torch.zeros(L - 2, dtype=torch.float64)
        raw["alpha12"] = torch.tensor([0.5, 1.5], dtype=torch.float64)
    else:
        raw["theta"] = torch.zeros(3, L, dtype=torch.float64)
    if kind == "ordf":
        raw["alpha_e"], raw["beta_e"] = torch.tensor(1.0, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64)
        raw["l01"], raw["l10"] = torch.tensor(-4.0, dtype=torch.float64), torch.tensor(-3.0, dtype=torch.float64)
    return raw


def _free(raw, names_idx):
    """Leaf variables for the listed (name, index or None) entries; returns (leaves, function raw -> full raw)."""
    leaves = []
    for name, idx in names_idx:
        x = raw[name].detach().clone()
        leaves.append((name, idx, (x if idx is None else x[idx].clone()).requires_grad_(True)))

    def build():
        out = {k: v.detach() for k, v in raw.items()}
        for name, idx, leaf in leaves:
            if idx is None:
                out[name] = leaf
            else:
                full = out[name].clone()
                full[idx] = leaf
                out[name] = full
        return out
    return [x[2] for x in leaves], build


def _ridge(kind, raw):
    """Tilted table: one Laplace pseudo-count per level and state at u = 0, class 0 (as qtree.fit_weighted)."""
    if kind == "tilt":
        return -F.log_softmax(raw["theta"], dim=-1).sum()
    return 0.0


S1 = {"ord": [("t0", None), ("dt", None), ("beta", [0]), ("rsigma", [0])],
      "tilt": [("theta", [0]), ("beta", [0]), ("rsigma", [0])]}
S1["ordf"] = S1["ord"] + [("alpha_e", None), ("beta_e", None), ("l01", None), ("l10", None)]
S2 = {"ord": [("alpha12", None), ("beta", [1, 2]), ("rsigma", [1, 2])],
      "tilt": [("theta", [1, 2]), ("beta", [1, 2]), ("rsigma", [1, 2])]}
S2["ordf"] = S2["ord"]
FIT_CF = 15                                      # class grid of the stage-1 fit of kind "ordf" (one tree pass per class)


def neg_chunks(videos, chunk=64):
    """Non-hateful videos (dicts with o, u, a, b, T) as forests for the run model of kind "ordf"."""
    videos = sorted(videos, key=lambda r: r["T"])
    out = []
    for i in range(0, len(videos), chunk):
        rs = videos[i:i + chunk]
        Ts = [r["T"] for r in rs]
        fo = ctree.Forest(Ts, max(Ts))
        nid = np.concatenate([np.asarray([qtree.tree(r["T"])["index"][(int(a), int(b))] for a, b in zip(r["a"], r["b"])],
                                         dtype=np.int64) + int(fo.offs[j]) for j, r in enumerate(rs)])
        out.append({"fo": fo, "nid": torch.as_tensor(nid), "o": torch.as_tensor(np.concatenate([r["o"] for r in rs])),
                    "u": torch.as_tensor(np.concatenate([r["u"] for r in rs])), "Tm": max(Ts)})
    return out


def neg_branch(fo, Tm, nid, ll0, lle, chain0, eta=None):
    """log P(answers | G = 0, class) per video for kind "ordf": the elevated-run chain summed out on the tree.
    ll0, lle (n,): the answered nodes' log-likelihoods without / with an elevated second in the node."""
    A3 = torch.zeros(fo.N, 3, dtype=torch.float64).index_put((nid,), torch.stack([ll0, ll0, lle], 1))
    v1, w0, lp0 = ctree._up(fo, torch.zeros(fo.B, Tm, dtype=torch.float64), A3, chain0, eta)
    return torch.logaddexp(v1, w0 + lp0)


def neg_loglik(P, z, logw, chunks):
    """Sum over non-hateful videos of log P(answers | G = 0) under kind "ordf", and the number of answers."""
    chain0 = FreeChain(P["chain0"][0], P["chain0"][1])
    tot, n = 0.0, 0
    for c in chunks:
        lp = rows("ordf", P, c["u"], z)                                                  # C, n, 4, L
        ll = lp.gather(3, c["o"][None, :, None, None].expand(len(z), -1, 4, 1)).squeeze(-1)
        per = torch.stack([neg_branch(c["fo"], c["Tm"], c["nid"], ll[k, :, 0], ll[k, :, 1], chain0)
                           for k in range(len(z))])
        tot = tot + torch.logsumexp(per + logw[:, None], 0).sum()
        n += len(c["o"])
    return tot, n


def fit_stage1(kind, C, neg_videos, raw=None):
    """State-0 parameters and sigma_0 from the non-hateful training videos (all nodes in state 0)."""
    raw = _init_raw(kind) if raw is None else raw
    if kind == "ordf":                           # offset and elevated runs: tree likelihood; started from the "ord" fit
        r0, _ = fit_stage1("ord", C, neg_videos)
        for k_ in ("t0", "dt", "beta", "rsigma"):
            raw[k_] = r0[k_].clone()
        z, logw = (torch.as_tensor(x) for x in gh(FIT_CF if C > 1 else 1))
        chs = neg_chunks(neg_videos)
        leaves, build = _free(raw, [x for x in S1[kind] if not (C == 1 and x[0] == "rsigma")])
        nll = _lbfgs(leaves, lambda: -neg_loglik(_make(kind, build()), z, logw, chs)[0], max_iter=150)
        n = sum(len(c["o"]) for c in chs)
        return {k: v.detach() for k, v in build().items()}, {"stage1_nll_per_answer": nll / n,
                                                             "n_videos": len(neg_videos), "n_answers": int(n)}
    z, logw = (torch.as_tensor(x) for x in gh(FIT_C if C > 1 else 1))
    o, u, s, vi, nv = _pack(neg_videos)
    names = [x for x in S1[kind] if not (C == 1 and x[0] == "rsigma")]
    leaves, build = _free(raw, names)
    nll = _lbfgs(leaves, lambda: -video_loglik(kind, _make(kind, build()), z, logw, o, u, s, vi, nv).sum()
                 + _ridge(kind, build()))
    return {k: v.detach() for k, v in build().items()}, {"stage1_nll_per_answer": nll / len(o), "n_videos": nv,
                                                         "n_answers": int(len(o))}


def fit_stage2_lab(kind, C, raw, pos_videos, tie_beta1=False, sep=False):
    """State-1 and state-2 parameters and sigma_1 from hateful validation videos whose node states come from the
    per-second labels. tie_beta1: the state-1 length slope is the state-0 slope (no own length dependence)."""
    z, logw = (torch.as_tensor(x) for x in gh(FIT_C if C > 1 else 1))
    o, u, s, vi, nv = _pack(pos_videos)
    assert int(s.min()) >= 1
    raw = {k: v.clone() for k, v in raw.items()}
    raw["beta"][1:] = raw["beta"][0]
    raw["rsigma"][1:] = raw["rsigma"][0]
    raw["sep"] = torch.tensor(1.0 if sep else 0.0, dtype=torch.float64)
    if kind == "tilt":
        raw["theta"][1:] = raw["theta"][0]
    names = [x for x in S2[kind] if not (C == 1 and x[0] == "rsigma")]
    if tie_beta1:
        names = [(n_, ([2] if n_ == "beta" else i_)) for n_, i_ in names]
    leaves, build = _free(raw, names)
    nll = _lbfgs(leaves, lambda: -video_loglik(kind, _make(kind, build()), z, logw, o, u, s, vi, nv).sum()
                 + _ridge(kind, build()))
    return {k: v.detach() for k, v in build().items()}, {"stage2_nll_per_answer": nll / len(o), "n_videos": nv,
                                                         "n_answers": int(len(o)),
                                                         "n_state1": int((s == 1).sum()), "n_state2": int((s == 2).sum())}


def finish(kind, C, raw, cp, info):
    with torch.no_grad():
        P = {k: v.numpy() for k, v in _make(kind, raw).items()}
    return AM3(kind, P, C, cp.len_mu, cp.len_sd, info)


# ------------------------------------------------------------------ label-free fits (per checkpoint)
C_GRID = (0.0, 0.003, 0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)      # as prior_weight.C_GRID


def chunks_for(cp, vids, pri, chunk=64):
    """Per chunk of videos (sorted by length): forest, the prior network's outputs S, G, PHI (unweighted), and the
    answered nodes' global ids, levels and standardised log lengths."""
    vids = sorted(vids, key=lambda v: cp.store.T[v])
    out = []
    for i in range(0, len(vids), chunk):
        vs = vids[i:i + chunk]
        Ts = [cp.store.T[v] for v in vs]
        fo = ctree.Forest(Ts, max(Ts))
        S = torch.zeros(len(vs), max(Ts), dtype=torch.float64)
        G = torch.zeros(len(vs), dtype=torch.float64)
        PHI = None
        nid, lev, uu = [], [], []
        for b, v in enumerate(vs):
            s, g, phi = pri[v]
            S[b, :len(s)] = torch.as_tensor(s, dtype=torch.float64)
            G[b] = float(g)
            if phi is not None:
                if PHI is None:
                    PHI = torch.zeros(fo.N, dtype=torch.float64)
                PHI[int(fo.offs[b]):int(fo.offs[b]) + len(phi)] = torch.as_tensor(phi, dtype=torch.float64)
            ids, ans, lens = qdata.observed(cp.answers[v], Ts[b])
            keep = lens >= qtree.F_FRAMES
            nid.append(ids[keep] + int(fo.offs[b])); lev.append(ans[keep, 0]); uu.append(cp.u(lens[keep]))
        out.append({"fo": fo, "S": S, "G": G, "PHI": PHI, "nid": torch.as_tensor(np.concatenate(nid)),
                    "o": torch.as_tensor(np.concatenate(lev)), "u": torch.as_tensor(np.concatenate(uu))})
    return out


def evidence(kind, P, z, logw, chunks, chain_d, abc):
    """Sum over videos of log P(all cached answers | x) under the frozen prior with the weights abc = (a, b, c):
    P(G = 1 | x) = sigmoid(a g + b), per-second logits c s, node potentials c phi (prior_weight.py). Label-free."""
    a_, b_, c_ = abc
    tot = 0.0
    for c in chunks:
        lp = rows(kind, P, c["u"], z)                                     # C, n, S, L
        ll = lp.gather(3, c["o"][None, :, None, None].expand(lp.shape[0], -1, lp.shape[2], 1)).squeeze(-1)
        zero = torch.zeros(c["fo"].N, 3, dtype=torch.float64)
        S, G = c_ * c["S"], a_ * c["G"] + b_
        phi = None if c["PHI"] is None else c_ * c["PHI"]
        w1n, w0n = ctree.up(c["fo"], S, G, zero, chain_d, phi=phi)
        w1, w0 = [], []
        chain0 = FreeChain(P["chain0"][0], P["chain0"][1]) if kind == "ordf" else None
        for k in range(len(z)):
            A3 = zero.index_put((c["nid"],), ll[k][:, -3:])
            a1, a0 = ctree.up(c["fo"], S, G, A3, chain_d, phi=phi)
            if chain0 is not None:               # G = 0 with its own elevated runs
                a0 = neg_branch(c["fo"], S.shape[1], c["nid"], ll[k][:, 0], ll[k][:, 1], chain0)
            w1.append(a1); w0.append(a0)
        l1 = torch.logsumexp(torch.stack(w1) + logw[:, None], 0)
        l0 = torch.logsumexp(torch.stack(w0) + logw[:, None], 0)
        tot = tot + (torch.logaddexp(l1, l0) - torch.logaddexp(w1n, w0n)).sum()
    return tot


def fit_free(kind, C, raw, chunks, chain, w0, fit_rows, fit_abc, tie_beta1=False, sep=False, max_iter=200):
    """Label-free fits on the validation videos' cached answers under the checkpoint's frozen prior (chunks_for), by
    maximum marginal likelihood:
      fit_rows: the stage-2 parameters (state-1 / state-2 rows and sigma_1), started from the neutral values: state-1
                row = state-0 row, state 2 shifted up by 1.5 on the latent scale (ord) / tilted by 3 (tilt), slopes
                and sigma as state 0; else `raw` is used as given (labelled stage 2).
      fit_abc:  the prior weights (a, b, c) (prior_weight.py), started from a = 1, b = 0 and the best c of C_GRID;
                else the checkpoint's saved weights w0.
    Returns raw, (a, b, c), info."""
    z, logw = (torch.as_tensor(x) for x in gh(C))
    chain_d = ctree._DoubleChain(chain)
    raw = {k: v.clone() for k, v in raw.items()}
    names = []
    if fit_rows:
        raw["beta"][1:] = raw["beta"][0]
        raw["rsigma"][1:] = raw["rsigma"][0]
        raw["sep"] = torch.tensor(1.0 if sep else 0.0, dtype=torch.float64)
        if kind in ("ord", "ordf"):
            raw["alpha12"] = torch.tensor([0.0, 1.5], dtype=torch.float64)
        else:
            raw["theta"][1] = raw["theta"][0]
            raw["theta"][2] = raw["theta"][0] + 3.0 * torch.as_tensor(CL)
        names = [x for x in S2[kind] if not (C == 1 and x[0] == "rsigma")]
        if tie_beta1:
            names = [(n_, ([2] if n_ == "beta" else i_)) for n_, i_ in names]
    leaves, build = _free(raw, names)
    abc = torch.tensor([float(x) for x in (w0 if w0 is not None else (1.0, 0.0, 1.0))], dtype=torch.float64)
    nv = sum(c["fo"].B for c in chunks)
    info = {"n_videos": nv, "fit_rows": bool(fit_rows), "fit_abc": bool(fit_abc), "saved_abc": abc.tolist()}
    with torch.no_grad():
        info["free_nll_per_video_before"] = -float(evidence(kind, _make(kind, build()), z, logw, chunks, chain_d, abc)) / nv
    if fit_abc:
        with torch.no_grad():
            P0 = _make(kind, build())
            vals = [-float(evidence(kind, P0, z, logw, chunks, chain_d,
                                    torch.tensor([1.0, 0.0, g], dtype=torch.float64))) for g in C_GRID]
        vals = [v if np.isfinite(v) else float("inf") for v in vals]
        c0 = min(zip(vals, [abs(g - 1.0) for g in C_GRID], C_GRID))[2]
        abc = torch.tensor([1.0, 0.0, c0], dtype=torch.float64, requires_grad=True)
        info["c_start"] = c0
        leaves = leaves + [abc]
    if leaves:
        nll = _lbfgs(leaves, lambda: -evidence(kind, _make(kind, build()), z, logw, chunks, chain_d, abc)
                     + (_ridge(kind, build()) if fit_rows else 0.0), max_iter=max_iter)
        info["free_nll_per_video_after"] = nll / nv
    abc = abc.detach()
    info["abc"] = abc.tolist()
    return {k: v.detach() for k, v in build().items()}, tuple(float(x) for x in abc), info
