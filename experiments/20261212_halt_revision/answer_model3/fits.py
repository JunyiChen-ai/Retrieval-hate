"""Building the answer models of the study (am3.py) for one corpus / checkpoint, with caching of the parts that do
not depend on the checkpoint.

Model spec  <kind><C><mode>[t]:  kind ord | tilt;  C = number of classes (1 = no shared component);
s = own class scale sigma_2 for the nodes with hate (after t);
mode L = stage 2 from validation per-second labels, U = label-free stage 2 (marginal likelihood of the validation
answers under the checkpoint's prior; per checkpoint);  t = state-1 length slope tied to the state-0 slope;
trailing w = prior weights (a, b, c) re-estimated label-free under the model (fits.build);
trailing v = (a, b) by logistic regression of the validation video labels on the video logit, c as saved.
kind ordf = ord + elevated runs in the non-hateful videos (am3.py).
"ck" = the checkpoint's own two-state table (current HALT)."""
from __future__ import annotations

import json
import re

import numpy as np
import torch

import am3
import common as C

_S1, _LAB = {}, {}
NEG_CAP = 450            # kind "ordf": stage 1 on the first 450 non-hateful training videos (one tree pass per class)


def video_calibration(cp, pri):
    """(a, b) of P(G = 1 | x) = sigmoid(a g + b): logistic regression of the validation VIDEO labels on the prior
    network's video logit g (two parameters; no answers, no per-second labels)."""
    g = torch.tensor([float(pri[v][1]) for v in cp.vids["val"]], dtype=torch.float64)
    y = torch.tensor([float(cp.labels[v] == 1) for v in cp.vids["val"]], dtype=torch.float64)
    ab = torch.tensor([1.0, 0.0], dtype=torch.float64, requires_grad=True)
    am3._lbfgs([ab], lambda: torch.nn.functional.binary_cross_entropy_with_logits(ab[0] * g + ab[1], y), max_iter=200)
    return float(ab[0]), float(ab[1])


def parse(spec):
    m = re.fullmatch(r"(ordf|ord|tilt)(\d+)([LU])(t?)(s?)", spec)
    assert m, spec
    return m.group(1), int(m.group(2)), m.group(3), bool(m.group(4)), bool(m.group(5))


def neg_train(cp):
    out = []
    for v in cp.ids["train"]:
        if cp.labels[v] != 0 or v not in cp.answers:
            continue
        r = cp.video_rows(v)
        if len(r["o"]):
            r["state"] = np.zeros(len(r["o"]), dtype=np.int64)
            out.append(r)
    return out


def split_rows(cp, split, hateful=None):
    out = []
    for v in cp.vids[split]:
        if hateful is not None and (cp.labels[v] == 1) != hateful:
            continue
        r = cp.video_rows(v, split)
        if len(r["o"]):
            r["vid"] = v
            out.append(r)
    return out


def stage1(cp, kind, Cn):
    key = (cp.corpus, kind, Cn)
    if key not in _S1:
        tr = neg_train(cp)
        _S1[key] = am3.fit_stage1(kind, Cn, tr[:NEG_CAP] if kind == "ordf" else tr)
    return _S1[key]


def labelled(cp, kind, Cn, tie=False, sep=False):
    key = (cp.corpus, kind, Cn, tie, sep)
    if key not in _LAB:
        raw, i1 = stage1(cp, kind, Cn)
        raw2, i2 = am3.fit_stage2_lab(kind, Cn, raw, split_rows(cp, "val", hateful=True), tie_beta1=tie, sep=sep)
        _LAB[key] = (raw2, {**i1, **i2, "stage2": "validation per-second labels"})
    raw2, info = _LAB[key]
    return am3.finish(kind, Cn, raw2, cp, info), raw2


def free(cp, kind, Cn, loaded, raw, info, fit_rows, fit_abc, tie=False, sep=False):
    cfg, model, am, chain, w, pri = loaded
    chunks = am3.chunks_for(cp, cp.vids["val"], pri)
    raw2, abc, i2 = am3.fit_free(kind, Cn, raw, chunks, chain, w, fit_rows, fit_abc, tie_beta1=tie, sep=sep)
    info = {**info, **i2}
    if fit_rows:
        info["stage2"] = "label-free, validation answers"
    return am3.finish(kind, Cn, raw2, cp, info), abc


def build(cp, spec, loaded):
    """-> (answer model, prior weights (a, b, c)). Suffix w: the prior weights are re-estimated label-free under the
    model (together with the stage-2 rows in mode U); without it the checkpoint's saved weights are used.
    "ck" = the checkpoint's table and weights (current HALT)."""
    if spec.endswith("v"):                       # (a, b) from the validation video labels; c as saved
        m, w = build(cp, spec[:-1], loaded)
        a_, b_ = video_calibration(cp, loaded[5])
        return m, (a_, b_, float(w[2]))
    if spec == "ck":
        return am3.Single(loaded[2], loaded[0]["categories"]), loaded[4]
    if spec == "ckw":                            # checkpoint table, (a, b, c) re-estimated jointly (prior_weight.fit)
        from qtl import prior_weight as pweight
        cfg, model, am, chain, w, pri = loaded
        pw = pweight.fit({v: pri[v] for v in cp.vids["val"]}, cp.store, cp.vids["val"], am, chain, cp.answers, "cpu",
                         mode="joint")
        return am3.Single(am, cfg["categories"]), pweight.as_tuple(pw)
    refit = spec.endswith("w")
    kind, Cn, mode, tie, sep = parse(spec[:-1] if refit else spec)
    if mode == "L":
        m, raw = labelled(cp, kind, Cn, tie, sep)
        if not refit:
            return m, loaded[4]
        return free(cp, kind, Cn, loaded, raw, m.info, False, True, tie, sep)
    raw, i1 = stage1(cp, kind, Cn)
    return free(cp, kind, Cn, loaded, raw, i1, True, refit, tie, sep)


def heldout(cp, model, split):
    """Diagnostic (labels of `split` give the node states): mean log-likelihood per answer of the split's cached
    answers under the model with the class summed out per video, for non-hateful and hateful videos."""
    z, logw = torch.as_tensor(model.z), torch.as_tensor(model.logw)
    P = model._Pt()
    out = {}
    for name, hateful in (("neg", False), ("pos", True)):
        rows = split_rows(cp, split, hateful=hateful)
        if not rows:
            continue
        o, u, s, vi, nv = am3._pack(rows)
        with torch.no_grad():
            ll = am3.video_loglik(model.kind, P, z, logw, o, u, s, vi, nv)
        out[name] = {"ll_per_answer": float(ll.sum()) / len(o), "n_videos": nv, "n_answers": int(len(o))}
    return out


def dump(model):
    return json.dumps(model.to_json())
