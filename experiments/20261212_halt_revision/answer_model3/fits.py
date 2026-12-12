"""Building the answer models of the study (am3.py) for one corpus / checkpoint, with caching of the parts that do
not depend on the checkpoint.

Model spec  <kind><C><mode>[t]:  kind ord | tilt;  C = number of classes (1 = no shared component);
mode L = stage 2 from validation per-second labels, U = label-free stage 2 (marginal likelihood of the validation
answers under the checkpoint's prior; per checkpoint);  t = state-1 length slope tied to the state-0 slope.
"ck" = the checkpoint's own two-state table (current HALT)."""
from __future__ import annotations

import json
import re

import numpy as np
import torch

import am3
import common as C

_S1, _LAB = {}, {}


def parse(spec):
    m = re.fullmatch(r"(ord|tilt)(\d+)([LU])(t?)", spec)
    assert m, spec
    return m.group(1), int(m.group(2)), m.group(3), bool(m.group(4))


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
        _S1[key] = am3.fit_stage1(kind, Cn, neg_train(cp))
    return _S1[key]


def labelled(cp, kind, Cn, tie=False):
    key = (cp.corpus, kind, Cn, tie)
    if key not in _LAB:
        raw, i1 = stage1(cp, kind, Cn)
        raw2, i2 = am3.fit_stage2_lab(kind, Cn, raw, split_rows(cp, "val", hateful=True), tie_beta1=tie)
        _LAB[key] = (raw2, {**i1, **i2, "stage2": "validation per-second labels"})
    raw2, info = _LAB[key]
    return am3.finish(kind, Cn, raw2, cp, info), raw2


def free(cp, kind, Cn, loaded, tie=False, init=None):
    cfg, model, am, chain, w, pri = loaded
    raw, i1 = stage1(cp, kind, Cn)
    chunks = am3.chunks_for(cp, cp.vids["val"], pri, w)
    raw2, i2 = am3.fit_stage2_free(kind, Cn, raw, chunks, chain, init=init, tie_beta1=tie)
    return am3.finish(kind, Cn, raw2, cp, {**i1, **i2, "stage2": "label-free, validation answers"}), raw2


def build(cp, spec, loaded):
    if spec == "ck":
        return am3.Single(loaded[2], loaded[0]["categories"])
    kind, Cn, mode, tie = parse(spec)
    if mode == "L":
        return labelled(cp, kind, Cn, tie)[0]
    return free(cp, kind, Cn, loaded, tie)[0]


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
