"""Shared pieces of checklist items E1 / E5 (research-wiki/REVISION_CHECKLIST.md).

Everything that already exists in the official evaluator comes from it: the frozen gold arrays and video labels
(scripts/reproduction_baselines/hate_common/data.py), the three main metrics (eval_baseline_scores.evaluate_scores ->
scripts/duplex/frame_eval_common.evaluate) and the two rank statistics (frame_eval_common.rank_roc_auc /
average_precision), which are also the only statistics applied to the new groupings (video level, positive-only,
Oracle-G, bootstrap resamples). New here: the registry of score files, the video-level aggregations, the segment
proposal + mAP@tIoU protocol and the paired bootstrap by video. CPU only.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "reproduction_baselines"))
sys.path.insert(0, str(ROOT / "scripts" / "duplex"))

from hate_common import data as hdata                    # noqa: E402
import frame_eval_common as fec                          # noqa: E402
from eval_baseline_scores import evaluate_scores         # noqa: E402

CORPORA = ("hatemm", "hateclipseg", "dehate")
SEEDS = (234, 2025, 3407)
METS = ("ap", "roc", "within")
OUT = ROOT / "runs" / "20261212_halt_revision" / "e1_e5"

HF = ROOT / "runs" / "20261115_hf_baselines"
LEG = Path.home() / "Hate-follow-up/runs/legacy_lab2_results_pre20261004/reproduction/official_val/final"
DH = ROOT / "runs" / "20260926_dehate_external" / "baselines" / "final"
DH2 = ROOT / "runs" / "20261118_dehate_vera_cmhkf"
HALT = ROOT / "runs" / "20261130_dynamic_query" / "scores_O"


# ------------------------------------------------------------------ registry
def _hf(name, seeds=True):
    def f(corpus):
        tags = [f"seed{s}" for s in SEEDS] if seeds else ["single"]
        return [(t, HF / name / corpus / t / "scores.jsonl", "score_av") for t in tags]
    return f


def _legacy(method, branch, dehate_root=DH, seeds=SEEDS, dehate=None):
    def f(corpus):
        out = []
        for s in seeds:
            root = (dehate_root if corpus == "dehate" else LEG) / method / corpus / f"seed_{s}"
            p = root / "scores.jsonl"
            if not p.exists():
                p = root / corpus / "scores.jsonl"          # MultiHateLoc writes one level deeper
            out.append((f"seed{s}", p, branch))
        return out
    if dehate is None:
        return f
    return lambda corpus: dehate(corpus) if corpus == "dehate" else f(corpus)


def _vera(corpus):
    if corpus == "dehate":
        return [("single", DH2 / "vera" / "final" / "scores.jsonl", "score_official_postprocessed")]
    return [("single", LEG / "vera" / corpus / "seed_234" / "scores.jsonl", "score_official_postprocessed")]


def _halt(corpus):
    return [(f"seed{s}", HALT / corpus / f"seed{s}" / "scores_test_fixed8.jsonl", "score_av") for s in SEEDS]


# (row name as in paper Table 1, group, source function, paper numbers AP/ROC/W-AUC for HateMM, HCS, DeHate)
TABLE1 = [
    ("BERT", "unimodal", _hf("BERTpMIL"), (38.3, 63.6, 51.9, 55.0, 51.4, 49.0, 17.2, 64.5, 55.7)),
    ("CLIP", "unimodal", _hf("CLIPpMIL"), (45.8, 72.0, 52.3, 52.2, 49.5, 51.5, 13.1, 64.2, 51.6)),
    ("wav2vec 2.0", "unimodal", _hf("wav2vec2pMIL"), (44.2, 69.2, 56.1, 48.1, 43.2, 47.6, 8.2, 54.2, 52.0)),
    ("VadCLIP", "weak", _legacy("vadclip", "score_mlp", dehate=_hf("VadCLIP_fixed_preset")),
     (36.8, 64.2, 44.2, 52.5, 50.4, 53.3, 11.6, 62.7, 44.5)),
    ("CMHKF", "weak", _legacy("cmhkf", "score_align", dehate_root=DH2 / "cmhkf" / "final"),
     (42.9, 70.8, 44.2, 51.5, 48.7, 50.8, 13.4, 66.6, 52.8)),
    ("MACIL-SD", "weak", _legacy("macilsd", "score_av"), (57.3, 80.7, 59.5, 51.6, 47.7, 51.6, 8.8, 56.2, 53.0)),
    ("MultiHateLoc", "weak", _legacy("multihateloc", "score_fused"),
     (49.6, 72.9, 63.2, 53.9, 52.4, 52.4, 12.9, 61.1, 54.6)),
    ("DSANet", "weak", _legacy("dsanet", "score_mlp"), (45.2, 72.2, 52.6, 55.4, 52.8, 54.5, 12.0, 63.2, 48.6)),
    ("Fed-WSVAD", "weak", _legacy("fed_wsvad_3client", "score_align"),
     (44.2, 72.9, 52.0, 56.2, 50.9, 51.0, 17.4, 70.1, 50.8)),
    ("AVadCLIP", "weak", _hf("AVadCLIP"), (43.5, 67.8, 48.1, 55.5, 53.1, 56.1, 13.8, 64.1, 49.9)),
    ("SAGE", "weak", _hf("SAGE"), (50.3, 73.1, 61.6, 55.3, 54.5, 50.6, 11.0, 59.3, 57.2)),
    ("CLARA", "weak", _hf("CLARA"), (62.8, 87.2, 54.9, 54.9, 53.4, 52.2, 19.3, 77.4, 47.7)),
    ("VERA", "vlm", _vera, (37.3, 62.2, 55.9, 61.9, 60.5, 56.2, 14.7, 58.7, 54.5)),
    ("PRISM", "vlm", _hf("PRISM", False), (45.0, 72.3, 62.6, 66.6, 66.2, 57.1, 11.1, 54.2, 55.5)),
    ("VideoMind", "vlm", _hf("VideoMind", False), (39.9, 68.0, 65.8, 61.8, 57.2, 56.5, 8.9, 56.8, 60.3)),
    ("MARS", "vlm", _hf("MARS_Qwen3-VL-8B", False), (52.8, 79.1, 61.1, 69.0, 67.7, 62.1, 16.3, 69.2, 59.7)),
    ("EventVAD", "vlm", _hf("EventVAD_Qwen3-VL-8B", False), (51.0, 76.2, 58.3, 64.6, 64.9, 59.7, 14.0, 63.8, 61.3)),
    ("Qwen3-VL-8B", "vlm", _hf("Qwen3-VL-8B_[w4]", False), (51.2, 77.2, 58.9, 68.7, 67.0, 59.7, 16.4, 66.9, 59.6)),
    ("InternVL3.5-8B", "vlm", _hf("InternVL3.5-8B_[w4]", False),
     (51.7, 76.1, 60.5, 68.7, 66.0, 59.9, 18.2, 67.6, 61.1)),
    ("HALT (Ours)", "ours", _halt, (72.7, 89.8, 79.7, 70.9, 70.0, 60.9, 30.5, 78.6, 69.2)),
]
# Dense fixed-window prompting runs that exist in runs/20261115_hf_baselines but are not rows of Table 1: group
# "vlm_appendix" = the rows of the paper's appendix window table (tab:vlm_windows: 8 s, 16 s, 32 s, All, No-Text);
# group "vlm_unpublished" = the taxonomy-question prompt variant, which is in no table of the paper. Supplementary.
SUPP = []
for _m in ("Qwen3-VL-8B", "InternVL3.5-8B"):
    SUPP += [(f"{_m} 8s", "vlm_appendix", _hf(_m, False), None),
             (f"{_m} 16s", "vlm_appendix", _hf(f"{_m}_[w16]", False), None),
             (f"{_m} 32s", "vlm_appendix", _hf(f"{_m}_[w32]", False), None),
             (f"{_m} All", "vlm_appendix", _hf(f"{_m}_[wall]", False), None),
             (f"{_m} 8s no-text", "vlm_appendix", _hf(f"{_m}_[notext]", False), None),
             (f"{_m} 8s taxonomy question", "vlm_unpublished", _hf(f"{_m}_[qtax]", False), None)]
ROWS = {r[0]: r for r in TABLE1 + SUPP}


def paper_numbers(name, corpus):
    p = ROWS[name][3]
    if p is None:
        return None
    i = CORPORA.index(corpus) * 3
    return [x / 100.0 for x in p[i:i + 3]]


# ------------------------------------------------------------------ loading
_COHORT = {}


def cohort(corpus, split="test"):
    """(gold arrays {video: uint8 (T,)}, video labels {video: 0/1}, ids of hateful videos, sorted video ids)."""
    key = (corpus, split)
    if key not in _COHORT:
        gt = hdata.gt_arrays(corpus, split)
        labels = hdata.load_labels(corpus)
        for v in gt:                                       # video label = "has a positive second" on the gold grid
            assert int(labels[v]) == int(gt[v].max() > 0), (corpus, split, v)
        _COHORT[key] = (gt, {v: int(labels[v]) for v in gt}, {v for v in gt if labels[v] == 1}, sorted(gt))
    return _COHORT[key]


def load_scores(path, branch, gt):
    """{video: float64 (T,)} for exactly the gold cohort (extra videos, e.g. HateMM hate_video_427, dropped)."""
    rec = hdata.load_scores_jsonl(str(path))
    out = {}
    for v in gt:
        if v not in rec:
            raise ValueError(f"{path}: video {v} missing")
        s = np.asarray(rec[v][branch], dtype=np.float64)
        if s.shape != gt[v].shape or not np.isfinite(s).all():
            raise ValueError(f"{path}: video {v} shape {s.shape} vs gold {gt[v].shape} or non-finite")
        out[v] = s
    return out


def row_runs(name, corpus, split="test"):
    """[(seed tag, path, scores)] of one registry row; [] when the row has no file for the corpus."""
    gt = cohort(corpus, split)[0]
    out = []
    for tag, path, branch in ROWS[name][2](corpus):
        if not Path(path).exists():
            return []
        out.append((tag, str(path), load_scores(path, branch, gt)))
    return out


# ------------------------------------------------------------------ official metrics (evaluator)
def official(scores, gt, hate_ids):
    """The three main metrics from the official evaluator, plus its per-video AUCs."""
    r = evaluate_scores(scores, gt, hate_ids)
    assert r["n_videos_missing_from_scores"] == 0 and r["n_videos_not_in_gold"] == 0
    return {"ap": r["pr_auc"], "roc": r["roc_auc"], "within": r["per_video"]["macro_auc"],
            "n_within": r["per_video"]["n_videos_both_classes"]}, r["per_video"]["per_video_auc"]


def pooled(scores, gt, vids):
    """Pooled AP / ROC of the official evaluator over a subset (or re-weighting) of videos."""
    r = fec.evaluate({i: (scores[v], gt[v]) for i, v in enumerate(vids)}, macro_over=set())
    return r["pr_auc"], r["roc_auc"]


# ------------------------------------------------------------------ E1 (1) video level
def topk_mean(s):
    """Mean of the k = floor(T / 16) + 1 largest per-second scores (the top-k MIL video score of Sultani-style
    WS-VAD: RTFM, VadCLIP and successors)."""
    k = len(s) // 16 + 1
    return float(np.sort(s)[-k:].mean())


def video_level(values, labels, vids):
    """Video-level ROC-AUC / AP of one score per video, with the evaluator's rank statistics."""
    x = np.asarray([values[v] for v in vids], dtype=np.float64)
    y = np.asarray([labels[v] for v in vids])
    return {"roc": fec.rank_roc_auc(x, y), "ap": fec.average_precision(x, y)}


# ------------------------------------------------------------------ E1 (2) positive-only and Oracle-G
def positive_only(scores, gt, hate_ids, vids):
    ap, roc = pooled(scores, gt, [v for v in vids if v in hate_ids])
    return {"ap": ap, "roc": roc}


def oracle_g(scores, gt, labels, vids, mode="multiply"):
    """Scores of every video multiplied by its true label Y (mode "multiply", the checklist definition), then the
    official pooled metrics on the full test set. mode "floor": seconds of non-hateful videos are placed strictly
    below every second of every hateful video (-1; all scores are checked to be >= 0), which differs from
    "multiply" only where a hateful video has seconds scored exactly 0 (they then no longer tie with the
    non-hateful videos)."""
    assert all(scores[v].min() >= 0 for v in vids), "Oracle-G assumes non-negative scores"
    if mode == "multiply":
        sc = {v: scores[v] * labels[v] for v in vids}
    else:
        sc = {v: scores[v] if labels[v] == 1 else np.full(len(scores[v]), -1.0) for v in vids}
    ap, roc = pooled(sc, gt, vids)
    return {"ap": ap, "roc": roc}


# ------------------------------------------------------------------ E1 (3) segments, mAP@tIoU
TIOUS = (0.1, 0.2, 0.3, 0.4, 0.5)
ALPHAS = tuple(round(0.1 * i, 1) for i in range(1, 10))


def runs_of(mask):
    """Maximal runs of True in a boolean vector as half-open [start, end) second intervals."""
    m = np.concatenate([[0], np.asarray(mask, dtype=np.int8), [0]])
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0].tolist(), np.where(d == -1)[0].tolist()))


def tiou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    return inter / float((a[1] - a[0]) + (b[1] - b[0]) - inter)


def proposals(s, nms=0.5, scoring="inner", alphas=ALPHAS):
    """Segment proposals of one video from its per-second scores; no label, no learned or tuned quantity.
    Thresholds: min + alpha (max - min) of the video's own scores, alpha = 0.1 ... 0.9; every maximal run of seconds
    above a threshold is a proposal (a constant-score video gives the whole video as its one proposal).
    Confidence "inner": mean per-second score inside the proposal. "oic": inner mean - mean of the outer margin
    (a quarter of the proposal length on each side, at least 1 s) + 0.2 x the video's top-k mean (outer-inner
    contrast with the constants of the public WS-TAL implementations). Greedy NMS at temporal IoU `nms`."""
    T = len(s)
    lo, hi = float(s.min()), float(s.max())
    segs = set()
    if hi == lo:
        segs.add((0, T))
    else:
        for a in alphas:
            segs.update(runs_of(s > lo + a * (hi - lo)))
    vid_score = topk_mean(s) if scoring == "oic" else 0.0
    cand = []
    for (a, b) in segs:
        inner = float(s[a:b].mean())
        if scoring == "inner":
            conf = inner
        else:
            m = max(1, int(round(0.25 * (b - a))))
            outer = np.concatenate([s[max(0, a - m):a], s[b:min(T, b + m)]])
            conf = inner - (float(outer.mean()) if len(outer) else 0.0) + 0.2 * vid_score
        cand.append((conf, a, b))
    cand.sort(key=lambda c: (-c[0], c[1], c[2]))
    keep = []
    for c in cand:
        if all(tiou((c[1], c[2]), (k[1], k[2])) <= nms for k in keep):
            keep.append(c)
    return keep


def segment_map(scores, gt, vids, nms=0.5, scoring="inner", tious=TIOUS):
    """AP at each temporal IoU for the single class "hateful segment" (ActivityNet protocol: all proposals of all
    test videos in one list by confidence; a proposal is a true positive when its IoU with a not yet matched gold
    segment of its video reaches the threshold, taking the gold segment of largest IoU; interpolated AP). Gold
    segments = maximal runs of positive seconds of the frozen 1 fps gold arrays. Ties in confidence are ordered by
    a fixed pseudo-random video order (the same for every method), then by start time."""
    rank = {v: r for v, r in zip(sorted(vids), np.random.default_rng(0).permutation(len(vids)))}
    gts = {v: runs_of(gt[v] > 0) for v in vids}
    n_gt = sum(len(g) for g in gts.values())
    props = []
    for v in vids:
        props += [(c, rank[v], a, b, v) for (c, a, b) in proposals(scores[v], nms, scoring)]
    props.sort(key=lambda p: (-p[0], p[1], p[2]))
    out = {}
    for thr in tious:
        matched = {v: np.zeros(len(g), dtype=bool) for v, g in gts.items()}
        tp = np.zeros(len(props))
        for i, (_, _, a, b, v) in enumerate(props):
            ious = [tiou((a, b), g) for g in gts[v]]
            for j in np.argsort(ious)[::-1] if ious else []:
                if ious[j] < thr:
                    break
                if not matched[v][j]:
                    matched[v][j] = True
                    tp[i] = 1
                    break
        ctp = np.cumsum(tp)
        rec = ctp / max(n_gt, 1)
        prec = ctp / np.arange(1, len(props) + 1)
        mprec = np.concatenate([[0], prec, [0]])
        mrec = np.concatenate([[0], rec, [1]])
        for k in range(len(mprec) - 2, -1, -1):
            mprec[k] = max(mprec[k], mprec[k + 1])
        idx = np.where(mrec[1:] != mrec[:-1])[0] + 1
        out[f"{thr:.1f}"] = float(np.sum((mrec[idx] - mrec[idx - 1]) * mprec[idx]))
    out["avg"] = float(np.mean([out[f"{t:.1f}"] for t in tious]))
    out["n_proposals"] = len(props)
    out["n_gt_segments"] = n_gt
    return out


# ------------------------------------------------------------------ E5 paired bootstrap by video
def resample_indices(n_videos, n_boot, seed):
    """n_boot resamples of the test videos with replacement (rows = resamples). One table per corpus, shared by
    every method and seed, so that all comparisons are paired."""
    return np.random.default_rng(seed).integers(0, n_videos, size=(n_boot, n_videos))


def boot_chunk(args):
    """Worker: the three official metrics of several score sets on a chunk of resamples.
    Pooled AP / ROC: frame_eval_common.average_precision / rank_roc_auc on the concatenated seconds of the
    resampled videos (a video drawn twice contributes its seconds twice). Within: mean of the evaluator's per-video
    AUCs over the drawn hateful videos with both classes (drawn twice = counted twice)."""
    idx, sets, labels_cat, pv_auc = args
    import frame_eval_common as fec_                       # noqa: F811  (worker process)
    out = np.empty((len(idx), len(sets), 3))
    for r, row in enumerate(idx):
        y = np.concatenate([labels_cat[i] for i in row])
        for k, s in enumerate(sets):
            x = np.concatenate([s[i] for i in row])
            out[r, k, 0] = fec_.average_precision(x, y)
            out[r, k, 1] = fec_.rank_roc_auc(x, y)
            a = pv_auc[k][row]
            out[r, k, 2] = np.nanmean(a)
    return out


def bootstrap_metrics(score_sets, gt, hate_ids, vids, idx, workers=12):
    """(n_boot, n_sets, 3) AP / ROC / within of every score set on every resample; score_sets: list of
    {video: scores}. The per-video AUC of a set is the official evaluator's (NaN where it is undefined or the video
    is not hateful)."""
    from concurrent.futures import ProcessPoolExecutor
    labels_cat = [np.asarray(gt[v]) for v in vids]
    sets, pv = [], []
    for sc in score_sets:
        sets.append([sc[v] for v in vids])
        _, auc = official(sc, gt, hate_ids)
        pv.append(np.asarray([auc.get(v, np.nan) for v in vids]))
    chunks = np.array_split(idx, max(1, min(len(idx) // 50, workers * 8)))
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(boot_chunk, [(c, sets, labels_cat, pv) for c in chunks]))
    return np.concatenate(parts, axis=0)


def boot_summary(point_a, point_b, boot_a, boot_b):
    """Paired comparison A - B from the resample values (n_boot,) of each: point difference, 95% percentile
    intervals of A, B and A - B, and p-values p_one = (#{diff* <= 0} + 1) / (n + 1) (H1: A > B) and
    p_two = min(1, 2 min(p_one, (#{diff* >= 0} + 1) / (n + 1)))."""
    d = boot_a - boot_b
    n = len(d)
    p_le = (int((d <= 0).sum()) + 1) / (n + 1)
    p_ge = (int((d >= 0).sum()) + 1) / (n + 1)
    q = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]   # noqa: E731
    return {"a": float(point_a), "b": float(point_b), "diff": float(point_a - point_b),
            "a_ci95": q(boot_a), "b_ci95": q(boot_b), "diff_ci95": q(d), "boot_diff_mean": float(d.mean()),
            "boot_diff_se": float(d.std(ddof=1)), "p_one_sided": p_le, "p_two_sided": min(1.0, 2 * min(p_le, p_ge)),
            "n_boot": n, "n_boot_diff_le_0": int((d <= 0).sum())}


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float) + "\n")
    os.replace(tmp, path)
