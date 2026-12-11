"""[Reviewer additions, part D] Validation-selected window of the naive dense VLM baselines. No metric is computed
here; every number is read from an evaluator output file.

Models: Qwen2.5-VL-7B, Qwen3-VL-8B, InternVL3.5-8B. Windows: 4 s, 8 s, 16 s, 32 s, whole video (All), with transcript.
Validation metrics: runs/20261212_halt_revision/e2_same_vlm_dense/<model>_<w>/<corpus>_val/metrics.json (dense.py
  --split val + evaluate.py: this repository's validation ids and per-second GT, the unified evaluator).
Test metrics: Qwen2.5-VL-7B from runs/20261212_halt_revision/e2_same_vlm_dense/<model>_<w>/<corpus>/metrics.json;
  Qwen3-VL-8B and InternVL3.5-8B from runs/20261115_hf_baselines/<model>[_[<w>]]/<corpus>/single/metrics.json (the
  rows of tab:vlm_windows, experiments/20261115_hf_baselines/reeval.py).
Rule: per model and corpus the window with the highest validation (pooled AP + pooled ROC) / 2 (primary; the
project's objective); also the window each single validation metric (AP, ROC, within-video AUC) would pick, and the
window with the highest test (AP + ROC) / 2. Ties: the first in the order 4, 8, 16, 32, All.

    python select.py
Output: runs/20261212_halt_revision/reviewer_additions/d_val_window/selection.json (+ printed table)
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DENSE = ROOT / "runs/20261212_halt_revision/e2_same_vlm_dense"
HF = ROOT / "runs/20261115_hf_baselines"
OUT = ROOT / "runs/20261212_halt_revision/reviewer_additions/d_val_window"
MODELS = ("Qwen2.5-VL-7B", "Qwen3-VL-8B", "InternVL3.5-8B")
WINDOWS = ("w4", "w8", "w16", "w32", "wall")
LABEL = {"w4": "4 s", "w8": "8 s", "w16": "16 s", "w32": "32 s", "wall": "All"}
CORPORA = ("hatemm", "hateclipseg", "dehate")
METS = ("ap", "roc", "within")


def read(path):
    if not path.exists():
        return None
    r = json.loads(path.read_text())["results"]["score_av"]
    return {"ap": r["pr_auc"], "roc": r["roc_auc"], "within": r["per_video"]["macro_auc"],
            "file": str(path.relative_to(ROOT))}


def test_file(model, w, corpus):
    if model == "Qwen2.5-VL-7B":
        return DENSE / f"{model}_{w}" / corpus / "metrics.json"
    return HF / (model if w == "w8" else f"{model}_[{w}]") / corpus / "single" / "metrics.json"


def obj(m):
    return (m["ap"] + m["roc"]) / 2


def main():
    res = {}
    for model in MODELS:
        for corpus in CORPORA:
            val = {w: read(DENSE / f"{model}_{w}" / (corpus + "_val") / "metrics.json") for w in WINDOWS}
            test = {w: read(test_file(model, w, corpus)) for w in WINDOWS}
            miss = [f"val {w}" for w in WINDOWS if val[w] is None] + [f"test {w}" for w in WINDOWS if test[w] is None]
            if miss:
                print(f"{model} {corpus}: missing {miss} -- skipped")
                continue
            sel = max(WINDOWS, key=lambda w: obj(val[w]))
            best = max(WINDOWS, key=lambda w: obj(test[w]))
            by = {k: max(WINDOWS, key=lambda w: val[w][k]) for k in METS}
            r = {"val": val, "test": test, "selected": sel, "selected_by_single_val_metric": by, "test_best": best,
                 "test_gap_selected_minus_best": {k: test[sel][k] - test[best][k] for k in METS}}
            res.setdefault(model, {})[corpus] = r
            f = lambda m: "/".join("%.1f" % (100 * m[k]) for k in METS)
            print(f"{model:15s} {corpus:11s} | val picks {LABEL[sel]:4s} (val {f(val[sel])}) -> test {f(test[sel])} | "
                  f"test-best {LABEL[best]:4s} test {f(test[best])} | gap AP/ROC/W "
                  + "/".join("%+.1f" % (100 * r['test_gap_selected_minus_best'][k]) for k in METS)
                  + " | single-metric picks AP %s ROC %s W %s" % tuple(LABEL[by[k]] for k in METS))
            for w in WINDOWS:
                print(f"    {LABEL[w]:4s} val {f(val[w])} | test {f(test[w])}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "selection.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
