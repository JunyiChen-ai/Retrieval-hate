"""Dump this repository's fixed cohort ids (train / val / test) for the three corpora. CPU only, no hashes.

  python baseline_dump_cohorts.py <scratch_dir>

writes <scratch_dir>/baseline_cohort_ids.json (read by baseline_local_vera_clara_lavad.py) and <scratch_dir>/ids.py
(two Python assignments, IDS = {corpus: test ids} and IDS_ALL = {corpus: {train, val, test}}), which is prepended to
the remote counting scripts on stdin: cat <scratch_dir>/ids.py baseline_<x>.py | ssh -o BatchMode=yes <host> 'python3 -'.
Nothing is written under runs/ (the id lists are 175 KB; the ledger keeps one result file).

hier_evidence_common.load_fixed_cohort is tried first. On uoa-lab2 (2026-12-12) it raises "missing baseline
features in train" for a corpus whose feature cache is no longer on this disk, so the fallback repeats its split /
GT logic (hate_common.data.load_split, gt_arrays; val / test ids restricted to videos with GT) without the
feature-presence check. The feature check never changes val / test ids (it raises or passes); in DeHate train it
drops 8bAfN6vXoIZp, which the fallback also drops.
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import hier_evidence_common as hc
from hate_common import data as hdata
out = {}
for c in ("hatemm", "hateclipseg", "dehate"):
    try:
        labels, ids, gt, _ = hc.load_fixed_cohort(c)
        gt = gt["test"]
        how = "load_fixed_cohort"
    except ValueError as e:
        how = "fallback (%s)" % e
        labels = hdata.load_labels(c)
        ids = {s: hdata.load_split(c, s) for s in ("train", "val", "test")}
        g = {s: hdata.gt_arrays(c, s) for s in ("val", "test")}
        for s in ("val", "test"):
            ids[s] = [v for v in ids[s] if v in g[s]]
        if c == "dehate":
            ids["train"] = [v for v in ids["train"] if v != "8bAfN6vXoIZp"]
        gt = g["test"]
    out[c] = {k: list(ids[k]) for k in ("train", "val", "test")}
    out[c]["how"] = how
    out[c]["test_seconds"] = {v: int(len(gt[v])) for v in ids["test"]}
    out[c]["n_hateful"] = {k: int(sum(labels[v] for v in ids[k])) for k in ("train", "val", "test")}
    print(c, how, {k: len(out[c][k]) for k in ("train", "val", "test")}, "hateful", out[c]["n_hateful"],
          "test seconds", sum(out[c]["test_seconds"].values()), file=sys.stderr)
dest = Path(sys.argv[1])
(dest / "baseline_cohort_ids.json").write_text(json.dumps(out))
(dest / "ids.py").write_text("IDS = %s\nIDS_ALL = %s\n" % (
    json.dumps({c: v["test"] for c, v in out.items()}),
    json.dumps({c: {s: v[s] for s in ("train", "val", "test")} for c, v in out.items()})))
