#!/usr/bin/env python3
"""Validation cohort for dense.py --split val (reviewer_additions/README.md part D), in the format the snapshot reads
from LF_ALT_COHORT_DIR. Written under runs/20261212_halt_revision/e2_same_vlm_dense/_val_cohort/ (nothing in data/):
  <Corpus>.txt              validation ids of this repository's fixed cohort that have a per-second GT array
                            (hate_common.data.load_split(corpus, "val") filtered by gt_arrays(corpus, "val"), the ids
                            evaluate.py evaluates)
  <Corpus>_manifest.jsonl   {"dataset", "video_id", "duration", "video_path"}; duration = container duration from
                            ffprobe (format=duration) of the raw video under ~/data/<Corpus>/
  asr/<Corpus>/timestamped_chunks.jsonl   the validation videos' rows of the snapshot's
                            data/asr_whisper_large_v3/<Corpus>/all_splits_chunks.jsonl, copied unchanged (Whisper
                            large-v3 segments of every split, same script as the test file; see that directory's
                            PROVENANCE.md). The snapshot's default file holds test rows only for HateMM and DeHate.
Check printed: ffprobe duration against the test manifest's duration for the first 20 test videos of each corpus.

    python make_val_cohort.py        # CPU, env HateVideo
"""
import glob
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import hier_evidence_common as hc                                       # noqa: E402,F401  (puts hate_common on the path)
from hate_common import data as hdata                                   # noqa: E402

OUT = ROOT / "runs" / "20261212_halt_revision" / "e2_same_vlm_dense"
SNAP = OUT / "_hf_code_16104f5"
DS = {"hatemm": "HateMM", "hateclipseg": "HateClipSeg", "dehate": "DeHate"}
SUBDIRS = {"HateMM": ("video",), "HateClipSeg": ("videos",), "DeHate": ("val", "video")}


def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                       capture_output=True, text=True, check=True)
    return float(r.stdout.strip())


def main():
    dest = OUT / "_val_cohort"
    for corpus, D in DS.items():
        gt = hdata.gt_arrays(corpus, "val")
        ids = [v for v in hdata.load_split(corpus, "val") if v in gt]
        assert set(ids) == set(gt), "validation GT coverage mismatch for %s" % corpus
        rows = []
        for v in ids:
            cand = [p for sub in SUBDIRS[D] for p in sorted(glob.glob(os.path.expanduser(f"~/data/{D}/{sub}/{v}.*")))]
            assert cand, "no raw video for %s %s" % (D, v)
            rows.append({"dataset": D, "video_id": v, "duration": probe(cand[0]), "video_path": cand[0]})
        asr = {}
        for line in open(SNAP / "data" / "asr_whisper_large_v3" / D / "all_splits_chunks.jsonl"):
            r = json.loads(line)
            if r["video_id"] in gt:
                asr[r["video_id"]] = line
        assert set(asr) == set(ids), "validation videos without a Whisper row: %s" % sorted(set(ids) - set(asr))[:5]
        (dest / "asr" / D).mkdir(parents=True, exist_ok=True)
        (dest / (D + ".txt")).write_text("".join(v + "\n" for v in ids))
        with open(dest / (D + "_manifest.jsonl"), "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        with open(dest / "asr" / D / "timestamped_chunks.jsonl", "w") as fh:
            for v in ids:
                fh.write(asr[v])
        n_err = sum(bool(json.loads(asr[v]).get("error")) for v in ids)
        dgt = [r["duration"] - len(gt[r["video_id"]]) for r in rows]
        print("%s: %d validation videos, %.0f s; Whisper rows with an error (no audio, read as no speech): %d; "
              "duration - GT seconds: min %.2f max %.2f" % (D, len(ids), sum(r["duration"] for r in rows), n_err,
                                                              min(dgt), max(dgt)))
        diffs = []
        for i, line in enumerate(open(SNAP / "data" / "rh_hcs_split" / "cohort" / (D + "_manifest.jsonl"))):
            if i >= 20:
                break
            r = json.loads(line)
            p = r["video_path"] if os.path.isfile(r["video_path"]) else next(iter(
                glob.glob(os.path.expanduser(f"~/data/{D}/*/{r['video_id']}.*"))), None)
            if p:
                diffs.append(abs(probe(p) - float(r["duration"])))
        print("  check on %d test videos: |ffprobe duration - test manifest duration| max %.3f s" % (len(diffs), max(diffs)))


if __name__ == "__main__":
    main()
