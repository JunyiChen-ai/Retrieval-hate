"""[M1] table of the Stage A replay: per corpus, trial group (O = test-selected, V = validation-selected) and
variant, the 3-seed mean of test AP / ROC / within at each budget, and the diagnostics."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
R = ROOT / "runs/20261212_halt_revision/m1/stage_a"
KS = ("1", "2", "4", "8", "16", "32", "64", "full")
split = sys.argv[1] if len(sys.argv) > 1 else "test"
keys = sys.argv[2].split(",") if len(sys.argv) > 2 else ["pooled_ap", "within_roc"]
out = {}
for c in ("hatemm", "hateclipseg", "dehate"):
    rows = {}
    for f in sorted((R / c).glob("*__*.json")):
        r = json.loads(f.read_text())
        for tag in r["tags"]:
            rows.setdefault((tag[0], r["variant"]), []).append(r)
    for (g, var), rs in sorted(rows.items()):
        if len(rs) != 3:
            continue
        for k in keys:
            vals = [np.mean([r["budgets"][K][split][k] for r in rs if split in r["budgets"][K]]) for K in KS]
            out[(c, g, var, k)] = vals
            print(f"{c:11s} {g} {var:10s} {k:12s} " + " ".join(f"{100 * v:5.1f}" for v in vals))
    print()
