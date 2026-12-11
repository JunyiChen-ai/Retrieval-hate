"""[M2] sparse training calls: the revision-7 first-level search (experiments/20261110_prior_weight/
search_first_level.py: same architecture, loss, search space, trial budget rule) with at most `train_calls` asked
nodes per training video and `val_calls` per validation video for the prior-weight fit (src/qtl/train.py,
data.sparse_keys), passed with --extra-config '{"train_calls": k, "val_calls": k}'."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from qtl.search import main

EXTRA_DEFAULTS = {"answer_source": "soft_both", "node_prior": True, "answer_model": "anchored_shared",
                  "length_term": True, "prior_weight": "loc", "first_level": "validated",
                  "train_calls": 0, "val_calls": 0}

if __name__ == "__main__":
    main(train_entry=str(Path(__file__).with_name("train.py")), extra_defaults=EXTRA_DEFAULTS)
