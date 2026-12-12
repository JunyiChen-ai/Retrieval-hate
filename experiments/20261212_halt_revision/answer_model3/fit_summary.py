"""One line per fitted model from fit/<corpus>.json (fit_report.py): held-out log-likelihood per answer, parameters,
empirical / model mean levels, class posterior summary."""
import json
import sys

import common as C

for c in (sys.argv[1:] or C.CORPORA):
    f = C.OUT / "fit" / f"{c}.json"
    if not f.exists():
        continue
    d = json.loads(f.read_text())
    print(c, d["n_videos"], "train neg videos", d["n_train_neg"], d["checkpoint"])
    for k, m in d["models"].items():
        ht, hv = m["heldout_test"], m["heldout_val"]
        s = (f"{k:8s} test ll neg {ht['neg']['ll_per_answer']:.3f} pos {ht['pos']['ll_per_answer']:.3f} | "
             f"val neg {hv['neg']['ll_per_answer']:.3f} pos {hv['pos']['ll_per_answer']:.3f}")
        if "P" in m:
            P, lt = m["P"], m["levels_test"]
            if "abc" in m:
                s += " | abc " + " ".join(f"{x:.3f}" for x in m["abc"])
            s += " | " + " ".join(f"{a}={P[a]}" for a in ("alpha", "beta", "sigma") if a in P)
            s += " | level emp/model " + " ".join(f"{lt[x]['mean_level']:.2f}/{lt[x]['model_mean_level']:.2f}"
                                                 for x in ("state0", "state1", "state2"))
            s += (f" | zbar neg sd {lt['zbar_neg']['sd']:.2f} pos mean {lt['zbar_pos']['mean']:.2f} "
                  f"sd {lt['zbar_pos']['sd']:.2f}")
            if "free_nll_per_video_after" in m["info"]:
                s += f" | free nll {m['info']['free_nll_per_video_before']:.2f}->{m['info']['free_nll_per_video_after']:.2f}"
        print(s)
