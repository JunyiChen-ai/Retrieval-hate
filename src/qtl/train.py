"""One trial of the query-tree method (README section 2).

Training: the prior network (model.PriorNet) and the answer model (qtree.AnswerModel) are trained jointly on the
training videos by  -log P(Y | x) - log P(all cached answers of the video | G = Y, x) / n_answers  (exact on the
query tree, qtree.TreeBatch) + lambda * CMAL (MACIL-SD, warm-up min(lamda_cma, lamda_cof * epoch)). The network
never reads an answer.
Checkpoint: the epoch with the highest validation (pooled AP + pooled ROC) / 2, where each validation video is
scored after `val_budget` questions chosen by expected information gain.
Evaluation (val and test, same checkpoint): the policy runs up to `max_calls` questions per video; reported are
fixed per-video budgets, and the adaptive threshold rule at mean budgets B (threshold c_B calibrated on the
validation videos so that their mean number of calls is <= B). summary["test"] = fixed primary_budget questions
per video (README section 2.4, pre-registered primary point). Test numbers go through the shared evaluator.

Revision 1 (README section 7, default prior "chain"): the per-second prior is a CRF over the seconds with a learned
2-state transition (ctree.py); training loss -log P(Y | x) - log P(answers | Y, x) / n_answers, both exact on the
tree; evaluation runs the policy for many videos at once (cpolicy.py) and the adaptive rule stops on the expected
squared-error risk reduction of the chosen question (stop "voi", stopping.py). prior "independent" = revision 0.

Revision 2 (README section 9, the defaults): the answer model is fitted once on the training answers whose state
the label fixes (qtree.fit_anchored: every node of a negative video is state 0, the root of a positive video is
state 1) and then fixed; two states, no length term; the chain is learned (its own learning rate lr_answer); the
network is trained by -log P(Y | x) - log P(answers | Y, x) / n_answers on the tree.

Revision 3 (README section 10, the defaults): chain_form "zero_inflated": P(G = 1 | x) = sigmoid(g) for every video
length; given G = 1 the seconds follow the closed chain with unary logits s_t conditioned on at least one harmful
second; given G = 0 all seconds are 0 (revisions 1-2: "coupled", where the chain's all-zero weight shrinks with the
length and long videos were pushed to "harmful").

Arms (config keys; README section 9 ablations): categories [0] (a, hate only), fusion "flat" (b: questions still
chosen by EIG on the tree posterior, the score is logit(prior) + mean over asked nodes covering t of
[log P(o|s=1) - log P(o|s=0)]), objective "label" (c: the network is trained by the label only, answers used at test
only), order "bfs" (d: evaluation-time question order), prior "independent" (e: seconds independent given the
video state, revision 0), answer_model "joint" (f: the answer model learned jointly with the network from the
data-driven start, revision 1). Diagnostic switches (README section 8): objective "mil" / "posterior", g_head,
chain "hazard", text_sources, n_state 3, length_term.

    python experiments/20260925_query_paradigm/train.py --corpus hatemm --seed 234 --out-dir runs/... [--config c.json]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import socket
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "reproduction_baselines"))
sys.path.insert(0, os.path.join(ROOT, "src"))
from hate_common import runtime                 # noqa: E402
from macilsd.CMA_MIL import CMAL                # noqa: E402
import hier_evidence_common as hc               # noqa: E402
import vlm_verdict                              # noqa: E402
from . import data as qdata                            # noqa: E402
from . import qtree                                    # noqa: E402
from . import policy                                   # noqa: E402
from . import ctree                                    # noqa: E402
from . import cpolicy                                  # noqa: E402
from . import answer_offset                            # noqa: E402
from . import opolicy                                  # noqa: E402
from . import prior_weight as pweight                  # noqa: E402
from . import vpolicy                                  # noqa: E402
from .answer_calib import fit_validation_answer_model  # noqa: E402
from .model import PriorNet, ConstPrior         # noqa: E402

DEFAULTS = {
    "hid_dim": 128, "ffn_dim": 128, "nhead": 4, "dropout": 0.2,
    "lr": 4e-4, "lr_answer": 0.03, "batch_size": 32, "max_epoch": 50, "sched_tmax": 60,
    "lamda_cma": 1.0, "lamda_cof": 0.05, "crop_repeat": 5, "long_T": 512, "topk_div": 16,
    "val_budget": 8, "max_calls": 32, "fixed_budgets": [0, 1, 2, 4, 8, 16, 32], "mean_budgets": [2, 4, 8],
    "primary_budget": 8,
    "n_state": 2, "length_term": False, "categories": [0, 1, 2, 3, 4], "objective": "tree", "order": "eig",
    "fusion": "tree", "prior": "chain", "eval_chunk": 64, "answer_model": "anchored", "g_head": True, "s_head": True,
    "text_sources": ["bert"], "chain": "learned", "boundary": "closed",
    "chain_form": "zero_inflated", "backbone": "macil", "query_level": 0,
    "answer_source": "k30", "node_prior": False,
    "soft_levels": 8, "state1_table": None, "soft5_edges": "fixed",
    "answer_offset": False, "soft_fixed_edges": None,
    "prior_weight": None, "plan": None, "eval_table": None, "first_level": 0,
    "train_calls": 0, "val_calls": 0, "length_slope": "shared",
}
# State-specific length slope (experiments/20261212_halt_revision/reviewer_additions/README.md part C): length_slope
# "state" with answer_model "anchored_shared" = the table of the harmful state gets its own intercept and length slope,
# P(o = l | z = 1, u) = softmax_l(theta_1l + omega_1l u), learned jointly with the network through the answer term of
# the training loss (-log P(answers | G = Y, x) / n_answers; only harmful training videos reach these parameters),
# from the anchored_shared fit as the start (omega_1 = omega_0, theta_1 from the harmful roots), with the chain's
# learning rate lr_answer. The table of state 0 (theta_0, omega_0: negative training videos) stays fixed. "shared"
# (default) = one slope for both states, the answer model fixed before training (revisions 6, 7).
# Sparse VLM calls (experiments/20261212_halt_revision/m2): train_calls k > 0 = every training video has at most k
# asked nodes (data.sparse_keys: the root + depth-stratified random nodes, fixed before training, label-free); the
# level edges, the answer model and the training loss see only these. val_calls k > 0 = the prior weight is fitted on
# at most k such nodes per validation video (the checkpoint choice still runs the policy at val_budget calls; the
# distinct validation nodes it asks over all epochs are counted in summary["val_policy_distinct_calls"]). 0 = all.
# Revision 7, first level (experiments/20261110_prior_weight/README.md section 10): the policy asks the 2^d equal
# windows of tree depth d first (in EIG order; qtree.depth_nodes) and continues greedily over all nodes; d = 0 is the
# greedy policy of revisions 2-6. first_level "validated" = d is a hyper-parameter of the policy at a budget, chosen
# per trained model after training on the validation videos: at every reported budget B the d in 0..floor(log2 B)
# with the largest validation (AP + ROC) / 2 at B calls (ties: the smaller d). Training and the checkpoint choice are
# unchanged (greedy policy); the per-second validation labels enter this choice only (no gradient). first_level 0 =
# the greedy policy alone. first_level "per_video" (experiments/20261130_per_video_depth/README.md section 4,
# vpolicy.py): no validation choice; at every reported budget each video takes first level 0 or floor(log2 B) from
# its own greedy first question (vpolicy.first_level), without labels.
# Revision 7 (experiments/20261110_prior_weight/README.md): prior_weight "loc" / "joint" / "root_all" = label-free
# weights of the prior estimated after every epoch on the validation videos' cached answers (prior_weight.py) and
# used at validation and test (posterior, question choice); plan "disjoint" = budget-aware question plan
# (cpolicy._plan_disjoint; every fixed budget is then its own run of the policy and the threshold rules of this file
# are not evaluated); order "eer" = the plan's value is the expected per-second squared-error reduction; eval_table
# "val3" = at validation and test the three-state answer table with a length slope per state fitted once on the
# validation per-second labels (answer_calib.py, no gradient; the training loss keeps the anchored table).
# Review control E2 (experiments/20261108_astra_review/README.md): soft_fixed_edges = a list of soft_levels - 1 fixed
# p_yes edges instead of the train quantiles; soft_levels 2 with [0.5] = the hard yes / no answer of the same question.
# Revision 6 (experiments/20261101_r5_completion/README.md section 3): answer_offset true = one answer offset per
# video shared by all its answers (answer_offset.py), summed out exactly in the training loss (ctree.log_evidence_mix),
# the posterior and the EIG (opolicy.py); fitted once before training like the anchored model, label-free.
# Revision 5 (README section 17.1): answer_source "soft_both" / "soft_frames" / "soft_text" = the first-token P(Yes)
# under the per-dataset definition (extract_tree_soft.py), binned into soft_levels quantile levels of the training
# answers as a single category (data.configure_source); categories is then forced to [0].
# Revision 4 (README section 15): answer_source "words" = the same questions asked with word-timestamp transcripts
# (README section 14.4; data.load_answers); node_prior true = node potentials of the prior network on every internal
# tree node (model.PriorNet.node_logits, ctree.up phi).
# Diagnostic arms (README section 12): backbone "const" = no content network (two learned scalars, ConstPrior);
# query_level L > 0 = only the nodes of one tree depth (equal windows of L to 2L seconds, qtree.level_nodes) are
# asked, in training (answers used as targets) and at validation / test.
# Revision 2 (README section 9): anchored two-state answer model without length term, learned chain, BERT text row.
# Revision 0/1 settings: n_state 3, length_term True, answer_model "joint" (prior "independent" for revision 0).


def git_describe():
    try:
        return subprocess.run(["git", "log", "-1", "--format=%s (%ad)"], cwd=ROOT, capture_output=True,
                              text=True).stdout.strip()
    except Exception:
        return "unknown"


def group_ap(scores, gt, ids):
    from sklearn.metrics import average_precision_score
    ids = [v for v in ids if v in scores]
    s = np.concatenate([scores[v][:len(gt[v])] for v in ids])
    g = np.concatenate([np.asarray(gt[v])[:len(scores[v])] for v in ids])
    return float(average_precision_score(g, s)) if len(ids) and g.min() != g.max() else None


class Evaluator:
    """Runs the question policy for a set of videos with the current model / answer model."""

    def __init__(self, store, answers, cfg, device, allowed=None):
        self.store, self.answers, self.cfg, self.device = store, answers, cfg, device
        self.allowed = allowed
        self.trees = {}

    def vt(self, v):
        if v not in self.trees:
            self.trees[v] = qtree.VideoTree(self.store.T[v])
        return self.trees[v]

    def run(self, model, am, ids, max_calls, order=None, chain=None, record_voi=False, prior_weight=None,
            priors=None, first_depth=None):
        """first_depth = d >= 1 (revision 7, first_level): the nodes of tree depth d are asked before any other."""
        model.eval()
        out = {}
        if first_depth is not None:
            assert chain is not None and self.allowed is None and int(first_depth) >= 1
            assert not isinstance(am, answer_offset.OffsetAnswerModel) and self.cfg.get("plan") is None
        if isinstance(am, answer_offset.OffsetAnswerModel):     # revision 6: the offset policy (EIG, tree)
            assert chain is not None and self.allowed is None and (order or self.cfg["order"]) == "eig"
            assert prior_weight is None and self.cfg.get("plan") is None
            ids = sorted(ids, key=lambda v: self.store.T[v])
            k = int(self.cfg["eval_chunk"])
            for i in range(0, len(ids), k):
                out.update(opolicy.run_batch(model, self.store, ids[i:i + k], am, chain, self.answers, max_calls,
                                             self.device))
            model.train()
            return out
        if chain is not None:
            ids = sorted(ids, key=lambda v: self.store.T[v])
            k = int(self.cfg["eval_chunk"])
            for i in range(0, len(ids), k):
                first = None if first_depth is None else [
                    set(qtree.depth_nodes(self.store.T[v], int(first_depth)).tolist()) for v in ids[i:i + k]]
                out.update(cpolicy.run_batch(model, self.store, ids[i:i + k], am, chain, self.answers,
                                             self.cfg["categories"], max_calls, self.device,
                                             order or self.cfg["order"], self.cfg["fusion"], record_voi,
                                             None if self.allowed is None else
                                             [self.allowed[v] for v in ids[i:i + k]],
                                             prior_weight=prior_weight, plan=self.cfg.get("plan"), priors=priors,
                                             first=first))
            model.train()
            return out
        assert self.allowed is None, "query_level needs the chain prior"
        assert prior_weight is None and self.cfg.get("plan") is None and first_depth is None, \
            "revision 7 needs the chain prior"
        for v in ids:
            s, g = policy.video_prior(model, self.store, v, self.device)
            vt = self.vt(v)
            asker = policy.Asker(vt, am, self.cfg["categories"])
            out[v] = policy.run_video(vt, s, g, asker, self.answers[v], max_calls, order or self.cfg["order"],
                                      self.cfg["fusion"])
        model.train()
        return out


def at_budget(runs, B):
    return {v: r["scores"][min(B, len(r["eig"]))] for v, r in runs.items()}


def at_threshold(runs, c, rule="eig"):
    calls = {v: policy.stop_calls(r[rule], c) for v, r in runs.items()}
    return {v: r["scores"][calls[v]] for v, r in runs.items()}, calls


def train(corpus, seed, out_dir, cfg, device, num_workers, model_factory=None):
    os.makedirs(out_dir, exist_ok=True)
    log = open(os.path.join(out_dir, "run.log"), "a")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    say("host %s | code: %s | corpus %s seed %d" % (socket.gethostname(), git_describe(), corpus, seed))
    n_cat, n_lev = qdata.configure_source(cfg["answer_source"], int(cfg["soft_levels"]), cfg.get("soft5_edges"),
                                          cfg.get("soft_fixed_edges"))
    if qdata.is_soft5(cfg["answer_source"]):       # revision 5 variant: five categories of soft_levels levels
        cfg["categories"] = [0, 1, 2, 3, 4]
    elif qdata.is_soft(cfg["answer_source"]):      # revision 5: one category of soft_levels levels
        cfg["categories"] = [0]
    with open(os.path.join(out_dir, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)
    with open(os.path.join(out_dir, "run.pid"), "w") as fh:
        fh.write(str(os.getpid()))
    runtime.setup_seed(seed)
    labels, ids, gt, _ = hc.load_fixed_cohort(corpus)
    keep, val_keep = None, None
    if int(cfg["train_calls"]) > 0 or int(cfg["val_calls"]) > 0:
        assert qdata.is_soft(cfg["answer_source"]) and not qdata.is_soft5(cfg["answer_source"])
        if int(cfg["train_calls"]) > 0:
            keep = qdata.sparse_keys(corpus, cfg["answer_source"], ids["train"], int(cfg["train_calls"]), seed)
        if int(cfg["val_calls"]) > 0:
            val_keep = qdata.sparse_keys(corpus, cfg["answer_source"], ids["val"], int(cfg["val_calls"]), seed + 1)
    answers, T_ans = qdata.load_answers(corpus, cfg["answer_source"], keep=keep)
    answers_wfit = answers if val_keep is None else {
        v: {ab: o for ab, o in answers[v].items() if ab in val_keep[v]} for v in ids["val"]}
    val_asked = set()
    if keep is not None or val_keep is not None:
        say("sparse calls: train %d nodes kept (%.2f per video), prior-weight fit %d validation nodes (%.2f per video)"
            % (sum(len(answers[v]) for v in ids["train"]), np.mean([len(answers[v]) for v in ids["train"]]),
               sum(len(answers_wfit[v]) for v in ids["val"]), np.mean([len(answers_wfit[v]) for v in ids["val"]])))
    if qdata.is_soft(cfg["answer_source"]):
        say("soft answers %s: %d category x %d levels, edges (%s) %s" % (
            cfg["answer_source"], n_cat, n_lev,
            cfg.get("soft5_edges") if qdata.is_soft5(cfg["answer_source"]) else
            ("train quantiles" if cfg.get("soft_fixed_edges") is None else "fixed"),
            np.round(qdata.SOFT_EDGES[(corpus, cfg["answer_source"])], 4).tolist()))
    all_ids = ids["train"] + ids["val"] + ids["test"]
    missing = [v for v in all_ids if v not in answers]
    assert not missing, "videos without tree answers: %d (%s)" % (len(missing), missing[:5])
    store = qdata.Store(corpus, all_ids, cfg["text_sources"])
    bad = [v for v in all_ids if store.T[v] != T_ans[v]]
    assert not bad, "tree T differs from the 1-fps grid for %s" % bad[:5]
    say("videos train/val/test %d/%d/%d; missing text rows %d" % (len(ids["train"]), len(ids["val"]),
                                                                  len(ids["test"]), store.n_missing_text))
    train_obs = {v: qdata.observed(answers[v], store.T[v]) for v in ids["train"]}
    allowed = None
    if int(cfg["query_level"]) > 0:              # diagnostic arm: one tree depth only (README section 12)
        allowed = {v: set(qtree.level_nodes(store.T[v], int(cfg["query_level"])).tolist()) for v in all_ids}
        for v, (n_id, o_, l_) in list(train_obs.items()):
            keep = np.isin(n_id, np.asarray(sorted(allowed[v])))
            train_obs[v] = (n_id[keep], o_[keep], l_[keep])
        say("query_level %d: %.1f training answers per video (median windows per test video %d)" % (
            int(cfg["query_level"]), np.mean([len(o[0]) for o in train_obs.values()]),
            int(np.median([len(allowed[v]) for v in ids["test"]]))))
    ta = [(labels[v], [(a, b, store.T[v], o) for (a, b), o in answers[v].items()]) for v in ids["train"]]
    n_state = int(cfg["n_state"])
    loglen = np.log([b - a for v in ids["train"] for (a, b) in answers[v]])
    anchored = cfg["answer_model"] in ("anchored", "refit", "anchored_ext", "anchored_shared")
    if cfg["answer_model"] == "anchored_ext":
        # Revision 5 step 3 (README section 17.3): three states; states 0 (negative videos) and 2 (positive roots)
        # fitted as the anchored model, state 1 (nodes of positive videos without hate) from an external table
        # estimated WITHOUT per-second labels (multiview_check.py, three views of the same VLM) or, as the
        # fallback, from validation labels; the file names its source. No length term.
        assert n_state == 3 and not cfg["length_term"] and cfg["state1_table"], "anchored_ext: n_state 3, a table"
        th2, _om2, n_fit = qtree.fit_anchored(ta, loglen.mean(), loglen.std(), False)
        tab = json.load(open(cfg["state1_table"]))
        assert int(tab["levels"]) == qtree.N_LEV and len(cfg["categories"]) == 1, "one soft category"
        theta0 = np.zeros((qtree.N_CAT, 3, qtree.N_LEV))
        theta0[:, 0], theta0[:, 2] = th2[:, 0], th2[:, 1]
        theta0[:, 1] = np.log(np.clip(np.asarray(tab["p_state1"], float), 1e-4, None))[None]
        omega0 = None
        say("anchored_ext answer model: states 0 / 2 fitted on %d / %d answers; state 1 from %s (%s, n_pos %s)" % (
            n_fit[0], n_fit[1], cfg["state1_table"], tab.get("source"), tab.get("n_pos")))
    elif cfg["answer_model"] == "anchored_shared":
        # Revision 6 (experiments/20261101_r5_completion/README.md section 3.2): the anchored two-state model with one
        # log-length slope shared by both states, estimated on the negative training videos (qtree.fit_anchored_shared)
        assert n_state == 2 and cfg["length_term"], "anchored_shared: two states with the length term"
        theta0, omega0, n_fit = qtree.fit_anchored_shared(ta, loglen.mean(), loglen.std())
        say("anchored answer model, shared length slope: fitted on %d state-0 and %d state-1 answers" % (
            n_fit[0], n_fit[1]))
    elif anchored:                # README section 8: fitted once on the answers whose state the label fixes
        assert n_state == 2, "the anchored answer model has two states"
        theta0, omega0, n_fit = qtree.fit_anchored(ta, loglen.mean(), loglen.std(), bool(cfg["length_term"]))
        say("anchored answer model: fitted on %d state-0 and %d state-1 answers" % (n_fit[0], n_fit[1]))
        if cfg["answer_model"] == "refit":       # diagnostic: refitted with a length term after every epoch
            assert not cfg["length_term"]
            omega0 = np.zeros_like(theta0)
    else:
        theta0, omega0 = qtree.init_theta(ta, n_state), None
    am = qtree.AnswerModel(theta0, loglen.mean(), loglen.std(),
                           bool(cfg["length_term"]) or cfg["answer_model"] == "refit", n_state,
                           cfg["categories"], omega0).to(device)
    if anchored:
        am.requires_grad_(False)
    assert cfg["length_slope"] in ("shared", "state")
    state_slope = cfg["length_slope"] == "state"
    if state_slope:
        assert cfg["answer_model"] == "anchored_shared" and n_state == 2 and cfg["length_term"] \
            and not cfg["answer_offset"] and cfg["objective"] == "tree" and cfg["prior"] == "chain", \
            "length_slope state: the anchored_shared two-state model, trained through the tree's answer term"
        slope_start = {"theta": am.theta.detach().cpu().numpy().copy(), "omega": am.omega.detach().cpu().numpy().copy()}
        am.theta.requires_grad_(True)
        am.omega.requires_grad_(True)
        keep = torch.zeros_like(am.theta)
        keep[:, 1] = 1.0                         # only the row of the harmful state moves; state 0 stays as fitted
        am.theta.register_hook(lambda gr: gr * keep)
        am.omega.register_hook(lambda gr: gr * keep)
        say("length_slope state: theta_1, omega_1 learned jointly (start: the shared fit); theta_0, omega_0 fixed")
    oam, offset_info = None, None
    if cfg["answer_offset"]:
        assert cfg["answer_model"] == "anchored" and n_state == 2 and not cfg["length_term"], \
            "the answer offset extends the anchored two-state model without length term"
        th_o, sup_o, lw_o, offset_info = answer_offset.fit_offset(ta)
        oam = answer_offset.OffsetAnswerModel(th_o, sup_o, lw_o, cfg["categories"])
        say("answer offset: %d support points, offset sd %.2f; fitted on %d negative videos (%d answers) and %d "
            "positive roots" % (oam.K, offset_info["offset_sd"], offset_info["n_negative_videos"],
                                offset_info["n_negative_answers"], offset_info["n_roots"]))
    qam = oam if oam is not None else am             # the answer model the policy uses
    assert cfg["prior_weight"] in (None, "loc", "joint", "root_all") and cfg["plan"] in (None, "disjoint")
    assert cfg["eval_table"] in (None, "val3") and cfg["first_level"] in (0, "validated", "per_video")
    if cfg["first_level"] in ("validated", "per_video"):
        assert cfg["plan"] is None and cfg["order"] == "eig" and cfg["fusion"] == "tree", \
            "the first level is chosen for the greedy EIG policy on the tree posterior"
        assert int(cfg["val_budget"]) == int(cfg["primary_budget"]) >= 2
    if cfg["prior_weight"] or cfg["plan"] or cfg["eval_table"] or cfg["first_level"]:
        assert cfg["prior"] == "chain" and oam is None and int(cfg["query_level"]) == 0, \
            "revision 7 extends the chain prior with the plain answer model"
    if cfg["eval_table"] == "val3":                  # revision 7: validation-fitted table for the policy / posterior
        qam, n_fit3 = fit_validation_answer_model(answers, labels, gt["val"], ids["val"], T_ans, am.len_mu,
                                                  am.len_sd, cfg["categories"])
        qam = qam.to(device)
        say("validation-fitted three-state answer table (policy and posterior): %s answers per state" % n_fit3)
    assert cfg["backbone"] in ("macil", "const") or model_factory is not None
    if cfg["backbone"] == "const":               # diagnostic arm: no content network (README section 12)
        assert float(cfg["lamda_cma"]) == 0.0, "the constant prior has no audio/visual branches for CMAL"
        model = ConstPrior().to(device)
        pos_rate = float(np.mean([labels[v] for v in ids["train"]]))
        with torch.no_grad():
            model.g0.fill_(float(np.log(pos_rate / (1.0 - pos_rate))))
    else:
        model = (model_factory or PriorNet)(cfg).to(device)
    if cfg["node_prior"]:
        assert cfg["backbone"] != "const" and cfg["prior"] == "chain" and cfg["chain_form"] == "zero_inflated"
        assert cfg["objective"] == "tree" and cfg["answer_model"] != "refit"
    use_chain = cfg["prior"] == "chain"
    chain = None
    if use_chain:
        assert cfg["boundary"] in ("closed", "free") and cfg["chain"] in ("learned", "hazard")
        assert cfg["chain_form"] in ("zero_inflated", "coupled", "normalized")
        assert cfg["chain"] == "learned" or cfg["chain_form"] == "coupled", "the hazard chain is coupled only"
        closed = cfg["boundary"] == "closed"
        chain = (ctree.HazardChain(closed) if cfg["chain"] == "hazard"
                 else ctree.Chain(closed, cfg["chain_form"] == "zero_inflated",
                                  cfg["chain_form"] == "normalized")).to(device)
    # the answer model and the chain have few parameters and start from data-driven values; with the network's
    # learning rate they did not move from their start (README section 7.3), so they get their own rate
    small = ([] if anchored and not state_slope else list(am.parameters())) \
        + (list(chain.parameters()) if use_chain else [])
    const = cfg["backbone"] == "const"           # its two scalars get the small-parameter rate, like the chain
    if const:
        small = small + list(model.parameters())
    # a backbone may declare few-scalar structural parameters (e.g. an attention bias table) for the same rate
    model_small = list(model.small_parameters()) if hasattr(model, "small_parameters") else []
    small = small + model_small
    main_params = [p for p in model.parameters() if p.requires_grad and all(p is not q for q in model_small)]
    opt = optim.Adam(([] if const else [{"params": main_params, "lr": float(cfg["lr"])}])
                     + ([{"params": small, "lr": float(cfg["lr_answer"])}] if small else []))
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(cfg["sched_tmax"]))
    ds = qdata.TrainSet(store, ids["train"], labels, int(cfg["crop_repeat"]))
    lengths = np.repeat([store.T[v] for v in ds.ids], int(cfg["crop_repeat"]))
    sampler = qdata.LengthBatches(lengths, int(cfg["batch_size"]), seed, int(cfg["long_T"]))
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=qdata.collate, num_workers=num_workers,
                        persistent_workers=num_workers > 0)
    ev = Evaluator(store, answers, cfg, device, allowed)
    if cfg["objective"] == "posterior":
        assert use_chain and anchored, "the posterior objective needs the chain prior and the anchored answer model"
    budget_rng = np.random.RandomState(seed)
    hate_val = {v for v in ids["val"] if labels[v] == 1}
    history, best = [], None
    for epoch in range(int(cfg["max_epoch"])):
        t0 = time.time()
        model.train()
        lam = min(float(cfg["lamda_cma"]), float(cfg["lamda_cof"]) * epoch)
        tot, nb = np.zeros(3), 0
        if cfg["objective"] == "posterior":      # the questions the policy would ask each training video now
            asked_train = {v: r["asked"] for v, r in
                           ev.run(model, qam, ids["train"], int(cfg["primary_budget"]), chain=chain).items()}
        for f_v, f_a, seq, label, vidx in loader:
            Tm = f_v.shape[1]
            f_v, f_a, label = f_v.to(device), f_a.to(device), label.to(device)
            mask = torch.arange(Tm, device=device)[None, :] < seq.to(device)[:, None]
            s, g, a_log, v_log, v_out, a_out = model(f_a, f_v, mask)
            vids = [ds.ids[i] for i in vidx.tolist()]
            direct = cfg["objective"] in ("tree", "label", "posterior")
            s_tree = s if direct else s.detach()
            if use_chain:
                fo = ctree.Forest([store.T[v] for v in vids], Tm)
                g_tree = g if direct else g.detach()
                if cfg["objective"] in ("label", "posterior"):
                    # README section 8: the prior is trained by the label only ("label"), or by the label given the
                    # answers to the first k questions the policy asks now, k uniform in 0..primary_budget
                    # ("posterior")
                    A3 = torch.zeros(fo.N, 3, device=device)
                    if cfg["objective"] == "posterior":
                        rows, obs_, lens_ = [], [], []
                        for b, v in enumerate(vids):
                            tr = qtree.tree(store.T[v])
                            k = int(budget_rng.randint(0, int(cfg["primary_budget"]) + 1))
                            for node in asked_train[v][:k]:
                                o = answers[v].get((int(tr["a"][node]), int(tr["b"][node])))
                                if o is not None:
                                    rows.append(int(fo.offs[b]) + int(node))
                                    obs_.append(o)
                                    lens_.append(float(tr["b"][node] - tr["a"][node]))
                        if rows:
                            ll = am.loglik(torch.as_tensor(np.stack(obs_)), torch.as_tensor(np.array(lens_)))
                            A3 = A3.index_put((torch.as_tensor(rows).to(device),), ll.to(A3.dtype))
                    w1, w0 = ctree.up(fo, s_tree, g_tree, A3, chain)
                    logZ = torch.logaddexp(w1, w0)
                    l1, l0 = w1 - logZ, w0 - logZ
                    loss_ans = torch.zeros((), device=device)
                else:
                    ids_g, ans, lens = [], [], []
                    for b, v in enumerate(vids):
                        o = train_obs[v]
                        if len(o[0]):
                            ids_g.append(o[0] + fo.offs[b]); ans.append(o[1]); lens.append(o[2])
                    A3 = torch.zeros(fo.N, 3, device=device)
                    n_obs = torch.zeros(len(vids), device=device)
                    if oam is not None:
                        A3 = torch.zeros(oam.K, fo.N, 3, device=device)
                    if ids_g:
                        rows_g = torch.as_tensor(np.concatenate(ids_g)).to(device)
                        if oam is not None:      # revision 6: (K, n, 3) under every offset value
                            A3[:, rows_g] = oam.loglik(np.concatenate(ans)).to(device).to(A3.dtype)
                        else:
                            ll = am.loglik(torch.as_tensor(np.concatenate(ans)), torch.as_tensor(np.concatenate(lens)))
                            A3 = A3.index_put((rows_g,), ll.to(A3.dtype))
                        n_obs = torch.as_tensor([len(train_obs[v][0]) for v in vids], device=device).float()
                    phi = model.node_logits(v_out, a_out, fo) if cfg["node_prior"] else None
                    if oam is not None:
                        l1, l0, lo1, lo0 = ctree.log_evidence_mix(fo, s_tree, g_tree, A3, oam.logw, chain, phi)
                    else:
                        l1, l0, lo1, lo0 = ctree.log_evidence(fo, s_tree, g_tree, A3, chain, phi)
                    loss_ans = -(torch.where(label > 0.5, lo1, lo0) / n_obs.clamp(min=1)).mean()
                loss_g = -torch.where(label > 0.5, l1, l0).mean()
                p_video = torch.exp(l1)
                if cfg["objective"] == "mil":        # arm: g trained by BCE outside the tree as in revision 0
                    loss_g = F.binary_cross_entropy_with_logits(g, label)
            else:
                tb = qtree.TreeBatch([store.T[v] for v in vids], [train_obs[v] for v in vids], Tm)
                lp1, lp0 = tb.log_evidence(s_tree, mask, am)
                n_obs = tb.n_obs.clamp(min=1).to(device).float()
                loss_ans = -(torch.where(label > 0.5, lp1, lp0) / n_obs).mean()
                loss_g = F.binary_cross_entropy_with_logits(g, label)
                p_video = torch.sigmoid(g)
            total = loss_g + loss_ans
            if cfg["objective"] == "mil":            # arm: top-k MIL on the per-second logits trains the backbone
                bag = []
                for i in range(len(vids)):
                    t = int(seq[i])
                    k = max(1, -(-t // int(cfg["topk_div"])))
                    bag.append(torch.topk(s[i, :t], k=k).values.mean())
                total = total + F.binary_cross_entropy_with_logits(torch.stack(bag), label)
            cm = torch.zeros((), device=device)
            if lam > 0:
                c1, c2, c3, c4 = CMAL(p_video.detach(), torch.sigmoid(a_log), torch.sigmoid(v_log), seq,
                                      v_out, a_out)      # upstream audio/visual rep order (fix_rep_swap False)
                cm = c1 + c2 + c3 + c4
                total = total + lam * cm
            opt.zero_grad()
            total.backward()
            opt.step()
            tot += [float(loss_g), float(loss_ans), float(cm)]
            nb += 1
        sched.step()
        if cfg["answer_model"] == "refit":
            refit_answer_model(model, am, chain, store, ids["train"], train_obs, labels, device, say)
        tot /= max(nb, 1)
        pw = None
        if cfg["prior_weight"]:                  # revision 7: label-free prior weights on the validation answers
            pri = pweight.collect(model, store, ids["val"], device)
            pw = pweight.fit(pri, store, ids["val"], qam, chain, answers_wfit, device, mode=cfg["prior_weight"])
            runs = ev.run(model, qam, ids["val"], int(cfg["val_budget"]), chain=chain,
                          prior_weight=pweight.as_tuple(pw), priors=pri)
        else:
            runs = ev.run(model, qam, ids["val"], int(cfg["val_budget"]), chain=chain)
        val_asked.update((v, int(n)) for v in ids["val"] for n in runs[v]["asked"][:int(cfg["val_budget"])])
        vm = hc.frame_metrics(at_budget(runs, int(cfg["val_budget"])), gt["val"], hate_val)
        crit = 0.5 * (vm["pooled_ap"] + vm["pooled_roc"])
        history.append({"epoch": epoch + 1, "loss_g": tot[0], "loss_answers": tot[1], "cma": tot[2],
                        "val": vm, "val_criterion": crit, "seconds": time.time() - t0, "prior_weight": pw})
        say("epoch %d | g %.4f ans %.4f cma %.4f | val AP %.4f ROC %.4f within %.4f | %.0fs%s" % (
            epoch + 1, tot[0], tot[1], tot[2], vm["pooled_ap"], vm["pooled_roc"], vm["within_roc"],
            time.time() - t0, "" if pw is None else " | prior weight a %.3f b %.3f c %.3f" % pweight.as_tuple(pw)))
        if best is None or crit > best["crit"]:
            best = {"crit": crit, "epoch": epoch + 1, "model": copy.deepcopy(model.state_dict()),
                    "am": copy.deepcopy(am.state_dict()), "prior_weight": pw,
                    "chain": copy.deepcopy(chain.state_dict()) if use_chain else None}
    model.load_state_dict(best["model"])
    am.load_state_dict(best["am"])
    if use_chain:
        chain.load_state_dict(best["chain"])
        if cfg["chain"] != "hazard":
            say("chain: logA %s logpi %s" % (chain.logA().exp().tolist(), chain.logpi().exp().tolist()))
    saved = {"model": best["model"], "am": best["am"], "chain": best["chain"], "epoch": best["epoch"]}
    if oam is not None:
        saved["offset"] = {"theta": oam.theta, "support": oam.support, "logw": oam.logw}
    if best["prior_weight"] is not None:
        saved["prior_weight"] = best["prior_weight"]
        say("prior weight (validation answers, no labels): %s" % json.dumps(best["prior_weight"]))
    if cfg["eval_table"] is not None:
        saved["eval_am"] = copy.deepcopy(qam.state_dict())
    torch.save(saved, os.path.join(out_dir, "model.pth"))
    say("checkpoint: epoch %d (val criterion %.4f)" % (best["epoch"], best["crit"]))
    summary = evaluate(corpus, out_dir, cfg, model, qam, ev, ids, gt, labels, say, chain,
                       None if best["prior_weight"] is None else pweight.as_tuple(best["prior_weight"]))
    summary["prior_weight"] = best["prior_weight"]
    summary["vlm_calls"] = {
        "train_nodes": int(sum(len(answers[v]) for v in ids["train"])),
        "val_weight_fit_nodes": int(sum(len(answers_wfit[v]) for v in ids["val"])),
        "val_policy_distinct_calls": int(len(val_asked)),
        "val_union": int(len(val_asked | {(v, int(n)) for v in ids["val"]
                                          for n in qdata.observed(answers_wfit[v], store.T[v])[0]}))}
    if cfg["first_level"] == "validated":
        summary["first_level"] = {B: r["first_level"] for B, r in summary["fixed"].items()}
        say("first level chosen on validation, per budget: %s" % json.dumps(summary["first_level"]))
    if cfg["first_level"] == "per_video":
        summary["tree_mode_share"] = {B: r["tree_mode_share"] for B, r in summary["fixed"].items()}
        say("per-video first level, share of test videos in tree mode per budget: %s"
            % json.dumps(summary["tree_mode_share"]))
    if offset_info is not None:
        summary["answer_offset_fit"] = offset_info
    if state_slope:                              # the selected epoch's table next to its start (the shared fit)
        c0 = cfg["categories"][0]
        summary["length_slope_fit"] = {
            "theta_start": slope_start["theta"][c0].tolist(), "omega_start": slope_start["omega"][c0].tolist(),
            "theta": am.theta.detach().cpu().numpy()[c0].tolist(), "omega": am.omega.detach().cpu().numpy()[c0].tolist(),
            "len_mu": am.len_mu, "len_sd": am.len_sd}
        assert np.array_equal(am.theta.detach().cpu().numpy()[:, 0], slope_start["theta"][:, 0]) and \
            np.array_equal(am.omega.detach().cpu().numpy()[:, 0], slope_start["omega"][:, 0]), "state 0 moved"
        say("length_slope state: omega_1 %s (start %s)" % (
            np.round(summary["length_slope_fit"]["omega"][1], 3).tolist(),
            np.round(summary["length_slope_fit"]["omega_start"][1], 3).tolist()))
    summary.update({"corpus": corpus, "seed": seed, "cfg": cfg, "best_epoch": best["epoch"],
                    "val_criterion": best["crit"], "history": history, "host": socket.gethostname(),
                    "code": git_describe()})
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=float)
    return summary


def refit_answer_model(model, am, chain, store, vids, train_obs, labels, device, say):
    """Diagnostic (README section 10): refit the two-state answer model with a length term on the training answers.
    State of each answered node: negative video -> 0; positive video -> P(z_n = 1 | Y = 1, x) from the chain prior
    WITHOUT any answer (so an answer never decides its own state); weighted maximum likelihood (qtree.fit_weighted)."""
    model.eval()
    vids = sorted(vids, key=lambda v: store.T[v])
    O, U, W1 = [], [], []
    with torch.no_grad():
        pri = {v: policy.video_prior(model, store, v, device) for v in vids}
    for i in range(0, len(vids), 64):
        vs = vids[i:i + 64]
        Ts = [store.T[v] for v in vs]
        Tm = max(Ts)
        S = torch.zeros(len(vs), Tm, dtype=torch.float64)
        G = torch.zeros(len(vs), dtype=torch.float64)
        for b, v in enumerate(vs):
            S[b, :Ts[b]] = torch.from_numpy(pri[v][0])
            G[b] = pri[v][1]
        fo = ctree.Forest(Ts, Tm)
        _, m, _ = ctree.marginals(fo, S.to(device), G.to(device), torch.zeros(fo.N, 3, device=device), chain)
        m = m.cpu().numpy()
        for b, v in enumerate(vs):
            nid, oo, ln = train_obs[v]
            if not len(nid):
                continue
            O.append(oo)
            U.append((np.log(ln) - am.len_mu) / am.len_sd)
            W1.append(np.zeros(len(nid)) if labels[v] == 0 else m[fo.offs[b] + nid])
    O, U, W1 = np.concatenate(O), np.concatenate(U), np.concatenate(W1)
    t0, o0 = qtree.fit_weighted(O, U, 1.0 - W1)
    t1, o1 = qtree.fit_weighted(O, U, W1)
    with torch.no_grad():
        am.theta.copy_(torch.as_tensor(np.stack([t0, t1], 1), dtype=am.theta.dtype))
        am.omega.copy_(torch.as_tensor(np.stack([o0, o1], 1), dtype=am.omega.dtype))
    model.train()


def evaluate(corpus, out_dir, cfg, model, am, ev, ids, gt, labels, say, chain=None, prior_weight=None):
    max_calls = int(cfg["max_calls"])
    planned = cfg.get("plan") is not None        # revision 7: the plan depends on the budget, one run per budget
    val_runs = test_runs = None
    if not planned:
        val_runs = ev.run(model, am, ids["val"], max_calls, chain=chain, record_voi=chain is not None,
                          prior_weight=prior_weight)
        test_runs = ev.run(model, am, ids["test"], max_calls, chain=chain, record_voi=chain is not None,
                           prior_weight=prior_weight)
    hate_val = {v for v in ids["val"] if labels[v] == 1}
    res = {"fixed": {}, "adaptive": {}, "adaptive_voi": {}}
    pb = int(cfg["primary_budget"])
    # revision 7, first level: one trajectory per depth d (the nodes of depth d first, then greedy); d = 0 is the
    # greedy trajectory above. At a budget B the candidates are the depths whose level fits, d <= floor(log2 B).
    validated = cfg.get("first_level", 0) == "validated"
    per_video = cfg.get("first_level", 0) == "per_video"      # vpolicy.py: first level 0 or floor(log2 B) per video
    assert not ((validated or per_video) and planned)
    traj = {0: (val_runs, test_runs)}
    if validated or per_video:
        for d in range(1, int(np.floor(np.log2(max(max_calls, 1)))) + 1):
            traj[d] = tuple(ev.run(model, am, ids[sp], max_calls, chain=chain, prior_weight=prior_weight,
                                   first_depth=d) for sp in ("val", "test"))

    def test_eval(name, scores):
        sp = os.path.join(out_dir, "scores_test_%s.jsonl" % name)
        hc.write_scores(sp, scores)
        r = hc.run_evaluator(corpus, "test", sp, os.path.join(out_dir, "metrics_test_%s.json" % name))
        r = r["results"]["score_av"]
        return {"pooled_ap": r["pr_auc"], "pooled_roc": r["roc_auc"], "within_roc": r["per_video"]["macro_auc"]}

    assert pb in [int(B) for B in cfg["fixed_budgets"]]
    for B in cfg["fixed_budgets"]:
        B = int(B)
        if planned:
            val_runs = ev.run(model, am, ids["val"], B, chain=chain, prior_weight=prior_weight)
            test_runs = ev.run(model, am, ids["test"], B, chain=chain, prior_weight=prior_weight)
        if not validated:
            traj[0] = (val_runs, test_runs)      # the plan has one run per budget
        cand = [d for d in sorted(traj) if d == 0 or 2 ** d <= B]
        vals = {d: hc.frame_metrics(at_budget(traj[d][0], B), gt["val"], hate_val) for d in cand}
        dB = max(cand, key=lambda d: vals[d]["pooled_ap"] + vals[d]["pooled_roc"])     # ties: the smaller depth
        rt, val_dB = traj[dB][1], vals[dB]
        if per_video:                            # no validation choice: every video takes the trajectory of its own
            dB = None                            # first level, decided from its greedy first question (no labels)
            mixed, level = [], {}
            for si in (0, 1):
                r0 = traj[0][si]
                level.update({v: vpolicy.first_level(ev.store.T[v], r["asked"][0] if r["asked"] else None, B)
                              for v, r in r0.items()})
                mixed.append({v: traj[level[v]][si][v] for v in r0})
            rt, val_dB = mixed[1], hc.frame_metrics(at_budget(mixed[0], B), gt["val"], hate_val)
        if B == pb:
            primary_runs = rt
        res["fixed"][str(B)] = {
            "val": val_dB, "test": test_eval("fixed%d" % B, at_budget(rt, B)),
            "test_mean_calls": float(np.mean([min(B, len(r["eig"])) for r in rt.values()]))}
        if per_video:                            # every fixed depth at this budget, for the ablation of the rule
            depths = {str(d): {
                "val": vals[d], "test": test_eval("fixed%d_depth%d" % (B, d), at_budget(traj[d][1], B)),
                "test_mean_calls": float(np.mean([min(B, len(r["eig"])) for r in traj[d][1].values()]))}
                for d in cand}
            res["fixed"][str(B)].update(
                first_level="per_video", depths=depths,
                tree_mode_share=float(np.mean([level[v] == 0 for v in traj[0][1]])))
        if validated:                            # every candidate depth at this budget, for the ablation of the choice
            depths = {str(dB): dict(res["fixed"][str(B)])}
            for d in cand:
                if d != dB:
                    depths[str(d)] = {
                        "val": vals[d], "test": test_eval("fixed%d_depth%d" % (B, d), at_budget(traj[d][1], B)),
                        "test_mean_calls": float(np.mean([min(B, len(r["eig"])) for r in traj[d][1].values()]))}
            res["fixed"][str(B)].update(first_level=dB, depths=depths)
        say("fixed %2d calls | test AP %.4f ROC %.4f within %.4f%s" % (
            B, *[res["fixed"][str(B)]["test"][k] for k in ("pooled_ap", "pooled_roc", "within_roc")],
            " | first level %d" % dB if validated else
            " | tree mode %.2f" % res["fixed"][str(B)]["tree_mode_share"] if per_video else ""))
    rules = [("adaptive", "eig")] + ([("adaptive_voi", "voi")] if chain is not None and
                                     not isinstance(am, answer_offset.OffsetAnswerModel) else [])
    if planned:                                  # the threshold rules read one trajectory; not defined for the plan
        rules = []
    if validated or per_video:                   # the threshold rules below read the greedy trajectory (d = 0)
        res["adaptive_first_level"] = 0
    for (key, rule), B in [(kr, B) for kr in rules for B in cfg["mean_budgets"]]:
        c, val_mean = policy.calibrate([r[rule] for r in val_runs.values()], float(B))
        sv, _ = at_threshold(val_runs, c, rule)
        st, calls = at_threshold(test_runs, c, rule)
        cv = np.array(list(calls.values()))
        res[key][str(B)] = {
            "c_bits": c, "val_mean_calls": val_mean, "val": hc.frame_metrics(sv, gt["val"], hate_val),
            "test": test_eval("%s%d" % (key, B), st), "test_mean_calls": float(cv.mean()),
            "test_calls_quantiles": [float(x) for x in np.percentile(cv, [0, 25, 50, 75, 100])],
            "test_mean_calls_pos": float(np.mean([calls[v] for v in calls if labels[v] == 1])),
            "test_mean_calls_neg": float(np.mean([calls[v] for v in calls if labels[v] == 0]))}
        r = res[key][str(B)]
        say("%s mean %d (c = %.4g) | test calls %.2f (pos %.2f, neg %.2f) | AP %.4f ROC %.4f within %.4f"
            % (key, B, c, r["test_mean_calls"], r["test_mean_calls_pos"], r["test_mean_calls_neg"],
               r["test"]["pooled_ap"], r["test"]["pooled_roc"], r["test"]["within_roc"]))
    primary = res["fixed"][str(pb)]
    test_runs = primary_runs
    # P3: VLM-silent group of the old fine verdicts (fine rate of level >= 2 below .1). DeHate has no old verdicts
    # (experiments/20260926_dehate_external/README.md section 2), so the group is not formed there.
    if corpus in vlm_verdict.CORPUS_DIR:
        old = vlm_verdict.load_verdicts(corpus, k=30, tag="qwen")
        silent = [v for v in ids["test"] if v in old and np.mean(old[v] >= 2) < 0.1]
        st = at_budget(test_runs, pb)
        res["silent_group"] = {"n": len(silent), "n_pos": int(sum(labels[v] for v in silent)),
                               "ap_primary": group_ap(st, gt["test"], silent),
                               "ap_prior_only": group_ap(at_budget(test_runs, 0), gt["test"], silent)}
    res["test_runs"] = {v: {"eig": r["eig"], "voi": r.get("voi", []), "asked": r["asked"], "p_G": r["p_G"]}
                        for v, r in test_runs.items()}
    with open(os.path.join(out_dir, "metrics.json"), "w") as fh:
        json.dump({"test": primary["test"], "test_mean_calls": primary["test_mean_calls"],
                   "primary_budget": int(cfg["primary_budget"])}, fh, indent=2)
    res["test"] = dict(primary["test"])
    res["test_mean_calls"] = primary["test_mean_calls"]
    return res


def main(model_factory=None, extra_defaults=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, choices=("hatemm", "hateclipseg", "dehate"))
    ap.add_argument("--seed", type=int, default=234)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--num-workers", type=int, default=4)
    a = ap.parse_args()
    cfg = dict(DEFAULTS)
    cfg.update(extra_defaults or {})
    if a.config:
        given = json.load(open(a.config))
        unknown = set(given) - set(cfg)
        assert not unknown, "unknown config keys %s" % sorted(unknown)
        cfg.update(given)
    train(a.corpus, a.seed, a.out_dir, cfg, a.device, a.num_workers, model_factory)


if __name__ == "__main__":
    main()
