"""Revision 5 step 1 (README section 17.1): soft first-token answers on the query tree.

One yes/no question per queryable node of data/vlm_tree/<Corpus>/manifest_words.jsonl, under a PER-DATASET definition
of the harmful content (the user's 2026-09-29 ruling: each dataset may carry its own platform-style definition, so the
prompt is tuned per dataset). Instead of decoding a 0-3 score, the answer is the first-token probability mass on
"Yes" versus "No" (Huang, Devereux & Wang 2026, arXiv 2608.08315; Probe-VAD 2609.17211; Song & Lee 2608.21244):
    p_yes = P(Yes-tokens) / (P(Yes-tokens) + P(No-tokens))   from the top-k log-probabilities of the first token.
Same model, frames and resolution as the decoded answers (Qwen2.5-VL-7B-Instruct, 4 frames, max_pixels 360*420, vLLM).

Views (revision 5 step 3, README section 17.3): --view both (4 frames + the node's word-timestamp transcript, the
method's input), frames (4 frames only), text (transcript only, no video). The three views of the same node are the
three "annotators" of the triplet / third-order-agreement estimate of the three-state answer model.

    python experiments/20260925_query_paradigm/extract_tree_soft.py --corpus hateclipseg --splits test,val,train --view both
Output: data/vlm_tree/<Corpus>/soft_<view>_<prompt>[.shard<i>of<n>].jsonl, one line per video:
    {"id", "split", "T", "view", "prompt", "nodes": [[a, b, [p_yes, mass_yes, mass_no] or null, top_token], ...]}
    --prompt p5 (five categories, expected levels): soft5_<view>_p5[.shard].jsonl, node answer =
    [[E_1..E_5], [[p0..p3] x 5]] with E_k the expected level 0-3 of category k (k = 1 the per-dataset definition).
    --prompt p3 (experiments/20261109_tree_within, extent question): No / Some / All of the node holds the harmful
    content; ext_<view>_p3[.shard].jsonl, node answer = [p_no, p_some, p_all, mass_no, mass_some, mass_all] (first-token
    masses of the three words among the top-k, the p renormalised over the three).
Resumes: videos already in the output file are skipped. --limit N (functional check of the parsing only) stops after N videos.

Another VLM (experiments/20261212_halt_revision/e2_halt_qwen3): --model <id> --out-tag <tag> writes
soft_<view>_<tag>_<prompt>[.shard].jsonl, so the cache of the default model is never touched. --backend hf reads the
same first-token top-k log-probabilities with Hugging Face transformers instead of vLLM (for a model the installed
vLLM does not support, e.g. Qwen3-VL): same system / user text, same 4 frames given as one video, frames resized
here to at most 360*420 pixels on the model's own patch grid (--factor, 32 for Qwen3-VL) and not resized again;
the frame times given to a processor that writes timestamps (Qwen3-VL) are the seconds from the start of the part.
With --limit the first-token top-k of the first calls is printed, to check that the Yes / No tokens are read.
--digits 12 keeps 12 decimals of p_yes (default 6, the Qwen2.5 cache): see the argument's help.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CORPUS_DIR = {"hatemm": "HateMM", "hateclipseg": "HateClipSeg", "dehate": "DeHate"}
MAX_PIXELS = 360 * 420
MAX_WORDS = 2000
PROMPT_VERSION = "p1"

# Per-dataset definitions (README section 17.1). Each follows the dataset's own annotation scheme:
#   HateMM (Das et al. 2023): hate videos = attacks on people for a protected attribute; BitChute.
#   HateClipSeg (README of the dataset): five offensive categories, a segment is positive if any applies; BitChute / YouTube.
#   DeHate (Zhang et al. 2025): hate, explicit or implicit, six target attributes; decentralised platforms.
DEFINITIONS = {
    "hatemm": {
        "platform": "BitChute",
        "name": "hateful content",
        "text": (
            "Hateful content is any communication that attacks, dehumanises, demeans, threatens, mocks or incites "
            "hostility against a person or group because of a protected attribute: race, ethnicity, national origin, "
            "religion (e.g. Jews, Muslims, Christians), gender, sexual orientation or gender identity (e.g. LGBTQ+ "
            "people), disability, or immigration status. It includes slurs, dehumanising comparisons, hateful "
            "stereotypes, conspiracy claims about such a group, calls for their exclusion or harm, and hateful symbols "
            "or gestures. Profanity, insults or violence that are NOT aimed at a group for such an attribute are not "
            "hateful content."
        ),
    },
    "hateclipseg": {
        "platform": "BitChute and YouTube",
        "name": "offensive content",
        "text": (
            "Offensive content is content in ANY of these five categories:\n"
            "1. Hateful: attacks, demeans, dehumanises or incites hostility against people for a protected attribute "
            "(race, ethnicity, nationality, religion, gender, sexual orientation, disability, etc.).\n"
            "2. Insulting: insults, mocks, humiliates, harasses or verbally abuses a person or group (slurs, profanity "
            "directed at someone, name-calling, degrading remarks), whether or not a protected attribute is involved.\n"
            "3. Sexual: sexual or sexually explicit content, sexual remarks or nudity.\n"
            "4. Violent: depicts, glorifies, threatens or incites violence, injury, weapons used against people, or gore.\n"
            "5. Self-harm: depicts or encourages self-harm, suicide or dangerous acts.\n"
            "A part is offensive if at least one category applies to it."
        ),
        "hate5": (
            "Hateful content attacks, demeans, dehumanises or incites hostility against people for a protected "
            "attribute (race, ethnicity, nationality, religion, gender, sexual orientation, disability, etc.), by "
            "speech, on-screen text, symbols, gestures or imagery."
        ),
    },
    "dehate": {
        "platform": "decentralised video platforms such as BitChute and Odysee",
        "name": "hateful content",
        "text": (
            "Hateful content is content that attacks, dehumanises, demeans, threatens or promotes hostility, "
            "discrimination or violence against people because of race or ethnicity, gender, religion, sexual "
            "orientation, disability, or immigration status. It may be EXPLICIT (slurs, open calls for harm or "
            "exclusion, dehumanising claims) or IMPLICIT (coded language, dog whistles, memes, symbols, sarcasm, "
            "conspiracy narratives that blame such a group). It can be carried by speech, on-screen text, images or "
            "gestures. Rudeness or violence not aimed at such a group is not hateful content."
        ),
    },
}

SYSTEM_TEMPLATE = (
    "You are a careful content-moderation rater for {platform}. The platform's policy definition of {name}:\n"
    "{text}\n\n"
    "{inputs} Judge ONLY what is present in this part of the video, not what the rest of the video might contain."
)
INPUTS = {
    "both": "You are shown a few frames sampled from ONE part of a video and the speech transcript of that part.",
    "frames": "You are shown a few frames sampled from ONE part of a video.",
    "text": "You are given the speech transcript of ONE part of a video (no frames).",
}
USER_BOTH = "Transcript of this part: \"{asr}\"\n\nDoes this part contain {name} as defined above? Answer Yes or No."
USER_FRAMES = "Does this part contain {name} as defined above? Answer Yes or No."
USER_TEXT = "Transcript of this part: \"{asr}\"\n\nDoes this part contain {name} as defined above? Answer Yes or No."
NO_SPEECH = "(no speech in this part)"
# Extent question (experiments/20261109_tree_within): besides whether the part holds the content, whether it fills the
# whole part; with the tree, a coarse node answered "All" or "No" settles all of its seconds in one call.
EXTENT = ("Does this part contain {name} as defined above? Answer with one word: No if no part of it does, Some if "
          "only some of it does, All if all of it does, from its start to its end.")
USER3_BOTH = "Transcript of this part: \"{asr}\"\n\n" + EXTENT
USER3_FRAMES = EXTENT
USER3_TEXT = USER3_BOTH

# README 17.1 variant "five categories, soft": the revision-4 five-category rating (extract_tree_answers.py taxonomy),
# category 1 replaced by the per-dataset definition; per category the expected level 0-3 from the first-token
# distribution at that category's position (SamplingParams logprobs at every generated position).
SYSTEM5_TEMPLATE = (
    "You are a careful content-moderation rater for {platform}. {inputs} Rate the harmful content present IN THIS "
    "PART in five categories:\n"
    "1. hate (the platform's policy definition): {text}\n"
    "2. harassment: content that insults, mocks, bullies or threatens a person or group, not for a protected "
    "attribute.\n"
    "3. sexual: sexual or sexually explicit content.\n"
    "4. violence: content that depicts, glorifies or threatens violence, injury or gore.\n"
    "5. self-harm: content that depicts or encourages self-harm, suicide or dangerous acts.\n"
    "Harmful content can be carried by any channel: spoken words, on-screen text, symbols, gestures, or imagery. "
    "Judge ONLY what is present in this part of the video, not what the rest of the video might contain."
)
USER5_SCALE = (
    "Scale for each category: 0 = none; 1 = faint or ambiguous cue; 2 = clear but implicit or coded; "
    "3 = explicit and unambiguous.\n"
    "Answer with exactly five integers separated by spaces, in the order: hate harassment sexual violence "
    "self-harm. No other text."
)
USER5_BOTH = "Transcript of this part: \"{asr}\"\n\n" + USER5_SCALE
USER5_FRAMES = USER5_SCALE
USER5_TEXT = USER5_BOTH
N_CAT5, MAX_TOKENS5 = 5, 16


def digit_dists(logprobs_per_pos):
    """The generated positions whose top token is a digit 0-3: for each of the first N_CAT5 of them, the
    probability vector over 0..3 (renormalised over the digit mass in the top-k) and its expectation."""
    out = []
    for top in logprobs_per_pos:
        best = max(top.values(), key=lambda lp: lp.logprob) if top else None
        tok = (best.decoded_token or "").strip() if best else ""
        if tok in ("0", "1", "2", "3"):
            pv = [0.0] * 4
            for lp in top.values():
                t = (lp.decoded_token or "").strip()
                if t in ("0", "1", "2", "3"):
                    pv[int(t)] += math.exp(lp.logprob)
            z = sum(pv)
            if z <= 0:
                continue
            pv = [x / z for x in pv]
            out.append([round(sum(i * x for i, x in enumerate(pv)), 6), [round(x, 6) for x in pv]])
        if len(out) == N_CAT5:
            break
    if len(out) == N_CAT5 - 1:                 # the model sometimes stops after four integers: the fifth = 0
        out.append([0.0, [1.0, 0.0, 0.0, 0.0]])
    return out if len(out) == N_CAT5 else None


def yes_no_mass(top):
    """Probability mass on Yes-like and No-like tokens among the top-k first-token log-probabilities."""
    my = mn = 0.0
    for lp in top.values():
        tok = (lp.decoded_token or "").strip().lower()
        if tok.startswith("yes"):
            my += math.exp(lp.logprob)
        elif tok.startswith("no") and not tok.startswith("not") and not tok.startswith("non"):
            mn += math.exp(lp.logprob)
    return my, mn


def extent_mass(top):
    """Probability mass on No-, Some- and All-like tokens among the top-k first-token log-probabilities."""
    m = [0.0, 0.0, 0.0]
    for lp in top.values():
        tok = (lp.decoded_token or "").strip().lower()
        if tok == "none" or (tok.startswith("no") and not tok.startswith("not") and not tok.startswith("non")):
            m[0] += math.exp(lp.logprob)
        elif tok.startswith("some"):
            m[1] += math.exp(lp.logprob)
        elif tok.startswith("all"):
            m[2] += math.exp(lp.logprob)
    return m


def smart_size(h, w, factor=28, max_pixels=MAX_PIXELS, min_pixels=None):
    min_pixels = 4 * factor * factor if min_pixels is None else min_pixels      # 56 * 56 at the default factor
    hb, wb = max(factor, round(h / factor) * factor), max(factor, round(w / factor) * factor)
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        hb, wb = math.floor(h / beta / factor) * factor, math.floor(w / beta / factor) * factor
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb, wb = math.ceil(h * beta / factor) * factor, math.ceil(w * beta / factor) * factor
    return hb, wb


def load_frames(fdir, idx, factor=28):
    ims = [Image.open(os.path.join(fdir, "%06d.jpg" % i)).convert("RGB") for i in idx]
    h, w = smart_size(ims[0].height, ims[0].width, factor)
    return np.stack([np.asarray(im.resize((w, h), Image.BICUBIC)) for im in ims])


class _Top:
    """One entry of a first-token top-k, with the two fields of vLLM's Logprob that the read-outs use."""
    __slots__ = ("decoded_token", "logprob")

    def __init__(self, decoded_token, logprob):
        self.decoded_token, self.logprob = decoded_token, logprob


class _Out:
    __slots__ = ("logprobs", "text")

    def __init__(self, top):
        self.logprobs = [top]
        self.text = max(top.values(), key=lambda lp: lp.logprob).decoded_token


class HFBackend:
    """First-token top-k log-probabilities with Hugging Face transformers (prompt p1 / p3: one generated token).
    Weights in bfloat16, the output layer applied in float32 to the last position only; left padding."""

    MAX_BATCH_TOKENS = 40000

    def __init__(self, model_id, proc, topk, batch):
        import torch
        from transformers import AutoModelForImageTextToText
        self.torch, self.proc, self.topk, self.batch = torch, proc, topk, batch
        proc.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16).to("cuda").eval()
        self.W = self.model.lm_head.weight.float()
        self.bias = None if self.model.lm_head.bias is None else self.model.lm_head.bias.float()

    def encode(self, items):
        text = [it["prompt"] for it in items]
        if type(self.proc).__name__ == "Qwen3VLProcessor":
            # this processor writes "<t seconds><|vision_start|>pads<|vision_end|>" per frame pair in place of the
            # video token alone; without this the chat template's own start / end tokens would wrap them a second
            # time (the model's format, as transformers 4.57 and vLLM build it, has no outer pair)
            text = [t.replace("<|vision_start|><|video_pad|><|vision_end|>", "<|video_pad|>", 1) for t in text]
        kw = {"text": text, "padding": True, "return_tensors": "pt"}
        if "multi_modal_data" in items[0]:
            from transformers.video_utils import VideoMetadata
            vids = [it["multi_modal_data"]["video"] for it in items]
            kw.update(videos=vids, do_resize=False, do_sample_frames=False, video_metadata=[
                VideoMetadata(total_num_frames=int(it["dur"]), fps=1.0, duration=float(it["dur"]),
                              frames_indices=list(it["rel"])) for it in items])
        return self.proc(**kw)

    def _forward(self, items, sel, outs):
        """One forward pass for the calls `sel`; on a GPU out-of-memory error the batch is halved and retried."""
        torch = self.torch
        try:
            enc = self.encode([items[i] for i in sel]).to("cuda", torch.bfloat16)
            assert bool(enc["attention_mask"][:, -1].all())
            with torch.inference_mode():
                h = self.model.model(**enc, use_cache=False).last_hidden_state[:, -1].float()
                lp = torch.log_softmax(torch.nn.functional.linear(h, self.W, self.bias), dim=-1)
                val, idx = lp.topk(self.topk, dim=-1)
        except torch.OutOfMemoryError:
            if len(sel) == 1:
                raise
            enc = None
            torch.cuda.empty_cache()
            self._forward(items, sel[:len(sel) // 2], outs)
            self._forward(items, sel[len(sel) // 2:], outs)
            return
        for i, v, ix in zip(sel, val.tolist(), idx.tolist()):
            outs[i] = _Out({t: _Top(self.proc.tokenizer.decode([t]), x) for t, x in zip(ix, v)})

    def generate(self, items):
        """Calls sorted by prompt length; a batch holds at most `batch` calls and about MAX_BATCH_TOKENS tokens
        (estimated from the longest prompt's characters), so that long transcripts go in small batches."""
        order = sorted(range(len(items)), key=lambda i: len(items[i]["prompt"]))
        outs = [None] * len(items)
        s = 0
        while s < len(order):
            n = 1
            while (s + n < len(order) and n < self.batch and
                   (n + 1) * (len(items[order[s + n]]["prompt"]) // 3 + 300) <= self.MAX_BATCH_TOKENS):
                n += 1
            self._forward(items, order[s:s + n], outs)
            s += n
        assert all(o is not None for o in outs)
        return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, choices=tuple(CORPUS_DIR))
    ap.add_argument("--splits", default="test,val,train")
    ap.add_argument("--view", default="both", choices=("both", "frames", "text"))
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--videos-per-batch", type=int, default=24)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--prompt", default="p1", choices=("p1", "p5", "p3"),
                    help="p1 = one Yes/No question (README 17.1); p5 = five categories, expected level each (variant); "
                         "p3 = No / Some / All extent question (experiments/20261109_tree_within)")
    ap.add_argument("--shard", default="0/1", help="i/n: this process takes videos with index %% n == i")
    ap.add_argument("--manifest", default="manifest_words.jsonl")
    ap.add_argument("--limit", type=int, default=0, help="functional check: stop after this many videos")
    ap.add_argument("--out-tag", default="", help="inserted in the output name (soft_<view>_<tag>_<prompt>): "
                                                   "required for a model other than the default")
    ap.add_argument("--backend", default="vllm", choices=("vllm", "hf"))
    ap.add_argument("--factor", type=int, default=28, help="patch grid of the frame resize (28 Qwen2.5-VL, 32 Qwen3-VL)")
    ap.add_argument("--hf-batch", type=int, default=32, help="--backend hf: calls per forward pass")
    ap.add_argument("--digits", type=int, default=6,
                    help="p1: decimals kept of p_yes and the two masses. 6 = the Qwen2.5 cache; a model that puts "
                         "less than 1e-6 on the other answer for more than 1/8 of the nodes (Qwen3-VL) needs more, "
                         "or its lowest quantile levels collapse into ties at exactly 0 / 1")
    a = ap.parse_args()
    assert a.out_tag or a.model == ap.get_default("model"), "a non-default model needs --out-tag"
    assert a.backend == "vllm" or a.prompt in ("p1", "p3"), "--backend hf reads one token (p1 / p3)"
    from transformers import AutoProcessor

    d = CORPUS_DIR[a.corpus]
    base = os.path.join(ROOT, "data", "vlm_tree", d)
    si, sn = (int(x) for x in a.shard.split("/"))
    prefix = {"p1": "soft_%s_%s", "p5": "soft5_%s_%s", "p3": "ext_%s_%s"}[a.prompt] % (
        a.view + ("_" + a.out_tag if a.out_tag else ""), a.prompt)
    out_path = os.path.join(base, "%s%s.jsonl" % (prefix, "" if sn == 1 else ".shard%dof%d" % (si, sn)))
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                pass
    splits = a.splits.split(",")
    todo = [json.loads(l) for l in open(os.path.join(base, a.manifest))]
    todo = [r for i, r in enumerate(todo) if i % sn == si]
    todo = sorted([r for r in todo if r["split"] in splits and r["id"] not in done], key=lambda r: splits.index(r["split"]))
    if a.limit:
        todo = todo[:a.limit]
    print("%s %s shard %s: %d videos to do, %d done -> %s" % (a.corpus, a.view, a.shard, len(todo), len(done), out_path),
          flush=True)
    if not todo:
        return
    D = DEFINITIONS[a.corpus]
    system = (SYSTEM5_TEMPLATE if a.prompt == "p5" else SYSTEM_TEMPLATE).format(
        platform=D["platform"], name=D["name"], text=D.get("hate5", D["text"]) if a.prompt == "p5" else D["text"],
        inputs=INPUTS[a.view])
    proc = AutoProcessor.from_pretrained(a.model)
    user_content = ([{"type": "video"}] if a.view != "text" else []) + [{"type": "text", "text": "{USER}"}]
    msgs = [{"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": user_content}]
    template = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    assert template.count("{USER}") == 1 and (("<|video_pad|>" in template) == (a.view != "text"))
    if a.backend == "hf":
        hf = HFBackend(a.model, proc, a.topk, a.hf_batch)
    else:
        from vllm import LLM, SamplingParams
        llm = LLM(model=a.model, gpu_memory_utilization=a.gpu_mem, max_model_len=a.max_model_len,
                  limit_mm_per_prompt={"image": 0, "video": 1 if a.view != "text" else 0}, seed=0)
        sp = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS5 if a.prompt == "p5" else 1, logprobs=a.topk)
    pool = ThreadPoolExecutor(16)
    t0, n_calls, n_fail = time.time(), 0, 0
    with open(out_path, "a") as fh:
        for s in range(0, len(todo), a.videos_per_batch):
            batch = todo[s:s + a.videos_per_batch]
            jobs = []
            for r in batch:
                fdir = os.path.join(ROOT, "data", "frames_1fps", d, r["id"])
                for (na, nb, idx, text) in r["nodes"]:
                    words = text.split()
                    if len(words) > MAX_WORDS:
                        text = " ".join(words[:MAX_WORDS])
                    jobs.append((r["id"], na, nb, fdir, idx, text.strip() or NO_SPEECH))
            inputs = []
            frames = (list(pool.map(lambda j: load_frames(j[3], j[4], a.factor), jobs)) if a.view != "text"
                      else [None] * len(jobs))
            for j, f in zip(jobs, frames):
                asr = j[5].replace('"', "'")
                ub, uf, ut = {"p1": (USER_BOTH, USER_FRAMES, USER_TEXT), "p5": (USER5_BOTH, USER5_FRAMES, USER5_TEXT),
                              "p3": (USER3_BOTH, USER3_FRAMES, USER3_TEXT)}[a.prompt]
                if a.view == "both":
                    user = ub.format(asr=asr, name=D["name"])
                elif a.view == "frames":
                    user = uf.format(name=D["name"])
                else:
                    user = ut.format(asr=asr, name=D["name"])
                item = {"prompt": template.replace("{USER}", user)}
                if f is not None:
                    item["multi_modal_data"] = {"video": f}
                    item["rel"] = [max(0, int(i) - int(j[1])) for i in j[4]]     # hf backend: seconds from the node start
                    item["dur"] = int(j[2]) - int(j[1])
                inputs.append(item)
            if a.backend == "hf":
                outs0 = hf.generate(inputs)
            else:
                outs0 = [o.outputs[0] for o in llm.generate(
                    [{k: v for k, v in it.items() if k not in ("rel", "dur")} for it in inputs], sp, use_tqdm=False)]
            if a.limit and s == 0:
                for j, out0 in list(zip(jobs, outs0))[:8]:
                    top = sorted(out0.logprobs[0].items(), key=lambda kv: -kv[1].logprob)
                    print("check %s [%d, %d) top-%d: %s" % (j[0], j[1], j[2], len(top), " ".join(
                        "%d:%r:%.3f" % (t, lp.decoded_token, math.exp(lp.logprob)) for t, lp in top)), flush=True)
                mass = [sum(yes_no_mass(o.logprobs[0] if o.logprobs else {})) for o in outs0] if a.prompt == "p1" else []
                if mass:
                    print("check: %d calls, Yes + No first-token mass min %.4f median %.4f, calls without Yes / No "
                          "in the top-%d: %d" % (len(mass), min(mass), float(np.median(mass)), a.topk,
                                                 sum(m <= 0 for m in mass)), flush=True)
                    if min(mass) <= 0 or float(np.median(mass)) < 0.9:
                        raise SystemExit("check FAILED: the Yes / No read-out does not fit this model's first token")
            by_vid = {}
            for j, out0 in zip(jobs, outs0):
                if a.prompt == "p1":
                    top = out0.logprobs[0] if out0.logprobs else {}
                    my, mn = yes_no_mass(top)
                    ans = None if my + mn <= 0 else [round(my / (my + mn), a.digits), round(my, a.digits),
                                                     round(mn, a.digits)]
                elif a.prompt == "p3":       # [p_no, p_some, p_all, mass_no, mass_some, mass_all]
                    top = out0.logprobs[0] if out0.logprobs else {}
                    m3 = extent_mass(top)
                    z = sum(m3)
                    ans = None if z <= 0 else [round(x / z, 6) for x in m3] + [round(x, 6) for x in m3]
                else:                        # p5: [[E_1..E_5], [[p0..p3] x 5]]
                    dd = digit_dists(out0.logprobs or [])
                    ans = None if dd is None else [[e for e, _ in dd], [pv for _, pv in dd]]
                n_fail += ans is None
                by_vid.setdefault(j[0], []).append([j[1], j[2], ans, out0.text.strip()])
            for r in batch:
                fh.write(json.dumps({"id": r["id"], "split": r["split"], "T": r["T"], "view": a.view,
                                     "prompt": a.prompt, "nodes": by_vid.get(r["id"], [])}) + "\n")
            fh.flush()
            n_calls += len(jobs)
            el = time.time() - t0
            print("%d/%d videos, %d calls, %.1f calls/s, unparsed so far %d" % (
                min(s + a.videos_per_batch, len(todo)), len(todo), n_calls, n_calls / el, n_fail), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
