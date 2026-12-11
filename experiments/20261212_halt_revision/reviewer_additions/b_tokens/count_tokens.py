"""[Reviewer additions, part B, step 2] Input tokens of every VLM call, per test video (CPU, no generation).

A call's input = the full prompt the model receives: chat-template tokens, system message, transcript, question and
the visual placeholder tokens (one per merged visual patch). Tokens are counted with the model's own processor /
tokenizer (Qwen/Qwen2.5-VL-7B-Instruct) on the real prompt of each call:
  visual tokens = number of <|image_pad|> / <|video_pad|> positions in input_ids (what the vision tower fills in);
  text tokens   = all other positions (template and special tokens, system message, transcript, question);
  total         = len(input_ids). No output tokens: both methods read one first-token distribution.
Videos = the test cohort HALT is evaluated on (the ids of asked_<corpus>.json, i.e. hc.load_fixed_cohort test ids).

  halt   (env vlm: the transformers of the vLLM environment the HALT answers were extracted with)
         the nodes of asked_<corpus>.json (asked_nodes.py: official policy, seed-234 checkpoint, K = 8). Each call is
         rebuilt as experiments/20260925_query_paradigm/extract_tree_soft.py main() builds it (view both, prompt p1):
         system message with the per-dataset definition, user turn = one video of the node's 4 frames of
         data/vlm_tree/<Corpus>/manifest_words.jsonl (load_frames: resized to at most 360 * 420 pixels) + the node's
         transcript (at most 2000 words); the processor is called as vLLM calls it (text + videos, default arguments).
  dense  (env HateVLM: the environment of the dense runs)
         every unit of runs/20261212_halt_revision/e2_same_vlm_dense/<setting>/<corpus>/units.jsonl (the calls that were
         actually made: window, number of frames, transcript). Prompt = snapshot naive_prompt.prompt + its chat
         rendering (Reader.render); images through the processor with the snapshot's pixel cap
         (src/mllm_judge.py FAMILY_IMAGE_KW: 65536..100352 pixels), as Judge.encode. All frames of a video have one
         size, so the tokens of one image are measured once per video on a real decoded frame (snapshot ffmpeg
         filter) and a call's total = tokenizer length of the rendered prompt - n_frames + n_frames * tokens per
         image; every --verify-every-th call is also encoded in full by the processor (n_frames copies of the
         frame) and the two counts must be equal.

    python count_tokens.py halt
    python count_tokens.py dense [--settings Qwen2.5-VL-7B_w8 ...]
Output: runs/20261212_halt_revision/reviewer_additions/b_tokens/tokens_halt.json, tokens_dense.json (per setting and
corpus: means over videos and over calls; per-video rows in tokens_<...>_videos.jsonl).
"""
from __future__ import annotations

import argparse
from datetime import datetime
import glob
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "runs" / "20261212_halt_revision" / "reviewer_additions" / "b_tokens"
DENSE = ROOT / "runs" / "20261212_halt_revision" / "e2_same_vlm_dense"
DS = {"hatemm": "HateMM", "hateclipseg": "HateClipSeg", "dehate": "DeHate"}
MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
SETTINGS = ["Qwen2.5-VL-7B_w4", "Qwen2.5-VL-7B_w8", "Qwen2.5-VL-7B_w16", "Qwen2.5-VL-7B_w32", "Qwen2.5-VL-7B_wall",
            "Qwen2.5-VL-7B_u8", "Qwen2.5-VL-7B_u8_f4"]


def model_path():
    snaps = sorted(glob.glob(str(DENSE / "_hf_home" / "hub" / ("models--" + MODEL.replace("/", "--")) / "snapshots" / "*")))
    if not snaps:
        raise SystemExit("no local copy of %s" % MODEL)
    return snaps[0]


def asked(corpus):
    return json.loads((OUT / f"asked_{corpus}.json").read_text())


def summarize(rows):
    """rows: per video {"calls", "total", "visual", "text"} (sums over the video's calls)."""
    n = len(rows)
    calls = sum(r["calls"] for r in rows)
    out = {"n_videos": n, "n_calls": calls, "calls_per_video": calls / n}
    for k in ("total", "visual", "text"):
        out[f"{k}_per_video"] = sum(r[k] for r in rows) / n
        out[f"{k}_per_call"] = sum(r[k] for r in rows) / calls
    out["total_per_video_median"] = float(np.median([r["total"] for r in rows]))
    return out


def meta():
    import transformers
    return {"host": socket.gethostname(), "created": datetime.now().astimezone().isoformat(),
            "transformers": transformers.__version__, "model": MODEL, "python": sys.executable}


def cmd_halt(a):
    from transformers import AutoProcessor
    spec = importlib.util.spec_from_file_location(
        "extract_tree_soft", ROOT / "experiments" / "20260925_query_paradigm" / "extract_tree_soft.py")
    E = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(E)
    proc = AutoProcessor.from_pretrained(model_path())
    vid_id = proc.tokenizer.convert_tokens_to_ids("<|video_pad|>")
    res = {"meta": meta(), "corpora": {}}
    fh = open(OUT / "tokens_halt_videos.jsonl", "w")
    for corpus, d in DS.items():
        plan = asked(corpus)
        D = E.DEFINITIONS[corpus]
        system = E.SYSTEM_TEMPLATE.format(platform=D["platform"], name=D["name"], text=D["text"], inputs=E.INPUTS["both"])
        msgs = [{"role": "system", "content": [{"type": "text", "text": system}]},
                {"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "{USER}"}]}]
        template = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        assert template.count("{USER}") == 1 and "<|video_pad|>" in template
        nodes = {}
        for line in open(ROOT / "data" / "vlm_tree" / d / "manifest_words.jsonl"):
            r = json.loads(line)
            if r["id"] in plan["videos"]:
                nodes[r["id"]] = {(na, nb): (idx, text) for na, nb, idx, text in r["nodes"]}
        rows, n_frames = [], []
        for v, pv in plan["videos"].items():
            row = {"corpus": corpus, "video_id": v, "calls": len(pv["asked"]), "total": 0, "visual": 0, "text": 0,
                   "per_call": []}
            for na, nb in pv["asked"]:
                idx, text = nodes[v][(na, nb)]
                words = text.split()
                if len(words) > E.MAX_WORDS:
                    text = " ".join(words[:E.MAX_WORDS])
                asr = (text.strip() or E.NO_SPEECH).replace('"', "'")
                prompt = template.replace("{USER}", E.USER_BOTH.format(asr=asr, name=D["name"]))
                frames = E.load_frames(str(ROOT / "data" / "frames_1fps" / d / v), idx)
                enc = proc(text=[prompt], videos=[frames], return_tensors="pt")
                ids = enc["input_ids"][0]
                tot, vis = int(ids.numel()), int((ids == vid_id).sum())
                t, h, w = enc["video_grid_thw"][0].tolist()
                assert vis == t * h * w // 4, (vis, t, h, w)
                row["total"] += tot
                row["visual"] += vis
                row["text"] += tot - vis
                row["per_call"].append([na, nb, len(idx), tot, vis])
                n_frames.append(len(idx))
            rows.append(row)
            fh.write(json.dumps(row) + "\n")
        s = summarize(rows)
        s.update(frames_per_call_mean=float(np.mean(n_frames)), frames_per_call_min=int(min(n_frames)),
                 frames_per_call_max=int(max(n_frames)), trial=plan["trial"], K=plan["K"])
        res["corpora"][corpus] = s
        print("HALT", corpus, json.dumps(s), flush=True)
        (OUT / "tokens_halt.json").write_text(json.dumps(res, indent=1) + "\n")
    print("DONE halt", flush=True)


def cmd_dense(a):
    sys.path.insert(0, str(ROOT / "experiments" / "20261212_halt_revision" / "e2_same_vlm_dense"))
    import dense as DW                                   # same experiment: sets the snapshot's paths, imports it
    NP = DW.NP
    from PIL import Image
    from transformers import AutoProcessor
    from src.mllm_judge import FAMILY_IMAGE_KW
    from vllm_common import MAX_SIDE
    proc = AutoProcessor.from_pretrained(model_path())
    img_kw = dict(FAMILY_IMAGE_KW["qwen2_5_vl"])
    img_id = proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    tmp = OUT / "_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    path = OUT / "tokens_dense.json"
    res = json.loads(path.read_text()) if path.exists() else {"settings": {}}
    res["meta"] = meta()
    scale = "scale='if(gt(iw,ih),min(iw,%d),-2)':'if(gt(iw,ih),-2,min(ih,%d))'" % (MAX_SIDE, MAX_SIDE)
    frame, per_image = {}, {}

    def one_image(ds, v, video_path):
        """A real frame of the video (snapshot filter: 1 fps, longer side <= MAX_SIDE) and its token count."""
        if (ds, v) not in per_image:
            f = tmp / f"{ds}_{v}.jpg"
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", video_path, "-map", "0:v:0", "-vf",
                            "fps=1," + scale, "-frames:v", "1", "-q:v", "3", str(f)], check=True, timeout=600)
            with Image.open(f) as im:
                img = im.convert("RGB")
            f.unlink()
            enc = proc(text=["<|vision_start|><|image_pad|><|vision_end|>"], images=[img], return_tensors="pt",
                       add_special_tokens=False, **img_kw)
            frame[(ds, v)] = img
            per_image[(ds, v)] = int((enc["input_ids"][0] == img_id).sum())
        return frame[(ds, v)], per_image[(ds, v)]

    def render(text, n):
        msgs = [{"role": "user", "content": [{"type": "image"}] * n + [{"type": "text", "text": text}]}]
        return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    for setting in (a.settings or SETTINGS):
        NP.SET["no_text"] = "notext" in setting.split("_")
        for corpus, ds in DS.items():
            up = DENSE / setting / corpus / "units.jsonl"
            if not up.exists() or not (DENSE / setting / corpus / "predictions.jsonl").exists():
                print("not finished, skipped:", setting, corpus, flush=True)
                continue
            man = NP.L.manifest(ds)
            vids = set(asked(corpus)["videos"])
            rows, n_frames, n_ver, k = [], [], 0, 0
            for line in open(up):
                r = json.loads(line)
                v = r["video_id"]
                if v not in vids:
                    continue
                if r.get("error") or not r["units"]:
                    raise SystemExit("video without calls: %s %s %s" % (setting, corpus, v))
                img, pi = one_image(ds, v, man[v]["video_path"])
                row = {"setting": setting, "corpus": corpus, "video_id": v, "calls": len(r["units"]), "total": 0,
                       "visual": 0, "text": 0, "tokens_per_image": pi}
                for u in r["units"]:
                    n = u["n_frames"]
                    full = render(NP.prompt("vlm_qwen25", u["text"]), n)
                    ids = proc.tokenizer(full, add_special_tokens=False)["input_ids"]
                    assert sum(i == img_id for i in ids) == n
                    tot, vis = len(ids) - n + n * pi, n * pi
                    if k % a.verify_every == 0:
                        enc = proc(text=[full], images=[img] * n, return_tensors="pt", add_special_tokens=False, **img_kw)
                        e = enc["input_ids"][0]
                        assert int(e.numel()) == tot and int((e == img_id).sum()) == vis, (setting, corpus, v, tot, int(e.numel()))
                        n_ver += 1
                    k += 1
                    row["total"] += tot
                    row["visual"] += vis
                    row["text"] += tot - vis
                    n_frames.append(n)
                rows.append(row)
            if {r["video_id"] for r in rows} != vids:
                raise SystemExit("cohort mismatch %s %s: %d of %d" % (setting, corpus, len(rows), len(vids)))
            s = summarize(rows)
            s.update(frames_per_call_mean=float(np.mean(n_frames)), frames_per_call_min=int(min(n_frames)),
                     frames_per_call_max=int(max(n_frames)), calls_verified_with_full_processor=n_ver,
                     tokens_per_image_mean=float(np.mean([r["tokens_per_image"] for r in rows])))
            res["settings"].setdefault(setting, {})[corpus] = s
            with open(OUT / f"tokens_dense_videos_{setting}_{corpus}.jsonl", "w") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
            print(setting, corpus, json.dumps(s), flush=True)
            path.write_text(json.dumps(res, indent=1) + "\n")
    print("DONE dense", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("halt", "dense"))
    ap.add_argument("--settings", nargs="*")
    ap.add_argument("--verify-every", type=int, default=20)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    {"halt": cmd_halt, "dense": cmd_dense}[a.stage](a)


if __name__ == "__main__":
    main()
