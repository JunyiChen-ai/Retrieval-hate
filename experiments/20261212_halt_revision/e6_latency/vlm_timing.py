"""[E6] stage 2 (env HateVideo, GPU): wall-clock time of the VLM calls of HALT and of dense fixed-window prompting,
on ONE inference stack: Hugging Face transformers (the version of env HateVideo), bf16 weights, sdpa attention, one
ordinary forward pass per call (use_cache=False) and the Yes / No log-odds read from the last position with an fp32
output layer -- the code path of the dense rows (snapshot src/mllm_judge.py Judge / naive_prompt.py Reader.margin).
The model is loaded once and warmed up; load time is written to load.json and is in no per-video number.

HALT calls (--model qwen25 = HALT's VLM; qwen3 = the same prompts on Qwen3-VL-8B, timing only):
  the nodes of plan_<corpus>.json (halt_policy.py) in asking order, one call at a time; each call = read the node's
  4 cached 1 fps JPEG frames and resize them (extract_tree_soft.py load_frames, max_pixels 360 * 420), build the
  prompt (per-dataset definition + node transcript, extract_tree_soft.py templates, frames as one video input,
  through that file's transformers input path HFBackend.encode), forward, read-out. The next call starts only after the previous answer is back.
Dense calls (both models): the settings of e2_same_vlm_dense (snapshot naive_prompt.py, imported unchanged for the
  windows, the frame choice, the window transcript and the prompt): fixed windows of 4 / 8 / 16 / 32 s, the window's
  1 fps frames (at most 8 at uniform positions), the Whisper words of the window, images capped by the processor at
  MAX_PIXELS = 100352 (MIN_PIXELS = 65536). A video's windows are processed in chunks of B windows (one left-padded
  batch per chunk), B = 1, 2, 4, ... until a chunk runs out of GPU memory or B covers every video's windows.
  Per-video time = from the first frame read to the last read-out. For B > 1 the JPEGs of a chunk are read by 8 threads.
Frames come from data/frames_1fps (ffmpeg 1 fps JPEGs, cached); decoding the video file is in no number.

    python vlm_timing.py --model qwen25
Output: runs/20261212_halt_revision/e6_latency/<model>/{load.json, halt_<corpus>.json, dense_<corpus>_w<W>_b<B>.json}
Resumable: an existing result file is skipped.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import gc
import glob
import importlib.util
import inspect
import json
import os
from pathlib import Path
import socket
import sys
import time
import traceback
import types

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "runs" / "20261212_halt_revision" / "e6_latency"
SNAP = ROOT / "runs" / "20261212_halt_revision" / "e2_same_vlm_dense" / "_hf_code_16104f5"
os.environ["LF_ALT_COHORT_DIR"] = str(SNAP / "data" / "rh_hcs_split" / "cohort")
os.environ["LF_RUN_ROOT"] = str(OUT / "_lf")
sys.path.insert(0, str(SNAP))
sys.path.insert(0, str(SNAP / "experiments" / "20261113_lf_baselines"))
import naive_prompt as NP                                              # noqa: E402  (snapshot, unchanged)
from vllm_common import L, frames_in, uniform                          # noqa: E402  (snapshot, unchanged)

_spec = importlib.util.spec_from_file_location(
    "extract_tree_soft", ROOT / "experiments" / "20260925_query_paradigm" / "extract_tree_soft.py")
ETS = importlib.util.module_from_spec(_spec)                           # HALT's prompt and frame loading, unchanged
_spec.loader.exec_module(ETS)

DS = {"hatemm": "HateMM", "hateclipseg": "HateClipSeg", "dehate": "DeHate"}
MODELS = {"qwen25": "Qwen/Qwen2.5-VL-7B-Instruct", "qwen3": "Qwen/Qwen3-VL-8B-Instruct"}
WINDOWS = (4, 8, 16, 32)
MAX_PIXELS, MIN_PIXELS = 100352, 65536                                 # snapshot src/mllm_judge.py
B_MAX = 4096


def model_path(model_id):
    name = "models--" + model_id.replace("/", "--")
    for hub in (ROOT / "runs" / "20261212_halt_revision" / "e6_latency" / "_hf_home" / "hub", Path.home() / ".cache" / "huggingface" / "hub"):
        for snap in sorted(glob.glob(str(hub / name / "snapshots" / "*"))):
            if glob.glob(os.path.join(snap, "*.safetensors")) and os.path.exists(os.path.join(snap, "config.json")):
                return snap
    raise SystemExit("no local weights for %s" % model_id)


class VLM:
    def __init__(self, model_id, load_model=True, device="cuda:0"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.path = model_path(model_id)
        self.proc = AutoProcessor.from_pretrained(self.path)
        self.tok = self.proc.tokenizer
        self.tok.padding_side = "left"
        # the pixel bounds of the dense rows (snapshot Judge: size = {shortest_edge, longest_edge}); given here as
        # min_pixels / max_pixels because this transformers version ignores `size` for a processor whose config
        # carries min_pixels / max_pixels (Qwen2.5-VL). dense_encode checks that the cap is honoured.
        self.img_kw = {"min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS}
        self.factor = 32 if "Qwen3" in model_id else 28               # patch grid of HALT's frame resize
        self.yes_ids, self.no_ids = self.label_ids("Yes"), self.label_ids("No")
        self.model = None
        if load_model:
            self.model = AutoModelForImageTextToText.from_pretrained(
                self.path, dtype=torch.bfloat16, device_map=device, attn_implementation="sdpa").eval()
            for p in self.model.parameters():
                p.requires_grad_(False)
            self.device = self.model.device
            self.fparams = set(inspect.signature(self.model.model.forward).parameters)
            self.image_token_id = getattr(self.model.config, "image_token_id", None)
            self.W = self.model.get_output_embeddings().weight
            self.ids = torch.tensor(self.yes_ids + self.no_ids, device=self.device)

    def label_ids(self, label):
        s = set()
        for v in (label, f" {label}", label.lower(), f" {label.lower()}", label.upper(), f" {label.upper()}"):
            ids = self.tok.encode(v, add_special_tokens=False)
            if ids:
                s.add(ids[0])
        return sorted(s)

    # ---- prompts
    def dense_text(self, n_images, text):
        msgs = [{"role": "user", "content": [{"type": "image"}] * n_images + [{"type": "text", "text": text}]}]
        return self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def dense_encode(self, texts, images):
        """texts: B rendered prompts; images: B lists of PIL images."""
        flat = [im for ims in images for im in ims]
        enc = self.proc(text=list(texts), images=flat, return_tensors="pt", add_special_tokens=False, padding=True,
                        **self.img_kw)
        patch = self.proc.image_processor.patch_size
        px = int((enc["image_grid_thw"][:, 1] * enc["image_grid_thw"][:, 2]).max()) * patch * patch
        if px > MAX_PIXELS:
            raise SystemExit("pixel cap not honoured: %d > %d" % (px, MAX_PIXELS))
        return enc

    def halt_template(self, corpus):
        D = ETS.DEFINITIONS[corpus]
        system = ETS.SYSTEM_TEMPLATE.format(platform=D["platform"], name=D["name"], text=D["text"],
                                            inputs=ETS.INPUTS["both"])
        msgs = [{"role": "system", "content": [{"type": "text", "text": system}]},
                {"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "{USER}"}]}]
        template = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        assert template.count("{USER}") == 1 and "<|video_pad|>" in template
        return template, D["name"]

    def halt_encode(self, template, name, frames, text, a, b, idx):
        """One HALT call's model inputs: extract_tree_soft.py's prompt and its transformers input path
        (HFBackend.encode, unchanged: the 4 frames as one video, not resized or resampled again)."""
        words = text.split()
        if len(words) > ETS.MAX_WORDS:
            text = " ".join(words[:ETS.MAX_WORDS])
        asr = (text.strip() or ETS.NO_SPEECH).replace('"', "'")
        item = {"prompt": template.replace("{USER}", ETS.USER_BOTH.format(asr=asr, name=name)),
                "multi_modal_data": {"video": frames}, "rel": [max(0, int(i) - int(a)) for i in idx],
                "dur": int(b) - int(a)}
        return ETS.HFBackend.encode(types.SimpleNamespace(proc=self.proc), [item])

    # ---- forward
    def margins(self, enc):
        """Yes / No log-odds of every row (fp32 output layer), after one forward pass; synchronised."""
        torch = self.torch
        kw = {}
        for k, v in enc.items():
            if k not in self.fparams:
                continue
            if torch.is_tensor(v):
                v = v.to(self.device, torch.bfloat16) if k.startswith("pixel_values") else v.to(self.device)
            kw[k] = v
        if "mm_token_type_ids" in self.fparams and "mm_token_type_ids" not in kw and "pixel_values" in kw:
            kw["mm_token_type_ids"] = (enc["input_ids"] == self.image_token_id).to(torch.int32).to(self.device)
        with torch.inference_mode():
            out = self.model.model(**kw, use_cache=False)
            h = out.last_hidden_state[:, -1]
            lg = h.float() @ self.W[self.ids].float().T
            ny = len(self.yes_ids)
            z = (torch.logsumexp(lg[:, :ny], 1) - torch.logsumexp(lg[:, ny:], 1)).tolist()
            del out, h, lg
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return z


def open_image(f):
    from PIL import Image
    with Image.open(f) as im:
        return im.convert("RGB")


def frame_files(corpus, v):
    d = ROOT / "data" / "frames_1fps" / DS[corpus] / v
    files = sorted(f for f in os.listdir(d) if f.endswith(".jpg"))
    return [(float(i), str(d / f)) for i, f in enumerate(files)]       # frame k at k s, as the snapshot's decode_frames


def tree_nodes(corpus, vids):
    want, out = set(vids), {}
    for line in open(ROOT / "data" / "vlm_tree" / DS[corpus] / "manifest_words.jsonl"):
        r = json.loads(line)
        if r["id"] in want:
            out[r["id"]] = {(int(a), int(b)): (idx, text) for a, b, idx, text in r["nodes"]}
    return out


def cached_p_yes(corpus, vids):
    want, out = set(vids), {}
    for path in sorted(glob.glob(str(ROOT / "data" / "vlm_tree" / DS[corpus] / "soft_both_p1*.jsonl"))):
        for line in open(path):
            r = json.loads(line)
            if r["id"] in want and r["id"] not in out:
                out[r["id"]] = {(int(a), int(b)): (None if o is None else float(o[0])) for a, b, o, _ in r["nodes"]}
    return out


def halt_calls(corpus):
    plan = json.loads((OUT / f"plan_{corpus}.json").read_text())
    vids = [v for v in json.loads((OUT / f"videos_{corpus}.json").read_text())["videos"] if v in plan["videos"]]
    nodes = tree_nodes(corpus, vids)
    calls = {}
    for v in vids:
        fdir = str(ROOT / "data" / "frames_1fps" / DS[corpus] / v)
        calls[v] = [(a, b, fdir, nodes[v][(a, b)][0], nodes[v][(a, b)][1]) for a, b in plan["videos"][v]["asked"]]
    return vids, calls


def dense_calls(corpus, window):
    meta = json.loads((OUT / f"videos_{corpus}.json").read_text())
    vids, dur = meta["videos"], meta["duration_s"]
    segs = L.transcript_segments(DS[corpus], {v: dur[v] for v in vids})
    NP.SET.update(window=float(window), no_text=False, question="plain")
    calls = {}
    for v in vids:
        frames = frame_files(corpus, v)
        calls[v] = []
        for t1, t2 in NP.windows(dur[v]):
            files = uniform(frames_in(frames, t1, t2), NP.MAX_FRAMES)
            calls[v].append((t1, t2, files, NP.prompt("vlm", L.span_text(segs.get(v, []), t1, t2))))
    return vids, calls


def is_oom(e, torch):
    return isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e).lower()


def run_halt(vlm, corpus, mkey):
    torch = vlm.torch
    vids, calls = halt_calls(corpus)
    template, name = vlm.halt_template(corpus)
    cached = cached_p_yes(corpus, vids)

    def call(c):
        t0 = time.perf_counter()
        frames = ETS.load_frames(c[2], c[3], vlm.factor)
        t1 = time.perf_counter()
        enc = vlm.halt_encode(template, name, frames, c[4], c[0], c[1], c[3])
        t2 = time.perf_counter()
        z = vlm.margins(enc)[0]
        t3 = time.perf_counter()
        return z, int(enc["input_ids"].shape[1]), (t1 - t0, t2 - t1, t3 - t2)

    for v in vids[:3]:                                                  # warm-up, not timed
        for c in calls[v]:
            call(c)
    rows = {}
    load0 = os.getloadavg()
    for v in vids:
        t0 = time.perf_counter()
        rec = [call(c) for c in calls[v]]
        total = time.perf_counter() - t0
        rows[v] = {"n_calls": len(rec), "total_s": total,
                   "load_s": sum(r[2][0] for r in rec), "proc_s": sum(r[2][1] for r in rec),
                   "fwd_s": sum(r[2][2] for r in rec), "call_s": [sum(r[2]) for r in rec],
                   "n_tokens": [r[1] for r in rec], "span": [[c[0], c[1]] for c in calls[v]],
                   "p_yes": [float(1.0 / (1.0 + np.exp(-r[0]))) for r in rec],
                   "p_yes_cached": [cached.get(v, {}).get((c[0], c[1])) for c in calls[v]]}
    return {"kind": "halt", "model": MODELS[mkey], "corpus": corpus, "status": "ok", "batch": 1,
            "peak_mem_gib": torch.cuda.max_memory_allocated() / 2 ** 30, "load_avg_start": load0,
            "load_avg_end": os.getloadavg(), "videos": rows}


def run_dense(vlm, corpus, window, B, vids, calls, pool):
    torch = vlm.torch

    def chunk_run(chunk):
        t0 = time.perf_counter()
        files = [f for c in chunk for f in c[2]]
        ims = list(pool.map(open_image, files)) if len(chunk) > 1 else [open_image(f) for f in files]
        images, k = [], 0
        for c in chunk:
            images.append(ims[k:k + len(c[2])])
            k += len(c[2])
        t1 = time.perf_counter()
        enc = vlm.dense_encode([vlm.dense_text(len(c[2]), c[3]) for c in chunk], images)
        t2 = time.perf_counter()
        z = vlm.margins(enc)
        t3 = time.perf_counter()
        return z, int(enc["input_ids"].numel()), (t1 - t0, t2 - t1, t3 - t2)

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    load0 = os.getloadavg()
    rows = {}
    try:
        for c0 in range(0, min(len(calls[vids[0]]), 3 * B), B):          # warm-up, not timed
            chunk_run(calls[vids[0]][c0:c0 + B])
        for v in vids:
            t0 = time.perf_counter()
            rec = [chunk_run(calls[v][i:i + B]) for i in range(0, len(calls[v]), B)]
            total = time.perf_counter() - t0
            rows[v] = {"n_calls": len(calls[v]), "n_batches": len(rec), "total_s": total,
                       "load_s": sum(r[2][0] for r in rec), "proc_s": sum(r[2][1] for r in rec),
                       "fwd_s": sum(r[2][2] for r in rec), "n_tokens_padded": sum(r[1] for r in rec),
                       "n_frames": sum(len(c[2]) for c in calls[v]), "z": [float(x) for r in rec for x in r[0]]}
        status = "ok"
    except (torch.OutOfMemoryError, RuntimeError) as e:
        if not is_oom(e, torch):
            raise
        status = "oom"
        rows = {"n_videos_done_before_oom": len(rows)}
        del e
        gc.collect()
        torch.cuda.empty_cache()
    return {"kind": "dense", "corpus": corpus, "window_s": window, "batch": B, "status": status,
            "peak_mem_gib": torch.cuda.max_memory_allocated() / 2 ** 30, "load_avg_start": load0,
            "load_avg_end": os.getloadavg(), "videos": rows}


def stamp(res, mkey):
    import torch
    import transformers
    res.update(model=MODELS[mkey], host=socket.gethostname(), created=datetime.now().astimezone().isoformat(),
               gpu=torch.cuda.get_device_name(0), torch=torch.__version__, transformers=transformers.__version__,
               stack="transformers, bf16, sdpa, one forward per call (use_cache=False), fp32 Yes/No read-out")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=tuple(MODELS), required=True)
    ap.add_argument("--corpora", nargs="+", default=list(DS))
    ap.add_argument("--check", action="store_true",
                    help="CPU check of the inputs only (no model, no GPU): processor output of one HALT call and one "
                         "dense batch per corpus")
    ap.add_argument("--check-forward", action="store_true",
                    help="with --check: also load the model on the CPU and run the forward + read-out code on one "
                         "HALT call and one batch of two 4 s windows (code check, nothing is timed or written)")
    ap.add_argument("--out", default=None, help="output directory (default runs/20261212_halt_revision/e6_latency)")
    a = ap.parse_args()
    global OUT
    if a.out:
        OUT = (ROOT / a.out).resolve()
    od = OUT / a.model
    od.mkdir(parents=True, exist_ok=True)
    if a.check:
        vlm = VLM(MODELS[a.model], load_model=a.check_forward, device="cpu")
        print("yes ids", vlm.yes_ids, "no ids", vlm.no_ids)
        for corpus in a.corpora:
            vids, calls = halt_calls(corpus)
            template, name = vlm.halt_template(corpus)
            c = calls[vids[0]][0]
            frames = ETS.load_frames(c[2], c[3], vlm.factor)
            enc = vlm.halt_encode(template, name, frames, c[4], c[0], c[1], c[3])
            print(corpus, "HALT call", c[:2], "frames", frames.shape, "tokens", enc["input_ids"].shape,
                  {k: (tuple(v.shape) if hasattr(v, "shape") else v) for k, v in enc.items()})
            if a.check_forward:
                z = vlm.margins(enc)[0]
                print(corpus, "HALT forward: log-odds %.3f, P(yes) %.4f, cached P(yes) %s" % (
                    z, 1 / (1 + np.exp(-z)), cached_p_yes(corpus, vids[:1])[vids[0]].get((c[0], c[1]))), flush=True)
                vids, dc = dense_calls(corpus, 4)
                chunk = dc[vids[0]][:2]
                enc = vlm.dense_encode([vlm.dense_text(len(c[2]), c[3]) for c in chunk],
                                       [[open_image(f) for f in c[2]] for c in chunk])
                zb = vlm.margins(enc)
                z1 = [vlm.margins(vlm.dense_encode([vlm.dense_text(len(c[2]), c[3])], [[open_image(f) for f in c[2]]]))[0]
                      for c in chunk]
                print(corpus, "dense forward: batch of 2", zb, "one at a time", z1, flush=True)
                continue
            for w in WINDOWS:
                vids, dc = dense_calls(corpus, w)
                chunk = dc[vids[0]][:3]
                enc = vlm.dense_encode([vlm.dense_text(len(c[2]), c[3]) for c in chunk],
                                       [[open_image(f) for f in c[2]] for c in chunk])
                n = [len(dc[v]) for v in vids]
                print(corpus, "dense w%d" % w, "frames/call", [len(c[2]) for c in chunk], "tokens",
                      tuple(enc["input_ids"].shape), "pad", int((enc["attention_mask"] == 0).sum()),
                      "grid", enc["image_grid_thw"][0].tolist(), "calls/video mean %.1f max %d" % (np.mean(n), max(n)))
        print("CHECK DONE")
        return
    print("host", socket.gethostname(), datetime.now().astimezone().isoformat(), "model", MODELS[a.model],
          "load", os.getloadavg(), flush=True)
    import torch
    t0 = time.perf_counter()
    vlm = VLM(MODELS[a.model])
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    if not (od / "load.json").exists():
        (od / "load.json").write_text(json.dumps(stamp(
            {"load_s": load_s, "path": vlm.path, "note": "from_pretrained to cuda:0 incl. processor; page cache state "
             "not controlled"}, a.model), indent=1) + "\n")
    print("model loaded in %.1f s" % load_s, flush=True)
    pool = ThreadPoolExecutor(8)
    failed = []
    for corpus in a.corpora:
        path = od / f"halt_{corpus}.json"
        if not path.exists():
            try:
                t0 = time.time()
                res = stamp(run_halt(vlm, corpus, a.model), a.model)
                path.write_text(json.dumps(res) + "\n")
                r = res["videos"].values()
                print("HALT %s: %d videos, %.2f calls/video, %.3f s/video (VLM calls only), %.0f s" % (
                    corpus, len(r), np.mean([x["n_calls"] for x in r]), np.mean([x["total_s"] for x in r]),
                    time.time() - t0), flush=True)
            except Exception:                                           # noqa: BLE001
                failed.append("halt_%s" % corpus)
                print("FAILED halt %s\n%s" % (corpus, traceback.format_exc()), flush=True)
                gc.collect()
                torch.cuda.empty_cache()
        for w in WINDOWS:
            try:
                vids, calls = dense_calls(corpus, w)
                n_max = max(len(calls[v]) for v in vids)
                B = 1
                while B <= B_MAX:
                    path = od / f"dense_{corpus}_w{w}_b{B}.json"
                    if path.exists():
                        res = json.loads(path.read_text())
                    else:
                        t0 = time.time()
                        res = stamp(run_dense(vlm, corpus, w, B, vids, calls, pool), a.model)
                        res["max_calls_per_video"] = n_max
                        path.write_text(json.dumps(res) + "\n")
                        if res["status"] == "ok":
                            r = res["videos"].values()
                            print("dense %s w%d B=%d: %.1f calls/video (max %d), %.3f s/video, peak %.1f GiB, %.0f s" % (
                                corpus, w, B, np.mean([x["n_calls"] for x in r]), n_max,
                                np.mean([x["total_s"] for x in r]), res["peak_mem_gib"], time.time() - t0), flush=True)
                        else:
                            print("dense %s w%d B=%d: OUT OF MEMORY (peak %.1f GiB)" % (corpus, w, B, res["peak_mem_gib"]),
                                  flush=True)
                    if res["status"] != "ok" or B >= n_max:
                        break
                    B *= 2
            except Exception:                                           # noqa: BLE001
                failed.append("dense_%s_w%d" % (corpus, w))
                print("FAILED dense %s w%d\n%s" % (corpus, w, traceback.format_exc()), flush=True)
                gc.collect()
                torch.cuda.empty_cache()
    if failed:
        print("FAILED settings:", failed, flush=True)
        raise SystemExit(1)
    print("DONE", a.model, flush=True)


if __name__ == "__main__":
    main()
