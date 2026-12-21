#!/usr/bin/env python3
"""Qwen3-Omni beside FlowEdit: two small jobs for the class front ends.

    POST /describe   {"audio_b64": "<wav/mp3/flac>", "words": 40}
                     -> {"caption": "...", "elapsed_s": 3.1}
                     What the clip sounds like, written as a Stable Audio caption.
    POST /promptify  {"text": "a frog", "role": "source"|"target", "description": "<optional caption of the input>",
                      "track_type": "auto|instrument|sfx|vocal|music"}
                     -> {"prompt": "TrackType: SFX, ...", "track_type": "sfx", "elapsed_s": 1.2}
                     The user's words classified (unless track_type is given) and rewritten in
                     Stable Audio 3's own register with the TrackType tag in front.
    GET  /           -> {"ok": true, "model": ..., "device_map": ...}

Models (OMNI_MODEL / --model), thinker only (talker disabled, text out):
  Qwen/Qwen2.5-Omni-7B          bf16 ~15 GB  — shares one 48 GB GPU with FlowEdit (the default there)
  Qwen/Qwen3-Omni-30B-A3B-Instruct  --quant fp8 ~30 GB resting, ~38 GB reserved after load:
                                 needs a GPU of its own (2-GPU job); bf16 ~70 GB needs two (3-GPU job)
Runs next to the FlowEdit server;
hub/worker.py forwards "describe" and "promptify" jobs here.

Why plain transformers and not vLLM: the vLLM support for Qwen3-Omni still
lives in a fork pinned to an old release, and a class needs a few requests a
minute, not throughput.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

MODEL_ID = os.environ.get("OMNI_MODEL", "Qwen/Qwen3-Omni-30B-A3B-Instruct")
MAX_AUDIO_S = 30.0          # Qwen's own recommendation; we cut the loudest 30 s if longer

# ---------------------------------------------------------------- prompts
# Built from Stable Audio 3's own material, not our house style:
#  * docs/guides/prompting.md — captions read like Freesound/AudioSparx metadata
#    and start with a TrackType tag (Instrument favours an isolated instrument,
#    SFX a coherent effect); for audio-to-audio the prompt must be plausible
#    given the surrounding audio.
#  * stable_audio_3/interface/reprompt.py — Stability's reprompter: classify the
#    input, then rewrite with a per-category checklist and examples. Its
#    examples (BPM/Length clauses removed, since FlowEdit's length is fixed by
#    the input) are in sa3_examples.json, made by extract_examples.py.
# One house convention survives, because we measured it: a pitch is named
# with its octave, "(A3, 220 Hz)", or the model picks its own register.

EXAMPLES_PATH = Path(__file__).resolve().parent / "sa3_examples.json"
try:
    SA3_EXAMPLES = json.loads(EXAMPLES_PATH.read_text())
except OSError:
    SA3_EXAMPLES = {}

TRACK_PREFIX = {                 # from reprompt.py; Vocal is our LoRA convention (voice-v2 trained with it)
    "music": "TrackType: Music, VocalType: Instrumental, ",
    "instrument": "TrackType: Instrument, ",
    "sfx": "TrackType: SFX, ",
    "vocal": "TrackType: Vocal, ",
}

CLASSIFY = """You are a classification assistant. Classify the described sound into ONE category:
music       — a genre, style or piece of music with several parts (e.g. synth pop, jazz, techno, 80s pop, ambient, hip hop, house, a ballad, a band)
instrument  — ONE musical instrument playing alone (solo, stem, drone, loop): harmonium, guitar, synth, piano, drums, strings
vocal       — the human voice: singing, humming, breathing, sighing, whispering, chanting, speech-like sounds
sfx         — any other sound: animals, birds, insects, environments, objects, machines, weather, field recordings
A named genre or style is always music, even if one instrument is mentioned.
Output ONLY one word: music, instrument, vocal, or sfx. If unsure choose the closest."""

COMMON_RULES = """Output constraints:
- ONE line, 12 to 40 words, dense technical language, like Freesound or AudioSparx metadata.
- Output ONLY the caption. No quotes, no title, no explanations, no "this audio", no story or opinion.
- Never add a sound source the input did not mention or imply; never drop the main source.
- Pitch: if the input names a note, keep it and write it with an octave and frequency in the instrument's usual register, e.g. "drone on A" -> "(A3, 220 Hz)". If the input names NO note, do not mention any pitch, note or frequency at all.
- Do not state a duration, BPM or length."""

CHECKLIST = {
    "sfx": """You are a professional sound design expert. Convert the input into a precise, vivid sound description for a generative audio model.
Describe clearly: the sound source; its physical character (texture, timbre, material: metal, wood, glass, skin, water…); spatial qualities (indoor/outdoor, dry/reverberant, close-up/distant, stereo width); temporal evolution (attack, decay, rhythm, movement over time); motion if any (passing, approaching).""",
    "instrument": """You are a music metadata expert. Given an instrument, generate a descriptive caption for a generative audio model.
Include: the instrument; playing style or technique; material, timbre or texture; musical character or mood; spatial or production qualities (room, mic distance, dry/wet, processing).""",
    "vocal": """You are a music metadata expert. Given a human vocal sound, generate a descriptive caption for a generative audio model.
Include: the kind of vocal sound (breath, hum, sung tone, whisper, chant…); register and timbre (breathy, chesty, nasal, airy); rhythm and dynamics over time; recording character (close-miked, dry, room). If a pitch is given, name it with its octave.""",
    "music": """You are a music metadata expert. Given a musical idea, generate a descriptive caption for a generative audio model.
Include: genre and sub-genre; the instruments and their roles; mood and energy; arrangement and dynamics over time; production character (live, studio, lo-fi, wide stereo).""",
}

N_SHOTS = 10


def shots_for(category: str):
    key = {"vocal": "sfx"}.get(category, category)   # Stability has no vocal preset; SFX field-recording register is closest to breath/voice
    pool = SA3_EXAMPLES.get(key) or SA3_EXAMPLES.get("sfx") or []
    # spread through the list so the shots are varied, not the first ten
    step = max(1, len(pool) // N_SHOTS)
    return [pool[i] for i in range(0, len(pool), step)][:N_SHOTS]


def classify_messages(text: str):
    return [{"role": "system", "content": [{"type": "text", "text": CLASSIFY}]},
            {"role": "user", "content": [{"type": "text", "text": text}]}]


def promptify_messages(text: str, role: str, description: str | None, category: str):
    system = CHECKLIST.get(category, CHECKLIST["sfx"]) + "\n\n" + COMMON_RULES + \
        "\n\nExamples of the target register:\n" + "\n".join(f"- {e}" for e in shots_for(category))
    if role == "target":
        system += ("\n\nThis caption steers an audio-to-audio edit of an existing recording. The output keeps the "
                   "input's length, rhythm and energy envelope, so describe the wanted sound in a way that is "
                   "plausible for that input (a texture that could unfold over the same time). Describe ONLY the "
                   "wanted sound as if it were a finished recording. Never mention the input, the original, a "
                   "transformation, or words like 'transformed', 'turned into', 'morphed', 'becomes'.")
        ask = (f"For context only (do not describe this): the input recording sounds like: {description}\n"
               f"Wanted sound: {text}\nCaption of the wanted sound:"
               if description else f"Wanted sound: {text}\nCaption of the wanted sound:")
    elif description:
        ask = (f"A listener described the recording as: {description}\nThe user says it is: {text}\n"
               "Write ONE caption faithful to both, favouring the user's words for what the source is.\nCaption:")
    else:
        ask = f"The recording is: {text}\nCaption:"
    return [{"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": [{"type": "text", "text": ask}]}]


DESCRIBE_INSTRUCTION = (
    "Listen to the clip and write ONE caption of what is actually audible, in the register of Freesound or "
    "AudioSparx metadata: the sound sources, their timbre and material, how they move in time, and the recording "
    "space. If there is a clear steady pitch, name it with its octave and frequency like (A3, 220 Hz); otherwise say "
    "nothing about pitch. About {words} words. Output ONLY the caption."
)


def describe_messages(audio_path: str, words: int):
    return [{"role": "system", "content": [{"type": "text", "text": COMMON_RULES}]},
            {"role": "user", "content": [{"type": "audio", "audio": audio_path},
                                         {"type": "text", "text": DESCRIBE_INSTRUCTION.format(words=words)}]}]


def with_prefix(caption: str, category: str) -> str:
    caption = re.sub(r"^\s*TrackType:\s*\w+,\s*(VocalType:\s*\w+,\s*)?", "", caption, flags=re.I).strip()
    if caption:
        caption = caption[0].upper() + caption[1:]
    return TRACK_PREFIX.get(category, TRACK_PREFIX["sfx"]) + caption


# ---------------------------------------------------------------- model

class Omni:
    def __init__(self, model_id: str, quant: str = "none"):
        import transformers as tf
        t0 = time.time()
        # Qwen3-Omni (35B MoE) or Qwen2.5-Omni (7B dense): same chat/processor API, different classes.
        if "Qwen2.5-Omni" in model_id or "Qwen2_5" in model_id:
            ModelCls, ProcCls = tf.Qwen2_5OmniForConditionalGeneration, tf.Qwen2_5OmniProcessor
        else:
            ModelCls, ProcCls = tf.Qwen3OmniMoeForConditionalGeneration, tf.Qwen3OmniMoeProcessor
        kw = dict(dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa")
        if quant in ("4bit", "8bit"):
            # NOTE 2026-09-22: bitsandbytes quantizes nn.Linear only; Qwen3-Omni's
            # experts are fused 3D parameters, so this did NOT shrink the 35B model
            # (it spilled off a 48 GB L40S). Kept for the dense 7B model.
            kw["quantization_config"] = (tf.BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                               bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
                                         if quant == "4bit" else tf.BitsAndBytesConfig(load_in_8bit=True))
        elif quant == "fp8":
            # weight-only FP8 at load time; L40S (Ada) has FP8 units. ~30 GB for the
            # 35B model, so it shares one L40S with FlowEdit. Needs the `kernels`
            # package AND network on first use: the matmul kernel
            # (kernels-community/finegrained-fp8) is fetched from the Hub into
            # $HF_HOME, so do not set HF_HUB_OFFLINE for this process.
            kw["quantization_config"] = tf.FineGrainedFP8Config()
        self.quant = quant
        self.model = ModelCls.from_pretrained(model_id, **kw)
        if hasattr(self.model, "disable_talker"):
            self.model.disable_talker()          # text out only: saves ~10 GB
        torch.cuda.empty_cache()                 # release the load-time transient (several GB) to the GPU's other tenant
        self.processor = ProcCls.from_pretrained(model_id)
        self.lock = threading.Lock()             # one generation at a time on these GPUs
        self.model_id = model_id
        self.load_s = round(time.time() - t0, 1)
        used = [f"gpu{i}: {torch.cuda.memory_allocated(i) / 2**30:.1f} GiB" for i in range(torch.cuda.device_count())]
        print(f"[omni] loaded {model_id} ({quant}) in {self.load_s}s; {', '.join(used)}; "
              f"device_map={getattr(self.model, 'hf_device_map', {})}", flush=True)

    def generate(self, messages, max_new_tokens=96, temperature=0.4):
        from qwen_omni_utils import process_mm_info
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        audios, images, videos = process_mm_info(messages, use_audio_in_video=False)
        inputs = self.processor(text=text, audio=audios, images=images, videos=videos,
                                return_tensors="pt", padding=True, use_audio_in_video=False)
        inputs = inputs.to(self.model.device).to(self.model.dtype)
        with self.lock, torch.inference_mode():
            # Generate with the THINKER directly: it is a plain causal LM in both
            # Qwen2.5-Omni and Qwen3-Omni, so this never touches the talker we
            # removed (the wrapper's generate() does, and fails after
            # disable_talker() on 2.5).
            out = self.model.thinker.generate(**inputs, max_new_tokens=max_new_tokens,
                                              do_sample=temperature > 0, temperature=max(temperature, 1e-3),
                                              use_audio_in_video=False)
        seq = out.sequences if hasattr(out, "sequences") else out
        gen = seq[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]


def clean_caption(s: str) -> str:
    s = s.strip().strip('"').strip()
    s = re.sub(r"^(output|caption)\s*:\s*", "", s, flags=re.I)
    s = s.split("\n")[0].strip().strip('"')
    return s


def audio_to_tempwav(b64: str) -> tuple[str, float]:
    raw = base64.b64decode(b64)
    data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    dur = len(data) / sr
    n = int(MAX_AUDIO_S * sr)
    if len(data) > n:                         # loudest 30 s window
        mono = data.mean(axis=1).astype(np.float64)
        csum = np.concatenate([[0.0], np.cumsum(mono * mono)])
        starts = np.arange(0, len(mono) - n + 1, max(1, sr // 2))
        i = int(starts[int((csum[starts + n] - csum[starts]).argmax())])
        data = data[i:i + n]
    mono = data.mean(axis=1)
    fd, path = tempfile.mkstemp(suffix=".wav", dir=os.environ.get("TMPDIR", "/tmp"))
    os.close(fd)
    sf.write(path, mono, sr, subtype="PCM_16")
    return path, dur


# ---------------------------------------------------------------- app

def create_app(omni: Omni) -> FastAPI:
    app = FastAPI(title="flowedit-omni", docs_url=None, redoc_url=None)

    @app.get("/")
    async def root():
        return {"ok": True, "model": omni.model_id, "quant": omni.quant, "load_s": omni.load_s,
                "gpu_gib": [round(torch.cuda.memory_allocated(i) / 2**30, 1) for i in range(torch.cuda.device_count())],
                "device_map": {str(k): str(v) for k, v in getattr(omni.model, "hf_device_map", {}).items()}}

    def pick_category(requested: str | None, text_for_classifier: str) -> str:
        if requested in TRACK_PREFIX:
            return requested
        label = clean_caption(omni.generate(classify_messages(text_for_classifier), max_new_tokens=6, temperature=0.0)).lower()
        for k in TRACK_PREFIX:
            if k in label:
                return k
        return "sfx"

    @app.post("/describe")
    async def describe(request: Request):
        body = await request.json()
        if not body.get("audio_b64"):
            raise HTTPException(400, "audio_b64 is required")
        words = int(body.get("words", 40))
        t0 = time.time()
        path, dur = audio_to_tempwav(body["audio_b64"])
        try:
            text = clean_caption(omni.generate(describe_messages(path, words), max_new_tokens=120, temperature=0.3))
        finally:
            Path(path).unlink(missing_ok=True)
        category = pick_category(body.get("track_type"), text)
        return {"caption": with_prefix(text, category), "track_type": category,
                "seconds_heard": round(min(dur, MAX_AUDIO_S), 1), "elapsed_s": round(time.time() - t0, 1)}

    @app.post("/promptify")
    async def promptify(request: Request):
        body = await request.json()
        text = (body.get("text") or "").strip()
        if not text:
            raise HTTPException(400, "text is required")
        role = body.get("role", "target")
        if role not in ("source", "target"):
            raise HTTPException(400, "role must be source or target")
        t0 = time.time()
        description = (body.get("description") or "")[:500] or None
        category = pick_category(body.get("track_type"), text[:300])
        out = omni.generate(promptify_messages(text[:500], role, description, category), max_new_tokens=90, temperature=0.5)
        return {"prompt": with_prefix(clean_caption(out), category), "track_type": category, "role": role,
                "elapsed_s": round(time.time() - t0, 1)}

    @app.exception_handler(Exception)
    async def _err(request, exc):
        return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=500)

    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8901)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--quant", default=os.environ.get("OMNI_QUANT", "none"), choices=["none", "8bit", "4bit", "fp8"],
                    help="none (bf16) | fp8 (weight-only, ~half) | 4bit/8bit (bitsandbytes; dense models only)")
    args = ap.parse_args()
    print(f"[omni] loading {args.model} ({args.quant}) on {torch.cuda.device_count()} GPU(s) …", flush=True)
    omni = Omni(args.model, args.quant)
    uvicorn.run(create_app(omni), host=args.host, port=args.port, log_level="info", timeout_graceful_shutdown=3)


if __name__ == "__main__":
    main()
