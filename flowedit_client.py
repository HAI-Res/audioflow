#!/usr/bin/env python3
"""Client for a FlowEdit server, direct or through the hub.

Talks to the JSON REST route that run_flowedit.py mounts at POST /generate
(see _mount_api there).
Audio travels as base64 in both directions, so this needs only the Python
standard library — no gradio_client, no requests.

Two ways to reach a server:

  * the public hub (no account on the GPU host needed): point --url at
    https://<hub-host>/generate and pass the class token with --token, or
    put it in $FLOWEDIT_TOKEN or ~/.config/flowedit/token (see README.md);
  * an SSH tunnel to the GPU host directly:

        ssh -L 7882:127.0.0.1:7882 <user>@<gpu-host>

Single job:

    python flowedit_client.py input.wav \
        --src "a solo piano melody" \
        --tar "a solo violin melody" \
        --out-dir out/piano-to-violin

Batch of jobs from a JSON file (list of objects; keys mirror the CLI flags,
"audio" is the input file path):

    python flowedit_client.py --jobs jobs.json

jobs.json example:
    [
      {"audio": "in/a.wav", "src": "piano", "tar": "violin", "tar_cfg": 3.0},
      {"audio": "in/a.wav", "src": "piano", "tar": "violin", "tar_cfg": 6.0},
      {"audio": "in/b.wav", "src": "rain", "tar": "applause", "seed": 1234}
    ]

Jobs run sequentially on purpose: /generate bypasses the Gradio queue, so
parallel requests would share the GPU and risk OOM.
"""

import argparse
import base64
import json
import os
import shlex
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_URL = "http://127.0.0.1:7882/generate"
TOKEN_FILE = Path("~/.config/flowedit/token")


def load_token(explicit=None):
    """Bearer token for the hub: --token, then $FLOWEDIT_TOKEN, then
    ~/.config/flowedit/token. None when nothing is set (direct servers need
    no token, and the hub says 401 clearly if one is missing)."""
    if explicit and explicit.strip().lower() not in ("", "none", "-"):
        return explicit.strip()
    if os.environ.get("FLOWEDIT_TOKEN"):
        return os.environ["FLOWEDIT_TOKEN"].strip()
    f = TOKEN_FILE.expanduser()
    if f.is_file():
        return f.read_text().strip() or None
    return None


def _emit_status(label):
    """Print a STATUS line for Max's [route STATUS] (same convention as unloop)."""
    print(f"STATUS STATUS.{label}", flush=True)


def _normalize_max_shell_args():
    """Split argv entries like '--src a person humming' that Max's [shell]
    external passes as a single quoted token (same idea as unloop's vamp.py,
    but splitting only at the first space so multi-word prompts survive)."""
    normalized = [sys.argv[0]]
    for arg in sys.argv[1:]:
        if arg.startswith("--") and " " in arg:
            flag, value = arg.split(" ", 1)
            normalized.extend([flag, value.strip()])
        else:
            normalized.append(arg)
    sys.argv[:] = normalized
# A run (lfe_steps=20, n_avg=10, 30 s audio) can take a while on the mobile GPU.
TIMEOUT_S = 30 * 60


def _trim_wav_bytes(path, start_s, end_s):
    """Return (wav_bytes, duration_secs) for the [start_s, end_s] slice of a
    PCM WAV file. Raises RuntimeError for non-WAV input or an empty slice."""
    import io
    import wave
    try:
        with wave.open(str(path), "rb") as w:
            p = w.getparams()
            a = max(0, int((start_s or 0) * p.framerate))
            b = int(end_s * p.framerate) if end_s is not None else p.nframes
            b = min(b, p.nframes)
            if b <= a:
                raise RuntimeError(
                    f"empty trim selection ({start_s}s..{end_s}s of "
                    f"{p.nframes / p.framerate:.1f}s)")
            w.setpos(a)
            frames = w.readframes(b - a)
    except wave.Error as e:
        raise RuntimeError(f"--trim-* requires a PCM WAV input: {e}") from e
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setparams((p.nchannels, p.sampwidth, p.framerate, 0,
                       p.comptype, p.compname))
        out.writeframes(frames)
    return buf.getvalue(), (b - a) / p.framerate


def _probe_duration_secs(path):
    """Duration of a WAV file in whole seconds (None for non-WAV/unreadable).
    Used to auto-fill seconds_total conditioning; capped at the server's
    ~47.5s processing limit."""
    import wave
    try:
        with wave.open(str(path), "rb") as w:
            secs = w.getnframes() / w.getframerate()
        return min(int(secs + 0.5) or 1, 47)
    except (wave.Error, OSError, EOFError):
        return None


def run_flowedit(
    audio_path,
    src_prompt,
    tar_prompt,
    *,
    url=DEFAULT_URL,
    lfe_steps=20,
    n_avg=10,
    src_cfg=1.0,
    tar_cfg=3.0,
    num_intermediates=9,
    sample_center=0.5,
    sample_std=0.15,
    seed=-1,
    seconds_total=None,
    out_dir="flowedit_out",
    save_intermediates=True,
    output_file=None,
    output_dir=None,
    trim_start=None,
    trim_end=None,
    even_steps=False,
    src_lora_strengths=None,
    tar_lora_strengths=None,
    edit_ramp_start=None,
    edit_ramp_end=None,
    token=None,
    client=None,
):
    """POST one FlowEdit job and save the returned WAVs. Returns the output paths.

    `token` (or the FLOWEDIT_TOKEN env / ~/.config/flowedit/token file) is the
    hub's Bearer token; `client` is a free-text name the hub shows in /queue."""
    audio_path = Path(audio_path)
    if trim_start is not None or trim_end is not None:
        audio_bytes, trimmed_secs = _trim_wav_bytes(audio_path, trim_start, trim_end)
        if seconds_total is None:
            seconds_total = min(int(trimmed_secs + 0.5) or 1, 47)
    else:
        audio_bytes = audio_path.read_bytes()
        if seconds_total is None:
            seconds_total = _probe_duration_secs(audio_path) or 30
    payload = {
        "src_prompt": src_prompt,
        "tar_prompt": tar_prompt,
        "audio_b64": base64.b64encode(audio_bytes).decode(),
        "lfe_steps": lfe_steps,
        "n_avg": n_avg,
        "src_lfe_cfg_scale": src_cfg,
        "tar_lfe_cfg_scale": tar_cfg,
        "num_intermediates": num_intermediates,
        "sample_center": sample_center,
        "sample_std": sample_std,
        "seed": seed,
        "seconds_total": seconds_total,
        # linear intermediate captures; ignored by servers without the patch
        "even_steps": bool(even_steps),
    }
    # per-pass LoRA binding; ignored by servers without the patch
    if src_lora_strengths is not None:
        payload["src_lora_strengths"] = [float(s) for s in src_lora_strengths]
    if tar_lora_strengths is not None:
        payload["tar_lora_strengths"] = [float(s) for s in tar_lora_strengths]
    if edit_ramp_start is not None and edit_ramp_end is not None:
        # spatial edit scheduling (seconds); server converts to latent fractions
        payload["edit_ramp_start"] = float(edit_ramp_start)
        payload["edit_ramp_end"] = float(edit_ramp_end)

    token = load_token(token)
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if client:
        headers["X-FlowEdit-Client"] = str(client)[:64]   # shown in the hub's /queue
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers=headers,
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
            result = json.load(resp)
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        try:
            parsed = json.loads(body)
            detail = parsed.get("traceback") or parsed.get("error") or parsed.get("detail") or body
        except (json.JSONDecodeError, AttributeError):
            detail = body
        if e.code == 401:
            detail = (f"{detail}\n(the hub wants a token: --token, $FLOWEDIT_TOKEN, "
                      f"or {TOKEN_FILE})")
        raise RuntimeError(f"server returned {e.code}:\n{detail}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"could not reach {url} ({e.reason}) — hub down, or SSH tunnel not up?"
        ) from e

    seed_used = result["seed"]
    run_dir = Path(out_dir) / f"{audio_path.stem}_seed{seed_used}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Keep a copy of the starting point (as actually sent, i.e. post-trim).
    (run_dir / f"source_{audio_path.name}").write_bytes(audio_bytes)

    paths = []
    exports = []  # (fixed-path copy, t-label) pairs for Max to route on
    final_bytes = base64.b64decode(result["final"]["audio_b64"])
    final_path = run_dir / "final.wav"
    final_path.write_bytes(final_bytes)
    paths.append(final_path)

    # Extra copies at caller-chosen fixed paths (Max needs predictable
    # filenames to route on and load back into buffer~ objects).
    if output_file:
        output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_bytes(final_bytes)
        exports.append((output_file, "final"))

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        # A run can yield fewer intermediates than the last one (snapped
        # steps dedup); drop stale exports so old audio can't linger.
        for stale in output_dir.glob("inter_*.wav"):
            stale.unlink()
        # The input as actually sent (post-trim), so a morph player's slot 0
        # lines up sample-for-sample with the captures.
        p = output_dir / "source.wav"
        p.write_bytes(audio_bytes)
        exports.append((p, "source"))

    for i, inter in enumerate(result.get("intermediates", []), 1):
        inter_bytes = base64.b64decode(inter["audio_b64"])
        label = inter["label"].replace("=", "").replace(".", "p")
        if save_intermediates:
            p = run_dir / f"{label}.wav"
            p.write_bytes(inter_bytes)
            paths.append(p)
        if output_dir:
            p = output_dir / f"inter_{i:02d}.wav"
            p.write_bytes(inter_bytes)
            exports.append((p, inter["label"]))

    if output_dir:
        p = Path(output_dir) / "final.wav"
        p.write_bytes(final_bytes)
        exports.append((p, "final"))
        # Machine-readable summary so GUI clients (SuperCollider, etc.) can
        # learn slot labels without parsing stdout.
        (Path(output_dir) / "manifest.json").write_text(json.dumps({
            "seed": seed_used,
            "src_prompt": src_prompt,
            "tar_prompt": tar_prompt,
            "slots": [{"file": ep.name, "label": lab} for ep, lab in exports
                      if ep.parent == Path(output_dir)],
        }, indent=2))

    (run_dir / "params.json").write_text(
        json.dumps({**payload, "audio_b64": str(audio_path), "seed_used": seed_used,
                    "trim_start": trim_start, "trim_end": trim_end,
                    "elapsed_s": round(time.time() - t0, 1)}, indent=2)
    )
    return paths, exports


def main():
    _normalize_max_shell_args()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("audio", nargs="?", help="input audio file (wav/mp3/flac)")
    ap.add_argument("--src", default="", help="source prompt (describes the input)")
    ap.add_argument("--tar", default="", help="target prompt (describes the edit)")
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--token", default=None,
                    help="hub Bearer token (default: $FLOWEDIT_TOKEN, then "
                         "~/.config/flowedit/token); not needed for a direct server")
    ap.add_argument("--client", default=None,
                    help="your name, shown in the hub's /queue (default: $USER)")
    ap.add_argument("--lfe-steps", type=int, default=20)
    ap.add_argument("--n-avg", type=int, default=10)
    ap.add_argument("--src-cfg", type=float, default=1.0)
    ap.add_argument("--tar-cfg", type=float, default=3.0)
    ap.add_argument("--num-intermediates", type=int, default=9)
    ap.add_argument("--sample-center", type=float, default=0.5)
    ap.add_argument("--sample-std", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=-1)
    ap.add_argument("--seconds-total", type=int, default=None,
                    help="conditioning duration; default: probed from the input file")
    ap.add_argument("--trim-start", type=float, default=None,
                    help="use input from this time (seconds; WAV only)")
    ap.add_argument("--trim-end", type=float, default=None,
                    help="use input up to this time (seconds; WAV only)")
    ap.add_argument("--edit-ramp-start", type=float, default=None,
                    help="spatial morph: second at which the edit begins ramping")
    ap.add_argument("--edit-ramp-end", type=float, default=None,
                    help="spatial morph: second by which the edit is complete")
    ap.add_argument("--even-steps", action="store_true",
                    help="capture intermediates at evenly spaced steps instead "
                         "of Gaussian sampling (needs the patched server)")
    ap.add_argument("--out-dir", default="flowedit_out")
    ap.add_argument("--output-file", default=None,
                    help="also write the final output to this exact path "
                         "(for Max/MSP integration: predictable filename)")
    ap.add_argument("--output-dir", default=None,
                    help="also write ALL outputs to this dir with fixed names "
                         "(inter_01.wav..inter_09.wav + final.wav) for Max; "
                         "pre-existing inter_*.wav there are deleted first")
    ap.add_argument("--no-intermediates", action="store_true",
                    help="save only the final output")
    ap.add_argument("--jobs", help="JSON file with a list of jobs (batch mode)")
    ap.add_argument("--src-lora-strengths", type=float, nargs="+", default=None,
                    help="per-LoRA strengths for src-velocity passes "
                         "(per-pass binding; needs the patched server)")
    ap.add_argument("--tar-lora-strengths", type=float, nargs="+", default=None,
                    help="per-LoRA strengths for tar-velocity passes")
    args = ap.parse_args()

    if args.jobs:
        jobs = json.loads(Path(args.jobs).read_text())
    elif args.audio:
        jobs = [{"audio": args.audio, "src": args.src, "tar": args.tar,
                 "lfe_steps": args.lfe_steps, "n_avg": args.n_avg,
                 "src_cfg": args.src_cfg, "tar_cfg": args.tar_cfg,
                 "num_intermediates": args.num_intermediates,
                 "sample_center": args.sample_center, "sample_std": args.sample_std,
                 "seed": args.seed, "seconds_total": args.seconds_total,
                 "out_dir": args.out_dir, "output_file": args.output_file,
                 "output_dir": args.output_dir,
                 "trim_start": args.trim_start, "trim_end": args.trim_end,
                 "even_steps": args.even_steps,
                 "src_lora_strengths": args.src_lora_strengths,
                 "tar_lora_strengths": args.tar_lora_strengths,
                 "edit_ramp_start": args.edit_ramp_start,
                 "edit_ramp_end": args.edit_ramp_end}]
    else:
        ap.error("provide an input audio file or --jobs jobs.json")

    _emit_status("STARTING")
    failures = 0
    for i, job in enumerate(jobs, 1):
        job = dict(job)
        audio = job.pop("audio")
        src = job.pop("src", "")
        tar = job.pop("tar", "")
        job.setdefault("url", args.url)
        job.setdefault("token", args.token)
        job.setdefault("client", args.client or os.environ.get("USER"))
        job.setdefault("out_dir", args.out_dir)
        job.setdefault("save_intermediates", not args.no_intermediates)
        print(f"[{i}/{len(jobs)}] {Path(audio).name}: {src!r} -> {tar!r} ...",
              flush=True)
        _emit_status("SUBMITTING")
        t0 = time.time()
        try:
            paths, exports = run_flowedit(audio, src, tar, **job)
        except (RuntimeError, FileNotFoundError, TypeError) as e:
            failures += 1
            _emit_status("ERROR")
            print(f"ERROR {type(e).__name__}: {e}", flush=True)
            print(f"  FAILED: {e}", file=sys.stderr)
            continue
        print(f"  done in {time.time() - t0:.0f}s -> {paths[0]}"
              f" (+{len(paths) - 1} intermediates)")
        # t-value of each export, for Max's [route LABEL] (e.g. UI display)
        for p, label in exports:
            print(f"LABEL {p.name} {label}", flush=True)
        _emit_status("DONE")
        # Bare paths, one per line: Max routes on these to reload its buffers.
        for p, _ in exports:
            print(str(p.expanduser().resolve()), flush=True)

    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
