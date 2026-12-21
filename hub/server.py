"""FlowEdit hub: the public front that sits between the class and the GPU.

Students (SuperCollider, Max, the CLI client) POST the ordinary FlowEdit
request to `/generate` here, exactly as they would to a FlowEdit server, and
get the ordinary response back. In between, the job waits in a FIFO queue
until a GPU worker (`worker.py`, running next to a real FlowEdit server on
a GPU host) pulls it, renders it, and posts the result back.

Why pull rather than push: the worker only ever makes *outbound* HTTPS
connections, so no GPU host needs an inbound firewall hole, and the worker
can move between hosts (a workstation, a cluster job) without students noticing.

Routes
    POST /generate                client-facing; Bearer token; blocks until done (kind "flowedit")
    POST /describe                caption the input clip (kind "describe", a Qwen3-Omni worker)
    POST /promptify               rewrite a prompt in Stable Audio style (kind "promptify")
    POST /latentft                LatentFT renders / encode / decode (kind "latentft", the LatentFT
                                  worker is not in this repo); body and result are
                                  opaque JSON; "model" picks the checkpoint and routes to a worker that holds it
    GET  /latentft                the LatentFT web app (web/latentft.html)
    GET  /latentft/models         the LatentFT models (catalogue + which are online, from worker features lft:NAME)
    GET  /loops/manifest.json     tempo'd loops to try in the LatentFT app (web/loops/, public)
    GET  /queue                   who is waiting / running, workers, ETA
    GET  /whoami                  is this token known, and whose (401 otherwise); for sign-in elsewhere
    GET  /health                  counts only, no token
    GET  /status                  the same as plain text
    GET  /                        the web app (web/index.html)
    GET  /samples/manifest.json   sample clips to try (web/samples/, public)
    GET  /library/search, /library/clip/{id}, /library/stats   the sound library (library_api.py)
    GET  /me, /history/...        a personal token's own morph history (history.py)
    GET  /worker/next?kinds=…     worker long-poll; worker token; kinds it can serve
    POST /worker/result/{job_id}  worker hands back the server's JSON (&model= names what rendered it)

Configuration is by environment (see deploy/flowedit-hub.env.example):
    FLOWEDIT_CLIENT_TOKENS   "label:token,label:token"  who may POST /generate
    FLOWEDIT_WORKER_TOKEN    shared secret for the workers
    FLOWEDIT_REQUIRE_MODEL   e.g. stable-audio-3-medium: a worker must announce exactly
                             this (worker.py --model) to be given flowedit jobs; others
                             still serve describe/promptify. Empty = any worker.
    FLOWEDIT_HISTORY         morph history directory (default /srv/history); personal
                             tokens live in its database (history.py users add NAME)
    FLOWEDIT_HUB_LOG         jsonl of finished jobs (default ./hub-jobs.jsonl)
    FLOWEDIT_MAX_QUEUE       pending jobs before /generate says 503 (default 64)
    FLOWEDIT_JOB_TIMEOUT_S   client wait ceiling (default 2700 = 45 min)
    FLOWEDIT_LEASE_S         a worker silent this long loses the job (default 1800)
    FLOWEDIT_MAX_AUDIO_MB    reject inputs larger than this, base64 (default 32)
    FLOWEDIT_BYTE_BUDGET_MB  peak bytes of requests+results the hub may hold; a job
                             that would exceed it gets 503 (default 768; set to
                             about 40% of the VM's RAM)

Memory: the hub never parses or copies audio. A request is held as the bytes
that arrived and handed to the worker verbatim; a result is held as the bytes
the worker sent and handed to the client verbatim. Parameters for validation
and the log are picked out by regex. Each job is charged len(request) x
(1 + num_intermediates + 1) against the byte budget, its worst case, so the
hub refuses work before it can grow past what the VM has. systemd's
MemoryMax in deploy/flowedit-hub.service is the backstop behind that.

Nothing here touches audio: the request and response bodies pass through as
opaque JSON. The hub holds one copy of each in memory while it is in flight.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import json
import logging
import os
import re
import statistics
import time
import urllib.parse
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

log = logging.getLogger("flowedit-hub")
WEB_DIR = Path(__file__).resolve().parent / "web"

# ------------------------------------------------------------------ config


def _parse_tokens(spec: str) -> dict[str, str]:
    """'label:token,label2:token2' -> {token: label}. A bare token gets the
    label 'default'."""
    out: dict[str, str] = {}
    for item in filter(None, (s.strip() for s in spec.split(","))):
        label, _, token = item.rpartition(":")
        out[token] = label or "default"
    return out


@dataclass
class Settings:
    client_tokens: dict[str, str]
    worker_token: str
    log_path: Path
    max_queue: int = 64
    job_timeout_s: float = 2700.0
    lease_s: float = 1800.0
    max_audio_b64: int = 32 * 1024 * 1024
    byte_budget: int = 768 * 1024 * 1024
    default_render_s: float = 25.0
    history_dir: Path | None = None
    require_model: str = ""   # if set, only workers announcing this model get flowedit jobs
    latentft_cache_dir: Path | None = None     # shared LatentFT result cache (latentft_store.py); None = off
    latentft_history_dir: Path | None = None   # per-user LatentFT sessions (personal tokens only)
    latentft_cache_gb: float = 50.0
    latentft_version: str = "2026-10-15"       # change when the AUDIO changes (API v2, 2026-10-19, was bit-identical: kept)

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            client_tokens=_parse_tokens(os.environ.get("FLOWEDIT_CLIENT_TOKENS", "")),
            worker_token=os.environ.get("FLOWEDIT_WORKER_TOKEN", ""),
            log_path=Path(os.environ.get("FLOWEDIT_HUB_LOG", "hub-jobs.jsonl")),
            max_queue=int(os.environ.get("FLOWEDIT_MAX_QUEUE", "64")),
            job_timeout_s=float(os.environ.get("FLOWEDIT_JOB_TIMEOUT_S", "2700")),
            lease_s=float(os.environ.get("FLOWEDIT_LEASE_S", "1800")),
            max_audio_b64=int(float(os.environ.get("FLOWEDIT_MAX_AUDIO_MB", "32")) * 1024 * 1024),
            byte_budget=int(float(os.environ.get("FLOWEDIT_BYTE_BUDGET_MB", "768")) * 1024 * 1024),
            history_dir=Path(os.environ.get("FLOWEDIT_HISTORY", "/srv/history")),
            require_model=os.environ.get("FLOWEDIT_REQUIRE_MODEL", ""),
            latentft_cache_dir=Path(os.environ["FLOWEDIT_LATENTFT_CACHE"]) if os.environ.get("FLOWEDIT_LATENTFT_CACHE") else None,
            latentft_history_dir=Path(os.environ["FLOWEDIT_LATENTFT_HISTORY"]) if os.environ.get("FLOWEDIT_LATENTFT_HISTORY") else None,
            latentft_cache_gb=float(os.environ.get("FLOWEDIT_LATENTFT_CACHE_GB", "50")),
            latentft_version=os.environ.get("FLOWEDIT_LATENTFT_VERSION", "2026-10-15"),
        )


# ------------------------------------------------------------------ state


@dataclass
class Job:
    id: str
    label: str            # which client token submitted it
    client: str           # free-text name from the X-FlowEdit-Client header, or ""
    raw: bytes            # the request body, passed to the worker untouched
    n_outputs: int        # num_intermediates + 1: how many WAVs the result will carry (0 for text jobs)
    kind: str = "flowedit"   # flowedit | describe | promptify | latentft — which kind of worker may take it
    user_id: int | None = None       # a personal token's user: the render goes into their history
    parent: tuple | None = None      # (morph id, slot) this input was taken from, X-FlowEdit-Parent
    needs: frozenset = frozenset()   # server features the render needs, e.g. {"n_max"}; only workers announcing them get it
    est_bytes: int = 0               # a better peak estimate than the WAV-count rule, when the route knows one
    cache_key: str | None = None     # latentft: sha256 of the body; identical requests share this job
    waiters: int = 1                 # clients waiting on this job (more than one when identical requests coalesce)
    users: list = field(default_factory=list)   # (user_id, label) of every personal-token client waiting on it
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    worker: str | None = None
    future: asyncio.Future = field(default_factory=lambda: asyncio.get_running_loop().create_future())

    def cost(self) -> int:
        """Bytes this job can hold in the hub at its peak: the request, plus a
        result of n_outputs WAVs each about as long as the input."""
        if self.est_bytes:
            return len(self.raw) + self.est_bytes
        return len(self.raw) * (1 + self.n_outputs)

    def params_for_log(self) -> dict[str, Any]:
        return _peek_request(self.raw)


@dataclass
class WorkerInfo:
    name: str
    last_seen: float
    jobs_done: int = 0
    current: str | None = None
    kinds: tuple = ("flowedit",)
    model: str = ""
    features: frozenset = frozenset()


_SMALL_FIELDS = ("src_prompt", "tar_prompt", "lfe_steps", "n_avg", "src_lfe_cfg_scale",
                 "tar_lfe_cfg_scale", "num_intermediates", "even_steps", "seed", "seconds_total",
                 "src_lora_strengths", "tar_lora_strengths", "edit_ramp_start", "edit_ramp_end", "n_max")
_FIELD_RE = {k: re.compile(rb'"' + k.encode() + rb'"\s*:\s*("(?:[^"\\]|\\.)*"|\[[^\]]*\]|[^,}\s]+)')
             for k in _SMALL_FIELDS}
_AUDIO_RE = re.compile(rb'"audio_b64"\s*:\s*"')


def _peek_request(raw: bytes) -> dict[str, Any]:
    """The request's parameters without parsing the audio: each small field is
    picked out by regex and decoded on its own. audio_b64 is reported by
    length. Good enough for validation and the log; the worker gets the
    bytes verbatim."""
    out: dict[str, Any] = {}
    for k, rx in _FIELD_RE.items():
        m = rx.search(raw)
        if m:
            try:
                out[k] = json.loads(m.group(1))
            except ValueError:
                out[k] = m.group(1).decode(errors="replace")[:80]
    m = _AUDIO_RE.search(raw)
    if m:
        end = raw.find(b'"', m.end())
        out["audio_b64_len"] = (end if end >= 0 else len(raw)) - m.end()
    return out


_LFT_FIELDS = {k: re.compile(rb'"' + k.encode() + rb'"\s*:\s*("(?:[^"\\]|\\.)*"|[^,}\s]+)')
               for k in ("model", "seed", "seconds", "steps", "format", "bpm_a", "bpm_b", "rate_detail", "return_latents")}


def _lft_meta(header: str | None) -> dict[str, Any]:
    """The page's X-LatentFT-Meta header (URL-encoded JSON: tab, clip titles and where they start) for the session
    list. It is a header, not part of the body, so it never changes the cache key. Bad or oversized input -> {}."""
    if not header or len(header) > 2000:
        return {}
    try:
        d = json.loads(urllib.parse.unquote(header))
    except ValueError:
        return {}
    if not isinstance(d, dict):
        return {}
    out: dict[str, Any] = {}
    for k in ("tab", "a", "b"):
        if isinstance(d.get(k), str):
            out[f"title_{k}" if k != "tab" else "tab"] = d[k][:160]
    for k in ("a_start", "b_start"):
        if isinstance(d.get(k), (int, float)):
            out[k] = round(float(d[k]), 2)
    return out


def _peek_latentft(raw: bytes) -> dict[str, Any]:
    """Small LatentFT request fields for the session index, without parsing the audio."""
    out: dict[str, Any] = {}
    for k, rx in _LFT_FIELDS.items():
        m = rx.search(raw)
        if m:
            try:
                out[k] = json.loads(m.group(1))
            except ValueError:
                pass
    out["renders"] = len(re.findall(rb'"a"\s*:', raw)) or len(re.findall(rb'"conds"\s*:', raw))
    out["two_clips"] = re.search(rb'"audio_b64_b"\s*:\s*"', raw) is not None
    m = re.search(rb'"op"\s*:\s*"(render|encode|decode|info)"', raw)
    if m:
        out["op"] = m.group(1).decode()
    return out


def _parse_parent(h: str | None) -> tuple | None:
    """X-FlowEdit-Parent: '<morph id>:<slot>' when the input came from an earlier output."""
    m = re.fullmatch(r"\s*([0-9a-f]{6,32})\s*:\s*(\d{1,3})\s*", h or "")
    return (m.group(1), int(m.group(2))) if m else None


def _err_json(msg: str) -> bytes:
    return json.dumps({"error": msg}).encode()


_SEED_RE = re.compile(rb'"seed"\s*:\s*(-?\d+)')


def _peek_result(raw: bytes) -> dict[str, Any]:
    """Cheap facts about a result body without parsing a large one: whether it
    is JSON, its error message if small, its seed (found in the last 4 KB,
    where the server writes it after the audio)."""
    meta: dict[str, Any] = {}
    if len(raw) <= 64 * 1024:
        try:
            obj = json.loads(raw)
            meta["json"] = True
            if isinstance(obj, dict):
                if "error" in obj:
                    meta["error"] = str(obj["error"])[:500]
                if "seed" in obj:
                    meta["seed"] = obj["seed"]
            return meta
        except ValueError:
            meta["json"] = False
            meta["error"] = raw.decode(errors="replace")[:500]
            return meta
    m = _SEED_RE.search(raw[-4096:])
    if m:
        meta["seed"] = int(m.group(1))
    return meta


# LatentFT models the class knows about (hub/web/latentft.html offers them; the worker's model_info is the
# authority on axes). "online" comes from worker features lft:NAME; workers from before the per-model announcement
# (2026-10-19) hold mono + stereo.
LFT_CATALOGUE = {
    "mono": {"label": "Mono · paper model (MLP encoder)", "channels": 1, "encoder": "mlp",
             "note": "Mason Wang's ICLR checkpoint, step 660k; stereo input is downmixed"},
    "stereo": {"label": "Stereo · stereo-v1 (L|R fine-tune)", "channels": 2, "encoder": "mlp",
               "note": "the lab's stereo fine-tune, step 250k; left and right as one 160-channel latent, vocoded per channel"},
    "unet": {"label": "Mono · paper U-Net encoder", "channels": 1, "encoder": "unet",
             "note": "the paper's U-Net-encoder checkpoint, step 658.5k; fp32, slower; the paper prefers it for isolation"},
}
LFT_LEGACY_MODELS = ("mono", "stereo")


def _lft_advertised(h: "Hub") -> bool:
    return any(f.startswith("lft:") for w in h.active_workers() if "latentft" in w.kinds for f in w.features)


def _lft_models_online(h: "Hub") -> list[str]:
    out: set[str] = set()
    for w in h.active_workers():
        if "latentft" not in w.kinds:
            continue
        held = {f[4:] for f in w.features if f.startswith("lft:")}
        out |= held or set(LFT_LEGACY_MODELS)
    return sorted(out)


def _lft_model_of(needs: set) -> str:
    return next((f[4:] for f in needs if f.startswith("lft:")), "?")


class Hub:
    def __init__(self, settings: Settings):
        self.s = settings
        self.pending: collections.deque[Job] = collections.deque()
        self.inflight: dict[str, Job] = {}   # latentft cache key -> the job rendering it (identical requests join it)
        self.running: dict[str, Job] = {}
        self.workers: dict[str, WorkerInfo] = {}
        self.render_times: collections.deque[float] = collections.deque(maxlen=20)
        self.wake = asyncio.Condition()
        self.started_at = time.time()
        self.total_done = 0
        self.total_failed = 0
        self.rejected_budget = 0
    def held_bytes(self) -> int:
        """Peak bytes the jobs now in the hub can occupy (requests held, plus
        the results the running ones will bring back)."""
        return sum(j.cost() for j in self.pending) + sum(j.cost() for j in self.running.values())

    # -- estimates -----------------------------------------------------

    def typical_render_s(self) -> float:
        if self.render_times:
            return statistics.median(self.render_times)
        return self.s.default_render_s

    def active_workers(self) -> list[WorkerInfo]:
        cutoff = time.time() - 120
        return [w for w in self.workers.values() if w.last_seen >= cutoff]

    def eta_s(self, position: int) -> float:
        """Rough wait for the job at `position` (1-based) in the pending queue."""
        n = max(1, len(self.active_workers()))
        ahead = position - 1 + len(self.running)
        return (ahead / n) * self.typical_render_s() + self.typical_render_s()

    # -- queue ops -----------------------------------------------------

    async def submit(self, job: Job) -> None:
        async with self.wake:
            self.pending.append(job)
            # notify_all, not notify: workers serve different kinds, and waking
            # one FlowEdit-only worker for a promptify job left the text worker
            # asleep until its 25 s poll expired (measured 21 s queue waits,
            # 2026-09-23). Every waiter re-checks; the wrong ones go back to sleep.
            self.wake.notify_all()

    def drop_pending(self, job: Job) -> bool:
        try:
            self.pending.remove(job)
        except ValueError:
            return False
        if job.cache_key and self.inflight.get(job.cache_key) is job:
            del self.inflight[job.cache_key]
        return True

    def kinds_online(self) -> set:
        return {k for w in self.active_workers() for k in w.kinds}

    async def take(self, worker: str, wait_s: float, kinds=("flowedit",), model: str = "",
                   features: frozenset = frozenset()) -> Job | None:
        """Hand the oldest pending job of one of `kinds` to `worker`, waiting up to wait_s.
        With require_model set, a worker announcing any other model is not
        given flowedit jobs at all (the class endpoint serves one model)."""
        if self.s.require_model and model != self.s.require_model:
            kinds = tuple(k for k in kinds if k != "flowedit")
        info = self.workers.setdefault(worker, WorkerInfo(worker, time.time()))
        info.last_seen = time.time()
        info.kinds = tuple(kinds)
        info.model = model
        info.features = frozenset(features)
        if not kinds:   # nothing this worker may serve: answer like an empty poll
            await asyncio.sleep(min(wait_s, 5))
            return None
        deadline = time.monotonic() + wait_s
        async with self.wake:
            while True:
                # a job needing a server feature (n_max) waits for a worker that has it
                job = next((j for j in self.pending if j.kind in kinds and j.needs <= info.features), None)
                if job is not None:
                    self.pending.remove(job)
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                try:
                    await asyncio.wait_for(self.wake.wait(), timeout=remaining)
                except asyncio.TimeoutError:
                    return None
        job.started = time.time()
        job.worker = worker
        info.current = job.id
        info.last_seen = job.started
        self.running[job.id] = job
        return job

    def finish(self, job_id: str, status: int, raw: bytes, worker: str | None) -> Job:
        """`raw` is the FlowEdit server's response body, passed to the client
        untouched. A 100 MB result is never parsed here: only a small body
        (an error) is decoded, and the seed is read off the tail."""
        job = self.running.pop(job_id, None)
        if job is None:
            raise KeyError(job_id)
        if job.cache_key and self.inflight.get(job.cache_key) is job:
            del self.inflight[job.cache_key]
        job.finished = time.time()
        if worker and worker in self.workers:
            w = self.workers[worker]
            w.last_seen = job.finished
            w.jobs_done += 1
            w.current = None
        meta = _peek_result(raw)
        ok = 200 <= status < 300 and meta.get("error") is None and meta.get("json", True)
        if ok:
            self.total_done += 1
            if job.started and job.kind == "flowedit":
                self.render_times.append(job.finished - job.started)
        else:
            self.total_failed += 1
        if not job.future.done():
            job.future.set_result((status, raw))
        self._log(job, status, meta)
        return job

    def _log(self, job: Job, status: int, meta: dict[str, Any]) -> None:
        err = meta.get("error")
        rec = {
            "id": job.id, "label": job.label, "client": job.client,
            "worker": job.worker, "status": status, "error": err,
            "created": job.created,
            "queued_s": round((job.started or job.finished or job.created) - job.created, 1),
            "render_s": round(job.finished - job.started, 1) if job.started and job.finished else None,
            "seed": meta.get("seed"),
            "params": job.params_for_log(),
        }
        try:
            self.s.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.s.log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        except OSError as e:  # logging must never fail a job
            log.warning("could not append to %s: %s", self.s.log_path, e)

    async def reap_leases(self) -> None:
        """Fail running jobs whose worker went silent past the lease."""
        while True:
            await asyncio.sleep(10)
            now = time.time()
            for job in list(self.running.values()):
                if job.started and now - job.started > self.s.lease_s:
                    log.warning("job %s: worker %s silent for %.0fs, failing it",
                                job.id, job.worker, now - job.started)
                    self.finish(job.id, 504, _err_json(f"worker {job.worker} did not return a "
                                                      f"result within {self.s.lease_s:.0f}s"),
                                job.worker)

    # -- views ---------------------------------------------------------

    def snapshot(self, detailed: bool) -> dict[str, Any]:
        now = time.time()
        pending = []
        for i, j in enumerate(self.pending, 1):
            item = {"position": i, "kind": j.kind, "waiting_s": round(now - j.created), "eta_s": round(self.eta_s(i))}
            if detailed:
                item.update(id=j.id, label=j.label, client=j.client)
            pending.append(item)
        running = []
        for j in self.running.values():
            item = {"worker": j.worker, "elapsed_s": round(now - (j.started or now))}
            if detailed:
                item.update(id=j.id, label=j.label, client=j.client)
            running.append(item)
        workers = [{"name": w.name, "idle_s": round(now - w.last_seen), "jobs_done": w.jobs_done,
                    "busy": w.current is not None, "kinds": list(w.kinds), "model": w.model,
                    "features": sorted(w.features)} for w in self.workers.values()]
        return {
            "pending": pending, "running": running, "workers": workers,
            "active_workers": len(self.active_workers()),
            "kinds_online": sorted(self.kinds_online()),
            "typical_render_s": round(self.typical_render_s(), 1),
            "done": self.total_done, "failed": self.total_failed,
            "held_mb": round(self.held_bytes() / 2**20, 1),
            "budget_mb": round(self.s.byte_budget / 2**20),
            "rejected_over_budget": self.rejected_budget,
            "uptime_s": round(now - self.started_at),
        }

    def snapshot_text(self) -> str:
        s = self.snapshot(detailed=False)
        lines = [
            "FlowEdit hub",
            f"  workers online : {s['active_workers']}  ({', '.join(w['name'] + ('*' if w['busy'] else '') for w in s['workers']) or 'none'})",
            f"  rendering now  : {len(s['running'])}",
            f"  waiting        : {len(s['pending'])}",
            f"  typical render : {s['typical_render_s']} s",
            f"  done / failed  : {s['done']} / {s['failed']}",
            f"  memory         : {s['held_mb']} MB of {s['budget_mb']} MB budget in use",
        ]
        if s["pending"]:
            lines.append("  queue:")
            for p in s["pending"]:
                lines.append(f"    #{p['position']}  waiting {p['waiting_s']} s, about {p['eta_s']} s to go")
        return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ app


def _bearer(authorization: str | None, x_token: str | None) -> str:
    if x_token:
        return x_token
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return ""


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    hub: Hub | None = None

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        nonlocal hub
        hub = Hub(settings)
        app.state.hub = hub
        reaper = asyncio.create_task(hub.reap_leases())
        if not settings.client_tokens:
            log.warning("FLOWEDIT_CLIENT_TOKENS is empty: nobody can POST /generate")
        if not settings.worker_token:
            log.warning("FLOWEDIT_WORKER_TOKEN is empty: no worker can connect")
        try:
            yield
        finally:
            reaper.cancel()

    app = FastAPI(title="FlowEdit hub", docs_url=None, redoc_url=None, lifespan=lifespan)
    # Sample clips for people with nothing to record: web/samples/*.wav plus a
    # manifest.json with title, labels, licence and credit (built by
    # hub/samples/build_samples.py). Static, public, no token.
    if (WEB_DIR / "samples").is_dir():
        app.mount("/samples", StaticFiles(directory=str(WEB_DIR / "samples")), name="samples")
    # Tempo'd loops for the LatentFT app (web/loops/*.wav + manifest.json, not in this repo). Static, public, no token.
    if (WEB_DIR / "loops").is_dir():
        app.mount("/loops", StaticFiles(directory=str(WEB_DIR / "loops")), name="loops")
    # Searchable sound library (FSD50K + xeno-canto), see library_api.py. The
    # routes answer 404 until library/build_index.py has written the index.
    from library_api import router as library_router  # noqa: PLC0415  (import here: server.py stays runnable without it in tests)
    app.include_router(library_router)
    # Morph history: personal tokens, and every render they make (history.py).
    from history import Store, make_router  # noqa: PLC0415
    store = Store(settings.history_dir) if settings.history_dir else None
    if store is not None:
        store.ensure()
        app.include_router(make_router(store))

    # LatentFT shared result cache + per-user sessions (latentft_store.py). Off unless both dirs are configured.
    lstore = None
    if settings.latentft_cache_dir and settings.latentft_history_dir:
        from latentft_store import LatentStore  # noqa: PLC0415
        lstore = LatentStore(settings.latentft_cache_dir, settings.latentft_history_dir,
                             int(settings.latentft_cache_gb * 2**30), settings.latentft_version)

    def who(token: str | None) -> tuple[str, int | None] | None:
        """(label, user id) for a token: a personal one (history database) is
        labelled with the person's name; a shared env token has no user."""
        if not token:
            return None
        u = store.user_for_token(token) if store is not None else None
        if u:   # personal first: a token kept from the env list (an instructor's) must still get a history
            return u[1], u[0]
        if token in settings.client_tokens:
            return settings.client_tokens[token], None
        return None

    def need_hub() -> Hub:
        assert hub is not None
        return hub

    # -- client side ---------------------------------------------------

    def check_worker(authorization: str | None, x_token: str | None) -> None:
        if not settings.worker_token or _bearer(authorization, x_token) != settings.worker_token:
            raise HTTPException(401, "bad worker token")

    async def _run_job(request: Request, kind: str, token: str | None, client: str | None,
                       raw: bytes, n_outputs: int, needs: tuple = (), parent: str | None = None,
                       est_bytes: int = 0, cache_key: str | None = None, extra: dict | None = None,
                       features: set | None = None) -> Response:
        """features: worker features the job needs beyond the kind (e.g. {"lft:unet"}: a worker holding that model)."""
        h = need_hub()
        ident = who(token)   # sync on purpose: a sub-ms SQLite read, and a thread hop would let arrivals overtake each other in the FIFO
        if ident is None:
            raise HTTPException(401, "missing or unknown token: pass --token (or Authorization: Bearer ...)")
        label, user_id = ident
        if len(h.pending) >= settings.max_queue:
            raise HTTPException(503, f"queue is full ({len(h.pending)} waiting); try again in a minute")
        params = _peek_request(raw)
        if not raw.lstrip().startswith(b"{"):
            raise HTTPException(400, "body must be a JSON object")
        for k in needs:
            if k == "audio_b64":
                if not params.get("audio_b64_len"):
                    raise HTTPException(400, "missing field: audio_b64")
            elif not params.get(k) and not re.search(rb'"' + k.encode() + rb'"\s*:\s*"[^"]', raw):
                raise HTTPException(400, f"missing field: {k}")
        audio_len = params.get("audio_b64_len", 0)
        if audio_len > settings.max_audio_b64:
            raise HTTPException(413, f"audio_b64 is {audio_len // 1024} KB; limit {settings.max_audio_b64 // 1024} KB")
        needs = set(features or ())
        try:
            if kind == "flowedit" and params.get("n_max") not in (None, "") and \
                    int(params["n_max"]) < int(params.get("lfe_steps", 20)):
                needs.add("n_max")    # a server without it would ignore n_max and quietly edit every step
        except (TypeError, ValueError):
            raise HTTPException(400, "n_max and lfe_steps must be integers")
        if needs and not any(needs <= w.features for w in h.active_workers() if kind in w.kinds):
            if kind == "latentft":
                raise HTTPException(503, f"no LatentFT worker online holds model {_lft_model_of(needs)!r} right now "
                                         f"(online: {', '.join(_lft_models_online(h)) or 'none'})")
            raise HTTPException(503, "no GPU worker online supports n_max yet; leave it blank (= steps) for now")
        existing = h.inflight.get(cache_key) if cache_key else None
        if existing is not None and not existing.future.done():
            # an identical request is already queued or rendering: wait for that one instead of rendering twice
            job, joined = existing, True
            job.waiters += 1
            if user_id is not None:
                job.users.append((user_id, label, extra or {}))
            if lstore is not None:
                lstore.shared += 1
            log.info("%s request joined job %s (%d waiting on it)", kind, job.id, job.waiters)
        else:
            joined = False
            job = Job(id=uuid.uuid4().hex[:12], label=label, client=(label if user_id else client or "")[:64],
                      raw=raw, n_outputs=n_outputs, kind=kind, user_id=user_id, parent=_parse_parent(parent),
                      needs=frozenset(needs), est_bytes=est_bytes, cache_key=cache_key,
                      users=[(user_id, label, extra or {})] if user_id is not None else [])
        if not joined and h.held_bytes() + job.cost() > settings.byte_budget:
            h.rejected_budget += 1
            raise HTTPException(503, f"hub memory budget is full ({h.held_bytes() // 2**20} MB held, "
                                     f"{len(h.pending)} waiting); try again in a minute")
        if not joined and kind not in h.kinds_online():
            if kind == "flowedit":
                log.warning("job accepted with no worker online")   # a worker may be seconds from reconnecting
            else:
                raise HTTPException(503, f"no {kind} worker is online right now (GPU workers: "
                                         f"{', '.join(sorted(h.kinds_online())) or 'none'})")
        if not joined:
            if cache_key:
                h.inflight[cache_key] = job
            await h.submit(job)
            log.info("%s job %s queued by %s/%s at position %d", kind, job.id, label, job.client, len(h.pending))

        deadline = time.monotonic() + settings.job_timeout_s
        while not job.future.done():
            if time.monotonic() > deadline:
                if job.waiters > 1:
                    job.waiters -= 1
                    return JSONResponse({"error": "timed out waiting for the render"}, status_code=504)
                if h.drop_pending(job):
                    return JSONResponse({"error": "timed out waiting in queue"}, status_code=504)
                return JSONResponse({"error": "timed out waiting for the render"}, status_code=504)
            if await request.is_disconnected():
                if job.waiters > 1:            # others still want this render: just stop waiting for it
                    job.waiters -= 1
                    return Response(status_code=499)
                if h.drop_pending(job):
                    log.info("job %s dropped: client left while queued", job.id)
                else:
                    log.info("job %s: client left mid-render, result will be discarded", job.id)
                return Response(status_code=499)
            try:
                await asyncio.wait_for(asyncio.shield(job.future), timeout=2.0)
            except asyncio.TimeoutError:
                pass
        status, out = job.future.result()
        headers = {"X-FlowEdit-Job": job.id, "X-FlowEdit-Worker": job.worker or "", "X-FlowEdit-Kind": kind,
                   "X-FlowEdit-Queued-S": f"{(job.started or 0) - job.created:.1f}",
                   "X-FlowEdit-Render-S": f"{(job.finished or 0) - (job.started or 0):.1f}"}
        if cache_key:
            headers["X-FlowEdit-Cache"] = "shared" if joined else "miss"
        return Response(content=out, status_code=status, media_type="application/json", headers=headers)

    async def _body(request: Request) -> bytes:
        raw = await request.body()
        request._body = b""  # noqa: SLF001  starlette caches the body; drop that second copy
        return raw

    @app.post("/generate")
    async def generate(request: Request,
                       authorization: str | None = Header(default=None),
                       x_flowedit_token: str | None = Header(default=None),
                       x_flowedit_client: str | None = Header(default=None),
                       x_flowedit_parent: str | None = Header(default=None)) -> Response:
        raw = await _body(request)
        params = _peek_request(raw)
        try:
            n_outputs = int(params.get("num_intermediates", 9)) + 1
        except (TypeError, ValueError):
            n_outputs = 10
        return await _run_job(request, "flowedit", _bearer(authorization, x_flowedit_token), x_flowedit_client,
                              raw, n_outputs, needs=("src_prompt", "tar_prompt", "audio_b64"), parent=x_flowedit_parent)

    @app.post("/describe")
    async def describe(request: Request,
                       authorization: str | None = Header(default=None),
                       x_flowedit_token: str | None = Header(default=None),
                       x_flowedit_client: str | None = Header(default=None)) -> Response:
        """Caption the input clip in Stable Audio style (a Qwen3-Omni worker)."""
        raw = await _body(request)
        return await _run_job(request, "describe", _bearer(authorization, x_flowedit_token), x_flowedit_client,
                              raw, 0, needs=("audio_b64",))

    @app.post("/promptify")
    async def promptify(request: Request,
                        authorization: str | None = Header(default=None),
                        x_flowedit_token: str | None = Header(default=None),
                        x_flowedit_client: str | None = Header(default=None)) -> Response:
        """Rewrite a prompt into Stable Audio caption style (a Qwen3-Omni worker)."""
        raw = await _body(request)
        return await _run_job(request, "promptify", _bearer(authorization, x_flowedit_token), x_flowedit_client,
                              raw, 0, needs=("text",))

    @app.post("/latentft")
    async def latentft(request: Request,
                       authorization: str | None = Header(default=None),
                       x_flowedit_token: str | None = Header(default=None),
                       x_flowedit_client: str | None = Header(default=None),
                       x_latentft_meta: str | None = Header(default=None)) -> Response:
        """LatentFT renders: one or two ~6-s clips and a list of band masks / blends, all rendered from the
        same noise. The result carries one 22.05-kHz 16-bit WAV per render (about 0.35 MB per channel in
        base64) plus each clip's vocoder-only reference."""
        raw = await _body(request)
        peek = _peek_latentft(raw)
        n = min(peek.get("renders", 0), 64) + 2
        if peek.get("rate_detail") == "bins":
            n *= 3                                   # the full-resolution rate picture is ~0.4 MB per render
        if peek.get("return_latents") is True:
            n *= 3                                   # first-window latents: ~0.2 MB each for input, conditions, output
        stereo = re.search(rb'"model"\s*:\s*"mono"', raw) is None
        model = peek.get("model") if isinstance(peek.get("model"), str) else "mono"
        h = need_hub()
        features: set = set()
        is_info = peek.get("op") == "info"
        if _lft_advertised(h) and not is_info:   # route by model (old workers hold mono + stereo); info goes to any LatentFT worker
            features = {f"lft:{model}"}
        # clip B is bounded like clip A (the generic check regexes only "audio_b64")
        mb = re.search(rb'"audio_b64_b"\s*:\s*"', raw)
        if mb:
            end = raw.find(b'"', mb.end())
            blen = (end if end >= 0 else len(raw)) - mb.end()
            if blen > settings.max_audio_b64:
                raise HTTPException(413, f"audio_b64_b is {blen // 1024} KB; limit {settings.max_audio_b64 // 1024} KB")
        # every returned WAV is as long as the selection ("seconds", 5.944..30 s; default the clip sent):
        # 22.05 kHz 16-bit is ~59 kB/s per channel in base64
        m = re.search(rb'"seconds"\s*:\s*([0-9.]+)', raw)
        secs = float(m.group(1)) if m else _peek_request(raw).get("audio_b64_len", 0) / 117_600
        secs = min(max(secs, 5.944), 30.0)
        token = _bearer(authorization, x_flowedit_token)
        extra = _lft_meta(x_latentft_meta)
        key = lstore.key(raw) if (lstore is not None and not is_info) else None   # info is live, never cached
        if key is not None:
            ident = who(token)
            if ident is None:
                raise HTTPException(401, "missing or unknown token: pass --token (or Authorization: Bearer ...)")
            hit = await asyncio.to_thread(lstore.get, key)
            if hit is not None:
                lstore.hits += 1
                label, user_id = ident
                if user_id is not None:
                    jid = "c" + uuid.uuid4().hex[:11]
                    meta = {"cache": "hit", **_peek_latentft(raw), **extra}
                    try:
                        await asyncio.to_thread(lstore.record, user_id, label, jid, raw, hit, None, meta)
                    except OSError as e:
                        log.warning("latentft history (hit) for %s: %s", label, e)
                log.info("latentft cache hit %s for %s", key[:12], ident[0])
                return FileResponse(hit, media_type="application/json",
                                    headers={"X-FlowEdit-Cache": "hit", "X-FlowEdit-Kind": "latentft", "X-FlowEdit-Render-S": "0.0",
                                             "X-FlowEdit-Queued-S": "0.0", "X-FlowEdit-Worker": "cache"})
            lstore.misses += 1
        needs_fields = () if peek.get("op") in ("decode", "info") else ("audio_b64",)
        return await _run_job(request, "latentft", token, x_flowedit_client,
                              raw, n, needs=needs_fields,
                              est_bytes=int(n * secs * (120_000 if stereo else 60_000)), cache_key=key, extra=extra,
                              features=features)

    @app.get("/latentft/models")
    async def latentft_models() -> dict[str, Any]:
        """The LatentFT models: a catalogue with online flags. Workers advertise the models they hold as features
        lft:NAME (and lft-api:2 for the per-bin request format); a worker advertising nothing holds mono + stereo."""
        h = need_hub()
        workers = [w for w in h.active_workers() if "latentft" in w.kinds]
        online = set(_lft_models_online(h))
        names = list(LFT_CATALOGUE) + sorted(online - set(LFT_CATALOGUE))
        rows = []
        for name in names:
            holders = [w.name for w in workers if f"lft:{name}" in w.features
                       or (not any(f.startswith("lft:") for f in w.features) and name in LFT_LEGACY_MODELS)]
            rows.append({"name": name, **LFT_CATALOGUE.get(name, {"label": name}), "online": name in online, "workers": holders})
        api = 2 if any("lft-api:2" in w.features for w in workers) else (1 if workers else None)
        return {"api": api, "kinds_online": sorted(h.kinds_online()), "models": rows}

    # -- a personal token's own LatentFT sessions (latentft_store.py): list, and fetch one back --------------
    def _lft_user(authorization: str | None, x_token: str | None) -> int:
        if lstore is None:
            raise HTTPException(404, "LatentFT history is off on this hub")
        ident = who(_bearer(authorization, x_token))
        if ident is None or ident[1] is None:
            raise HTTPException(401, "history needs a personal token (your sign-in link)")
        return ident[1]

    @app.get("/latentft/history")
    async def latentft_history(limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0),
                               authorization: str | None = Header(default=None),
                               x_flowedit_token: str | None = Header(default=None)) -> dict[str, Any]:
        uid = _lft_user(authorization, x_flowedit_token)
        total, rows = await asyncio.to_thread(lstore.sessions, uid, limit, offset)
        return {"total": total, "offset": offset, "count": len(rows),
                "results": [{k: v for k, v in r.items() if k != "user_id"} for r in rows]}

    @app.get("/latentft/history/{job_id}/{part}")
    async def latentft_session(job_id: str, part: str,
                               authorization: str | None = Header(default=None),
                               x_flowedit_token: str | None = Header(default=None)) -> FileResponse:
        uid = _lft_user(authorization, x_flowedit_token)
        if part not in ("request", "result") or not re.fullmatch(r"[0-9a-z-]{1,40}", job_id):
            raise HTTPException(404, "no such session")
        f = lstore.session_file(uid, job_id, "req" if part == "request" else "res")
        if f is None:
            raise HTTPException(404, "no such session")
        return FileResponse(f, media_type="application/json")

    @app.get("/whoami")
    async def whoami(authorization: str | None = Header(default=None),
                     x_flowedit_token: str | None = Header(default=None)) -> dict[str, Any]:
        """Is this a client token, and whose? 401 for an unknown token. For other services' sign-in: a personal token gives {"personal": true, "label": <name>}, a shared env token
        {"personal": false, "label": <its label>}. Never returns the token."""
        ident = who(_bearer(authorization, x_flowedit_token))
        if ident is None:
            raise HTTPException(401, "unknown token")
        label, user_id = ident
        return {"ok": True, "label": label, "personal": user_id is not None}

    @app.get("/queue")
    async def queue(authorization: str | None = Header(default=None),
                    x_flowedit_token: str | None = Header(default=None)) -> dict[str, Any]:
        token = _bearer(authorization, x_flowedit_token)
        detailed = (token and token == settings.worker_token) or who(token) is not None
        return need_hub().snapshot(detailed=bool(detailed))

    @app.get("/health")
    async def health() -> dict[str, Any]:
        s = need_hub().snapshot(detailed=False)
        return {"ok": True, "active_workers": s["active_workers"], "pending": len(s["pending"]),
                "workers": [w for w in s["workers"] if w["idle_s"] < 120],
                "kinds_online": s["kinds_online"],
                "running": len(s["running"]), "done": s["done"], "failed": s["failed"],
                "held_mb": s["held_mb"], "budget_mb": s["budget_mb"],
                "rejected_over_budget": s["rejected_over_budget"],
                "typical_render_s": s["typical_render_s"], "uptime_s": s["uptime_s"],
                "latentft_cache": (await asyncio.to_thread(lstore.stats)) if lstore is not None else None}

    @app.get("/status", response_class=PlainTextResponse)
    async def status_text() -> str:
        return need_hub().snapshot_text()

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        """The web app (web/index.html): record or upload, generate through
        this hub, morph across the captures in WebAudio. Read per request so a
        push updates it without a restart."""
        page = WEB_DIR / "index.html"
        if not page.is_file():
            return HTMLResponse("<pre>" + need_hub().snapshot_text() + "</pre>")
        return HTMLResponse(page.read_text(encoding="utf-8"),
                            headers={"Cache-Control": "no-cache"})

    @app.get("/latentft", response_class=HTMLResponse)
    async def latentft_page() -> HTMLResponse:
        """The LatentFT web app (web/latentft.html), read per request like the FlowEdit page."""
        page = WEB_DIR / "latentft.html"
        if not page.is_file():
            raise HTTPException(404, "latentft.html is not deployed")
        return HTMLResponse(page.read_text(encoding="utf-8"), headers={"Cache-Control": "no-cache"})

    # -- worker side ---------------------------------------------------

    @app.get("/worker/next")
    async def worker_next(worker: str = Query(..., min_length=1, max_length=64),
                          wait: float = Query(25.0, ge=0, le=60),
                          kinds: str = Query("flowedit", max_length=100),
                          model: str = Query("", max_length=300),
                          features: str = Query("", max_length=200),
                          authorization: str | None = Header(default=None),
                          x_flowedit_token: str | None = Header(default=None)) -> Response:
        check_worker(authorization, x_flowedit_token)
        ks = tuple(k.strip() for k in kinds.split(",") if k.strip()) or ("flowedit",)
        feats = frozenset(f.strip() for f in features.split(",") if f.strip())
        job = await need_hub().take(worker, wait, ks, model, feats)
        if job is None:
            return Response(status_code=204)
        log.info("%s job %s -> worker %s (queued %.1fs)", job.kind, job.id, worker, job.started - job.created)
        return Response(content=job.raw, media_type="application/json",
                        headers={"X-FlowEdit-Job": job.id, "X-FlowEdit-Client": job.client, "X-FlowEdit-Kind": job.kind})

    @app.post("/worker/result/{job_id}")
    async def worker_result(job_id: str, request: Request,
                            status: int = Query(200, ge=100, le=599),
                            worker: str | None = Query(None),
                            model: str | None = Query(None, max_length=300),
                            authorization: str | None = Header(default=None),
                            x_flowedit_token: str | None = Header(default=None)) -> dict[str, Any]:
        check_worker(authorization, x_flowedit_token)
        raw = await request.body()
        try:
            job = need_hub().finish(job_id, status, raw, worker)
        except KeyError:
            raise HTTPException(404, f"unknown or already finished job {job_id}")
        log.info("job %s done by %s: status %d, render %.1fs", job.id, job.worker, status,
                 (job.finished or 0) - (job.started or 0))
        if (lstore is not None and job.kind == "latentft" and job.cache_key and 200 <= status < 300
                and not raw[:64].lstrip().startswith(b'{"error"')):
            try:
                cached = await asyncio.to_thread(lstore.put, job.cache_key, raw)
                meta = {"cache": "rendered", "worker": job.worker, "render_s": round((job.finished or 0) - (job.started or 0), 1),
                        **_peek_latentft(job.raw)}
                for i, (uid, lab, ex) in enumerate(job.users):
                    await asyncio.to_thread(lstore.record, uid, lab, job.id if i == 0 else f"{job.id}-{i}", job.raw, cached, None,
                                            {**meta, **ex})
            except OSError as e:   # caching or history must never fail a render
                log.warning("job %s: latentft cache/history: %s", job.id, e)
        if (store is not None and job.user_id is not None and job.kind == "flowedit" and 200 <= status < 300
                and not raw[:64].lstrip().startswith(b'{"error"')):
            # the client already has its answer; this only costs the worker's POST a disk write
            meta = {"created": job.created, "model": model, "worker": job.worker,
                    "render_s": round((job.finished or 0) - (job.started or 0), 1),
                    "parent_id": job.parent[0] if job.parent else None,
                    "parent_slot": job.parent[1] if job.parent else None}
            try:
                await asyncio.to_thread(store.spool_job, job.id, job.user_id, job.raw, raw, meta)
            except OSError as e:   # history must never fail a render
                log.warning("job %s: could not spool for history: %s", job.id, e)
        return {"ok": True}

    return app


# `uvicorn hub.server:app` / `uvicorn server:app`
app = create_app()


def main() -> None:
    import argparse
    import uvicorn
    ap = argparse.ArgumentParser(description="FlowEdit hub (queue front)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # Workers hold 25 s long-polls open; without this a restart waits for them.
    uvicorn.run(app, host=args.host, port=args.port, log_level="info", timeout_graceful_shutdown=3)


if __name__ == "__main__":
    main()
