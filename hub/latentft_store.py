"""LatentFT result cache (shared by everyone) and per-user session history, on the history volume.

A LatentFT render is a pure function of its request: the same model, audio, selection, seed and band settings give
the same output. So the hub keys every POST /latentft body by sha256(version + body): a byte-identical request is
answered from disk with no GPU, and identical requests in flight share one render (server.py). `version` names the
worker/model generation (env FLOWEDIT_LATENTFT_VERSION); change it whenever the worker or weights change so old
results stop matching.

Layout (both on one filesystem, so history entries are hard links: free, and they survive cache eviction):
    <cache>/<k[:2]>/<k>.json                     the worker's response body, verbatim
    <history>/<user_id>/<job_id>.req.json        the request body (the student's clips + settings), verbatim
    <history>/<user_id>/<job_id>.res.json        hard link to (or copy of) the cached response
    <history>/index.jsonl                        one line per saved session: user, label, job, time, small params
The cache is capped (FLOWEDIT_LATENTFT_CACHE_GB, default 50); the least recently used results go first. History is not
capped here; disk use is reported on /health.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
from pathlib import Path


class LatentStore:
    def __init__(self, cache_dir: Path, history_dir: Path, cap_bytes: int, version: str):
        self.cache, self.hist, self.cap, self.version = Path(cache_dir), Path(history_dir), int(cap_bytes), version
        self.cache.mkdir(parents=True, exist_ok=True)
        self.hist.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.hits = self.misses = self.shared = 0

    def key(self, raw: bytes) -> str:
        return hashlib.sha256(self.version.encode() + b"\0" + raw).hexdigest()

    def path(self, key: str) -> Path:
        return self.cache / key[:2] / f"{key}.json"

    def get(self, key: str) -> Path | None:
        p = self.path(key)
        if p.is_file():
            try:
                os.utime(p)                              # LRU: a hit makes it recent
            except OSError:
                pass
            return p
        return None

    def put(self, key: str, raw: bytes) -> Path:
        p = self.path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".tmp{os.getpid()}.{threading.get_ident()}")
        tmp.write_bytes(raw)
        os.replace(tmp, p)                               # atomic: readers never see a half-written result
        self.prune()
        return p

    def prune(self) -> int:
        """Drop least-recently-used results until the cache is under its cap. Returns bytes freed."""
        with self._lock:
            files = [(f.stat().st_mtime, f.stat().st_size, f) for f in self.cache.glob("*/*.json")]
            total = sum(s for _, s, _ in files)
            freed = 0
            for _, size, f in sorted(files):
                if total <= self.cap:
                    break
                try:
                    f.unlink()
                    total -= size
                    freed += size
                except OSError:
                    pass
            return freed

    def record(self, user_id: int, label: str, job_id: str, req_raw: bytes, cached: Path | None,
               res_raw: bytes | None, meta: dict) -> None:
        """Save one session for a personal-token user: the request, and the result as a hard link to the cache."""
        d = self.hist / str(user_id)
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{job_id}.req.json").write_bytes(req_raw)
        res = d / f"{job_id}.res.json"
        try:
            if cached is not None:
                os.link(cached, res)
            elif res_raw is not None:
                res.write_bytes(res_raw)
        except OSError:
            if cached is not None:
                shutil.copyfile(cached, res)
        line = {"user_id": user_id, "label": label, "job": job_id, "time": time.time(), **meta}
        with self._lock, open(self.hist / "index.jsonl", "a") as f:
            f.write(json.dumps(line) + "\n")

    def sessions(self, user_id: int, limit: int = 50, offset: int = 0) -> tuple[int, list[dict]]:
        """A user's saved sessions, newest first (from index.jsonl; entries whose files are gone are skipped)."""
        idx = self.hist / "index.jsonl"
        rows = []
        if idx.is_file():
            with open(idx) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if r.get("user_id") == user_id and (self.hist / str(user_id) / f"{r.get('job')}.req.json").is_file():
                        rows.append(r)
        rows.reverse()
        return len(rows), rows[offset: offset + limit]

    def session_file(self, user_id: int, job_id: str, part: str) -> Path | None:
        """<history>/<user>/<job>.<req|res>.json, or None. job ids are hub-made ([0-9a-z-]), checked by the caller."""
        p = self.hist / str(user_id) / f"{job_id}.{part}.json"
        return p if p.is_file() else None

    def stats(self) -> dict:
        files = list(self.cache.glob("*/*.json"))
        du = shutil.disk_usage(self.hist)
        return {"version": self.version, "entries": len(files), "mb": round(sum(f.stat().st_size for f in files) / 2**20, 1),
                "cap_gb": round(self.cap / 2**30, 1), "hits": self.hits, "misses": self.misses, "shared": self.shared,
                "history_volume_free_gb": round(du.free / 2**30, 1), "history_volume_used_pct": round(100 * du.used / du.total, 1)}
