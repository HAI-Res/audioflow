"""Morph history: every render made with a personal token is kept, and only
its owner can see, search, play, download or delete it.

Flow
    hub (server.py)   a finished flowedit job with a personal token is written
                      to <history>/spool/ as the raw request, the raw result
                      and a small meta file (written last, so its presence
                      means the other two are complete)
    ingester          `python history.py ingest`, its own systemd unit. Parses
                      one spooled job at a time, writes one FLAC per slot plus
                      a peaks blob, inserts the rows, deletes the spool files
    router            /me and /history/... in the hub, reading the database
                      and serving files after an ownership check

Why a separate ingester: the hub never parses audio (see server.py), so a
100 MB result is never decoded inside the process that holds the queue. The
ingester can use a few hundred MB for a 45 s morph and crash without taking
the queue with it; a job it cannot read is moved to spool/failed/.

Layout under FLOWEDIT_HISTORY (default /srv/history, ideally its own volume):
    history.sqlite                       users, morphs, slots, morph_fts (FTS5)
    audio/<user_id>/<morph_id>/NN_<label>.flac
    spool/<job>.req  <job>.res  <job>.json

Peaks: for each slot the ingester stores PEAK_BINS (min, max) pairs as int8,
taken over all channels. A waveform at any width is drawn from these by
taking the min of the mins and the max of the maxes of the bins that fall in
each pixel column (never the average: that erases transients). The browser
never decodes a file to draw a row.

Users and tokens (run on the server as the hub's user):
    python history.py users add Alice "Bob Chen"   prints name, token, sign-in link
    python history.py users add Alice --token T      keep an existing token
    python history.py users list | reset NAME | disable NAME | enable NAME
    python history.py users rename OLD NEW         the link keeps working
Only the SHA-256 of a token is stored; a lost token is replaced with `reset`.

Routes (all need a personal token: Authorization: Bearer, or a `token` form
field on the download POST so the browser can stream the zip to disk):
    GET    /me
    GET    /history?q=&sort=&starred=&tag=&limit=&offset=     -> {total, results}
    GET    /history/{id}
    GET    /history/{id}/peaks?bins=120                       -> {bins, slots: [[lo, hi, lo, hi, ...], ...]}
    GET    /history/{id}/slot/{idx}                           FLAC
    PATCH  /history/{id}           {starred?, notes?, tags?}
    DELETE /history/{id}
    POST   /history/download       form: token, ids=a,b,c | all=1 (+ the list filters), format=flac|wav
"""

from __future__ import annotations

import asyncio
import base64
import csv
import hashlib
import io
import json
import logging
import os
import queue
import re
import secrets
import shutil
import sqlite3
import sys
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import soundfile as sf
from fastapi import APIRouter, Form, Header, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, StreamingResponse

log = logging.getLogger("flowedit-history")

PEAK_BINS = 1000
PUBLIC_URL = os.environ.get("FLOWEDIT_PUBLIC_URL", "http://127.0.0.1:8080")

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(
  id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, token_sha256 TEXT UNIQUE NOT NULL,
  created REAL NOT NULL, disabled INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS morphs(
  id TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id), created REAL NOT NULL,
  src_prompt TEXT NOT NULL DEFAULT '', tar_prompt TEXT NOT NULL DEFAULT '', params TEXT NOT NULL,
  seed INTEGER, model TEXT, duration_s REAL, n_slots INTEGER, render_s REAL,
  parent_id TEXT, parent_slot INTEGER,
  starred INTEGER NOT NULL DEFAULT 0, notes TEXT NOT NULL DEFAULT '', tags TEXT NOT NULL DEFAULT '');
CREATE INDEX IF NOT EXISTS morphs_user_created ON morphs(user_id, created);
CREATE TABLE IF NOT EXISTS slots(
  morph_id TEXT NOT NULL, idx INTEGER NOT NULL, label TEXT NOT NULL, t REAL, file TEXT NOT NULL,
  frames INTEGER, sr INTEGER, channels INTEGER, peaks BLOB, PRIMARY KEY(morph_id, idx));
CREATE VIRTUAL TABLE IF NOT EXISTS morph_fts USING fts5(morph_id UNINDEXED, src, tar, notes, tags);
"""


def sha(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class Store:
    """The history directory and its database. Every call opens its own
    connection: three processes write (hub, ingester, users CLI), and WAL +
    busy_timeout make that safe without a server."""

    def __init__(self, root: Path | str):
        self.root = Path(root)
        self.db_path = self.root / "history.sqlite"
        self.spool = self.root / "spool"
        self.audio = self.root / "audio"
        self._ready = False

    def ensure(self) -> bool:
        """Create the layout and schema; False if the directory is not usable
        (then the routes answer 503 and the hub simply keeps no history)."""
        if self._ready:
            return True
        try:
            for d in (self.root, self.spool, self.spool / "failed", self.audio):
                d.mkdir(parents=True, exist_ok=True)
            with self.db() as db:
                db.executescript(SCHEMA)
            self._ready = True
        except OSError as e:
            log.warning("history disabled: %s is not usable (%s)", self.root, e)
        return self._ready

    def db(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.db_path, timeout=30, check_same_thread=False)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA busy_timeout=30000")
        db.execute("PRAGMA foreign_keys=ON")
        return db

    # -- users ---------------------------------------------------------

    def user_for_token(self, token: str) -> tuple[int, str] | None:
        if not token or not self.ensure():
            return None
        with self.db() as db:
            r = db.execute("SELECT id, name FROM users WHERE token_sha256=? AND NOT disabled", (sha(token),)).fetchone()
        return (r["id"], r["name"]) if r else None

    def add_user(self, name: str, token: str | None = None) -> str:
        token = token or secrets.token_urlsafe(18)
        self.ensure()
        with self.db() as db:
            db.execute("INSERT INTO users(name, token_sha256, created) VALUES(?,?,?)", (name, sha(token), time.time()))
        return token

    def reset_user(self, name: str) -> str:
        token = secrets.token_urlsafe(18)
        with self.db() as db:
            if db.execute("UPDATE users SET token_sha256=? WHERE name=?", (sha(token), name)).rowcount != 1:
                raise KeyError(name)
        return token

    # -- spool (called by the hub, in a thread) --------------------------

    def spool_job(self, job_id: str, user_id: int, request_raw: bytes, result_raw: bytes, meta: dict) -> None:
        if not self.ensure():
            return
        (self.spool / f"{job_id}.req").write_bytes(request_raw)
        (self.spool / f"{job_id}.res").write_bytes(result_raw)
        tmp = self.spool / f"{job_id}.json.tmp"
        tmp.write_text(json.dumps({"job_id": job_id, "user_id": user_id, **meta}))
        tmp.rename(self.spool / f"{job_id}.json")   # last: its presence means the job is complete

    # -- ingest ----------------------------------------------------------

    def pending(self) -> list[Path]:
        return sorted(self.spool.glob("*.json"), key=lambda p: p.stat().st_mtime)

    def ingest_one(self, meta_path: Path) -> str:
        meta = json.loads(meta_path.read_text())
        job = meta["job_id"]
        req_p, res_p = self.spool / f"{job}.req", self.spool / f"{job}.res"
        try:
            self._ingest(meta, json.loads(req_p.read_bytes()), json.loads(res_p.read_bytes()))
        except Exception:
            for p in (meta_path, req_p, res_p):
                if p.exists():
                    p.rename(self.spool / "failed" / p.name)
            raise
        for p in (req_p, res_p, meta_path):
            p.unlink(missing_ok=True)
        return job

    def _ingest(self, meta: dict, req: dict, res: dict) -> None:
        if "error" in res or "final" not in res:
            raise ValueError(f"not a successful FlowEdit result: {str(res.get('error'))[:200]}")
        job, uid = meta["job_id"], int(meta["user_id"])
        # slot order is the web player's: input, captures from source-like (high t) to target, final
        items = [("input", 1.0, req["audio_b64"])]
        caps = []
        for it in res.get("intermediates", []):
            try:
                t = float(str(it.get("label", "")).removeprefix("t="))
            except ValueError:
                t = 0.5
            caps.append((str(it.get("label", "")), t, it["audio_b64"]))
        items += sorted(caps, key=lambda c: -c[1])
        items.append(("final", 0.0, res["final"]["audio_b64"]))

        d = self.audio / str(uid) / job
        d.mkdir(parents=True, exist_ok=True)
        rows, duration = [], 0.0
        for idx, (label, t, b64) in enumerate(items):
            data, sr = sf.read(io.BytesIO(base64.b64decode(b64)), dtype="int16", always_2d=True)
            name = f"{idx:02d}_{re.sub(r'[^A-Za-z0-9.=]+', '_', label)}.flac"
            sf.write(d / name, data, sr, format="FLAC", subtype="PCM_16")
            rows.append((job, idx, label, t, f"{uid}/{job}/{name}", len(data), sr, data.shape[1], peaks_of(data)))
            if idx > 0:
                duration = max(duration, len(data) / sr)
        params = {k: v for k, v in req.items() if k != "audio_b64"}
        seed = res.get("seed", params.get("seed"))
        with self.db() as db:
            db.execute("DELETE FROM slots WHERE morph_id=?", (job,))
            db.execute("DELETE FROM morph_fts WHERE morph_id=?", (job,))
            db.execute(
                "INSERT OR REPLACE INTO morphs(id, user_id, created, src_prompt, tar_prompt, params, seed, model,"
                " duration_s, n_slots, render_s, parent_id, parent_slot) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (job, uid, meta.get("created", time.time()), params.get("src_prompt", ""), params.get("tar_prompt", ""),
                 json.dumps(params), seed, meta.get("model"), round(duration, 3), len(rows), meta.get("render_s"),
                 meta.get("parent_id"), meta.get("parent_slot")))
            db.executemany("INSERT INTO slots VALUES(?,?,?,?,?,?,?,?,?)", rows)
            db.execute("INSERT INTO morph_fts(morph_id, src, tar, notes, tags) VALUES(?,?,?,'','')",
                       (job, params.get("src_prompt", ""), params.get("tar_prompt", "")))

    def ingest_loop(self, poll_s: float = 1.0) -> None:
        self.ensure()
        log.info("ingesting from %s", self.spool)
        while True:
            for p in self.pending():
                t0 = time.time()
                try:
                    job = self.ingest_one(p)
                    log.info("ingested %s in %.1fs", job, time.time() - t0)
                except Exception as e:   # one bad job must not stop the loop
                    log.exception("could not ingest %s (moved to spool/failed): %s", p.name, e)
            time.sleep(poll_s)

    # -- queries -----------------------------------------------------------

    def morph(self, uid: int, mid: str) -> sqlite3.Row:
        with self.db() as db:
            r = db.execute("SELECT * FROM morphs WHERE id=? AND user_id=?", (mid, uid)).fetchone()
        if r is None:   # someone else's morph looks exactly like a missing one
            raise HTTPException(404, "no such morph")
        return r

    def slots(self, mid: str) -> list[sqlite3.Row]:
        with self.db() as db:
            return db.execute("SELECT * FROM slots WHERE morph_id=? ORDER BY idx", (mid,)).fetchall()

    def search(self, uid: int, q: str = "", sort: str = "new", starred: bool = False, tag: str = "",
               limit: int | None = 50, offset: int = 0) -> tuple[int, list[sqlite3.Row]]:
        where, args = ["m.user_id=?"], [uid]
        fq = fts_query(q)
        join = ""
        if fq:
            join = "JOIN morph_fts f ON f.morph_id=m.id AND morph_fts MATCH ?"
            args.insert(0, fq)
        if starred:
            where.append("m.starred=1")
        if tag.strip():
            where.append("(',' || m.tags || ',') LIKE ?")
            args.append(f"%,{tag.strip().lower()},%")
        order = SORTS.get(sort, SORTS["new"])
        if sort == "relevance" and fq:
            order = "f.rank"
        base = f"FROM morphs m {join} WHERE {' AND '.join(where)}"
        with self.db() as db:
            total = db.execute(f"SELECT COUNT(*) {base}", args).fetchone()[0]
            page = "" if limit is None else f" LIMIT {int(limit)} OFFSET {int(offset)}"
            rows = db.execute(f"SELECT m.* {base} ORDER BY {order}{page}", args).fetchall()
        return total, rows

    def update(self, uid: int, mid: str, starred=None, notes=None, tags=None) -> None:
        m = self.morph(uid, mid)
        sets, args = [], []
        if starred is not None:
            sets.append("starred=?"); args.append(1 if starred else 0)
        if notes is not None:
            sets.append("notes=?"); args.append(str(notes)[:4000])
        if tags is not None:
            clean = ",".join(dict.fromkeys(t.strip().lower() for t in re.split(r"[,\n]", ",".join(tags) if isinstance(tags, list) else str(tags)) if t.strip()))
            sets.append("tags=?"); args.append(clean[:1000])
        if not sets:
            return
        with self.db() as db:
            db.execute(f"UPDATE morphs SET {', '.join(sets)} WHERE id=?", (*args, mid))
            r = db.execute("SELECT notes, tags FROM morphs WHERE id=?", (mid,)).fetchone()
            db.execute("DELETE FROM morph_fts WHERE morph_id=?", (mid,))
            db.execute("INSERT INTO morph_fts(morph_id, src, tar, notes, tags) VALUES(?,?,?,?,?)",
                       (mid, m["src_prompt"], m["tar_prompt"], r["notes"], r["tags"].replace(",", " ")))

    def delete(self, uid: int, mid: str) -> None:
        self.morph(uid, mid)
        with self.db() as db:
            db.execute("DELETE FROM slots WHERE morph_id=?", (mid,))
            db.execute("DELETE FROM morph_fts WHERE morph_id=?", (mid,))
            db.execute("DELETE FROM morphs WHERE id=?", (mid,))
        shutil.rmtree(self.audio / str(uid) / mid, ignore_errors=True)

    def backup(self, dest_dir: Path, keep: int = 14) -> Path:
        """A consistent copy of the database (sqlite's online backup, safe while
        the hub writes), keeping the newest `keep`. The audio is covered by
        snapshots of the volume, not by this."""
        dest_dir.mkdir(parents=True, exist_ok=True)
        out = dest_dir / f"history-{time.strftime('%Y%m%d-%H%M%S')}.sqlite"
        src, dst = self.db(), sqlite3.connect(out)
        with dst:
            src.backup(dst)
        src.close(); dst.close()
        for old in sorted(dest_dir.glob("history-*.sqlite"))[:-keep]:
            old.unlink()
        return out


SORTS = {
    "new": "m.created DESC", "old": "m.created ASC",
    "tar": "m.tar_prompt COLLATE NOCASE ASC, m.created DESC",
    "src": "m.src_prompt COLLATE NOCASE ASC, m.created DESC",
    "starred": "m.starred DESC, m.created DESC",
    "long": "m.duration_s DESC, m.created DESC", "short": "m.duration_s ASC, m.created DESC",
    "cfg": "CAST(json_extract(m.params, '$.tar_lfe_cfg_scale') AS REAL) DESC, m.created DESC",
    "relevance": "m.created DESC",
}


def fts_query(q: str) -> str:
    """Free text -> FTS5: every word a prefix term ('eleph' finds elephant),
    all of them required; quotes and operators are dropped."""
    words = re.findall(r"[^\W_]+", q or "", flags=re.UNICODE)
    return " ".join(f'"{w}"*' for w in words[:12])


def peaks_of(data: np.ndarray, bins: int = PEAK_BINS) -> bytes:
    """(min, max) per bin over all channels, int8, interleaved. `data` is
    frames x channels int16."""
    x = data.astype(np.int32)
    lo, hi = x.min(axis=1), x.max(axis=1)
    return _reduce(lo, hi, bins, scale=127 / 32768).tobytes()


def _reduce(lo: np.ndarray, hi: np.ndarray, bins: int, scale: float = 1.0) -> np.ndarray:
    n = len(lo)
    if n == 0:
        return np.zeros(2 * bins, np.int8)
    starts = np.minimum((np.arange(bins) * n) // bins, n - 1)
    out = np.empty(2 * bins, np.float64)
    out[0::2] = np.minimum.reduceat(lo, starts) * scale
    out[1::2] = np.maximum.reduceat(hi, starts) * scale
    return np.clip(np.round(out), -127, 127).astype(np.int8)


def peaks_at(blob: bytes, bins: int) -> list[int]:
    """Resample stored peaks to `bins` columns: min of mins, max of maxes."""
    a = np.frombuffer(blob, np.int8).astype(np.int32)
    if bins >= len(a) // 2:
        return a.tolist()
    return _reduce(a[0::2], a[1::2], bins).astype(int).tolist()


def morph_json(r: sqlite3.Row, slots: list[sqlite3.Row] | None = None) -> dict[str, Any]:
    out = {k: r[k] for k in ("id", "created", "src_prompt", "tar_prompt", "seed", "model", "duration_s", "n_slots",
                             "render_s", "parent_id", "parent_slot", "notes")}
    out["starred"] = bool(r["starred"])
    out["tags"] = [t for t in r["tags"].split(",") if t]
    out["params"] = json.loads(r["params"])
    if slots is not None:
        out["slots"] = [{"idx": s["idx"], "label": s["label"], "t": s["t"], "seconds": round(s["frames"] / s["sr"], 3)}
                        for s in slots]
    return out


def _slug(s: str, n: int = 40) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", s.split(",", 1)[-1] if s.startswith("TrackType") else s).strip("-")[:n] or "morph"


# ------------------------------------------------------------------ zip streaming


class _Pipe:
    """A write-only file for zipfile: each write lands on a queue that the HTTP
    response drains, so a multi-GB zip is never held in memory or on disk."""

    def __init__(self, q: queue.Queue, cancelled: threading.Event):
        self.q, self.cancelled = q, cancelled

    def write(self, b) -> int:
        if self.cancelled.is_set():
            raise BrokenPipeError("client went away")
        if b:
            while True:
                try:
                    self.q.put(bytes(b), timeout=1)
                    break
                except queue.Full:
                    if self.cancelled.is_set():
                        raise BrokenPipeError("client went away")
        return len(b)

    def flush(self) -> None:
        pass


def _zip_worker(store: Store, uid: int, rows: list[sqlite3.Row], fmt: str, q: queue.Queue, cancelled: threading.Event):
    try:
        with zipfile.ZipFile(_Pipe(q, cancelled), "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
            manifest = io.StringIO()
            cols = ["folder", "id", "created", "src_prompt", "tar_prompt", "seed", "model", "tar_lfe_cfg_scale",
                    "src_lfe_cfg_scale", "lfe_steps", "n_avg", "duration_s", "starred", "tags", "notes", "parent_id"]
            w = csv.writer(manifest)
            w.writerow(cols)
            for r in rows:
                folder = f"{time.strftime('%Y-%m-%d_%H%M', time.localtime(r['created']))}_{_slug(r['tar_prompt'])}_{r['id']}"
                m = morph_json(r)
                p = m["params"]
                w.writerow([folder, r["id"], time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r["created"])),
                            r["src_prompt"], r["tar_prompt"], r["seed"], r["model"] or "", p.get("tar_lfe_cfg_scale"),
                            p.get("src_lfe_cfg_scale"), p.get("lfe_steps"), p.get("n_avg"), r["duration_s"],
                            int(r["starred"]), " ".join(m["tags"]), r["notes"], r["parent_id"] or ""])
                zf.writestr(f"flowedit-history/{folder}/params.json", json.dumps(m, indent=2))
                for s in store.slots(r["id"]):
                    src = store.audio / s["file"]
                    stem = Path(s["file"]).stem
                    if fmt == "wav":
                        data, sr = sf.read(src, dtype="int16", always_2d=True)
                        b = io.BytesIO()
                        sf.write(b, data, sr, format="WAV", subtype="PCM_16")
                        zf.writestr(f"flowedit-history/{folder}/{stem}.wav", b.getvalue())
                    else:
                        zf.write(src, f"flowedit-history/{folder}/{stem}.flac")
            zf.writestr("flowedit-history/manifest.csv", manifest.getvalue())
    except BrokenPipeError:
        log.info("download for user %s cancelled by the client", uid)
    except Exception:
        log.exception("zip for user %s failed", uid)
    finally:
        try:
            q.put(None, timeout=5)
        except queue.Full:
            pass


# ------------------------------------------------------------------ routes


def _bearer(authorization: str | None, x_token: str | None) -> str:
    if x_token:
        return x_token
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return ""


def make_router(store: Store) -> APIRouter:
    router = APIRouter()

    def user(token: str) -> tuple[int, str]:
        if not store.ensure():
            raise HTTPException(503, "history storage is not available on this hub")
        u = store.user_for_token(token)
        if u is None:
            raise HTTPException(401, "history needs a personal token")
        return u

    def who(authorization: str | None = Header(default=None), x_flowedit_token: str | None = Header(default=None)):
        return user(_bearer(authorization, x_flowedit_token))

    @router.get("/me")
    async def me(authorization: str | None = Header(default=None), x_flowedit_token: str | None = Header(default=None)):
        u = store.user_for_token(_bearer(authorization, x_flowedit_token))
        if u is None:
            return {"personal": False}
        with store.db() as db:
            n = db.execute("SELECT COUNT(*) FROM morphs WHERE user_id=?", (u[0],)).fetchone()[0]
        return {"personal": True, "name": u[1], "morphs": n}

    @router.get("/history")
    async def history(q: str = Query("", max_length=200), sort: str = "new", starred: bool = False,
                      tag: str = Query("", max_length=60), limit: int = Query(25, ge=1, le=200),
                      offset: int = Query(0, ge=0),
                      authorization: str | None = Header(default=None), x_flowedit_token: str | None = Header(default=None)):
        uid, _ = who(authorization, x_flowedit_token)
        total, rows = store.search(uid, q, sort, starred, tag, limit, offset)
        return {"total": total, "offset": offset, "count": len(rows),
                "results": [morph_json(r, store.slots(r["id"])) for r in rows]}

    @router.get("/history/{mid}")
    async def one(mid: str, authorization: str | None = Header(default=None), x_flowedit_token: str | None = Header(default=None)):
        uid, _ = who(authorization, x_flowedit_token)
        return morph_json(store.morph(uid, mid), store.slots(mid))

    @router.get("/history/{mid}/peaks")
    async def peaks(mid: str, bins: int = Query(120, ge=8, le=PEAK_BINS),
                    authorization: str | None = Header(default=None), x_flowedit_token: str | None = Header(default=None)):
        uid, _ = who(authorization, x_flowedit_token)
        store.morph(uid, mid)
        return Response(json.dumps({"bins": bins, "slots": [peaks_at(s["peaks"], bins) for s in store.slots(mid)]}),
                        media_type="application/json", headers={"Cache-Control": "private, max-age=86400"})

    @router.get("/history/{mid}/slot/{idx}")
    async def slot(mid: str, idx: int, authorization: str | None = Header(default=None),
                   x_flowedit_token: str | None = Header(default=None)):
        uid, _ = who(authorization, x_flowedit_token)
        store.morph(uid, mid)
        s = next((s for s in store.slots(mid) if s["idx"] == idx), None)
        if s is None:
            raise HTTPException(404, "no such slot")
        return FileResponse(store.audio / s["file"], media_type="audio/flac",
                            headers={"Cache-Control": "private, max-age=86400"})

    @router.patch("/history/{mid}")
    async def patch(mid: str, request: Request, authorization: str | None = Header(default=None),
                    x_flowedit_token: str | None = Header(default=None)):
        uid, _ = who(authorization, x_flowedit_token)
        body = await request.json()
        store.update(uid, mid, body.get("starred"), body.get("notes"), body.get("tags"))
        return morph_json(store.morph(uid, mid), store.slots(mid))

    @router.delete("/history/{mid}")
    async def delete(mid: str, authorization: str | None = Header(default=None),
                     x_flowedit_token: str | None = Header(default=None)):
        uid, _ = who(authorization, x_flowedit_token)
        store.delete(uid, mid)
        return {"ok": True}

    @router.post("/history/download")
    async def download(request: Request, token: str = Form(""), ids: str = Form(""), all: int = Form(0),
                       q: str = Form(""), sort: str = Form("new"), starred: int = Form(0), tag: str = Form(""),
                       format: str = Form("flac"), authorization: str | None = Header(default=None)):
        uid, name = user(token or _bearer(authorization, None))
        if all:
            _, rows = store.search(uid, q, sort, bool(starred), tag, limit=None)
        else:
            want = [i for i in ids.split(",") if i.strip()]
            rows = [store.morph(uid, i.strip()) for i in want]
        if not rows:
            raise HTTPException(400, "nothing selected")
        fmt = "wav" if format == "wav" else "flac"
        q_: queue.Queue = queue.Queue(maxsize=16)
        cancelled = threading.Event()
        threading.Thread(target=_zip_worker, args=(store, uid, rows, fmt, q_, cancelled), daemon=True).start()

        async def body() -> Iterator[bytes]:
            try:
                while True:
                    chunk = await asyncio.to_thread(q_.get)
                    if chunk is None:
                        return
                    yield chunk
            finally:
                cancelled.set()

        fn = f"flowedit-history_{re.sub(r'[^A-Za-z0-9]+', '-', name)}_{time.strftime('%Y%m%d-%H%M')}_{len(rows)}.zip"
        return StreamingResponse(body(), media_type="application/zip",
                                 headers={"Content-Disposition": f'attachment; filename="{fn}"',
                                          "X-Accel-Buffering": "no"})

    return router


# ------------------------------------------------------------------ CLI


def main(argv: list[str] | None = None) -> None:
    import argparse
    ap = argparse.ArgumentParser(description="FlowEdit morph history: ingester, users, backup")
    ap.add_argument("--dir", default=os.environ.get("FLOWEDIT_HISTORY", "/srv/history"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest", help="run the spool ingester forever")
    u = sub.add_parser("users", help="manage personal tokens")
    u.add_argument("action", choices=["add", "list", "reset", "disable", "enable", "rename"])
    u.add_argument("names", nargs="*")
    u.add_argument("--token", help="with add and one name: keep this existing token")
    b = sub.add_parser("backup", help="copy the database to a dated file")
    b.add_argument("--to", default="/srv/library/backups/history")
    b.add_argument("--keep", type=int, default=14)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    store = Store(args.dir)
    if not store.ensure():
        sys.exit(f"{args.dir} is not usable")

    if args.cmd == "ingest":
        store.ingest_loop()
    elif args.cmd == "backup":
        print(store.backup(Path(args.to), args.keep))
    elif args.action == "list":
        with store.db() as db:
            for r in db.execute("SELECT u.name, u.created, u.disabled, COUNT(m.id) n FROM users u "
                                "LEFT JOIN morphs m ON m.user_id=u.id GROUP BY u.id ORDER BY u.name COLLATE NOCASE"):
                print(f"{r['name']}\t{r['n']} morphs\t{time.strftime('%Y-%m-%d', time.localtime(r['created']))}"
                      f"{chr(9) + 'DISABLED' if r['disabled'] else ''}")
    elif args.action in ("add", "reset"):
        if args.token and len(args.names) != 1:
            sys.exit("--token goes with exactly one name")
        print("name\ttoken\tsign-in link")
        for n in args.names:
            try:
                t = store.add_user(n, args.token) if args.action == "add" else store.reset_user(n)
            except sqlite3.IntegrityError:
                print(f"{n}\t(already exists: use reset for a new token)", file=sys.stderr)
                continue
            except KeyError:
                print(f"{n}\t(no such user)", file=sys.stderr)
                continue
            print(f"{n}\t{t}\t{PUBLIC_URL}/#token={t}")
    elif args.action == "rename":
        if len(args.names) != 2:
            sys.exit("rename OLD NEW")
        with store.db() as db:
            if db.execute("UPDATE users SET name=? WHERE name=?", (args.names[1], args.names[0])).rowcount != 1:
                sys.exit(f"no user {args.names[0]!r}")
        print("ok")
    else:
        with store.db() as db:
            for n in args.names:
                db.execute("UPDATE users SET disabled=? WHERE name=?", (1 if args.action == "disable" else 0, n))
        print("ok")


if __name__ == "__main__":
    main()
