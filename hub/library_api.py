"""Sound-library routes for the hub: search the SQLite/FTS5 index that
library/build_index.py writes, and serve 10 s cuts of any clip as WAV.

    GET /library/stats                      counts per source/group, or 404 if no index yet
    GET /library/search?q=...&group=...&source=...&permissive=0|1&all=0|1&limit=25&offset=0  -> {total, results}
    GET /library/clip/{id}?start=<s>&seconds=10   16-bit stereo WAV at the file's rate
    GET /library/genres?source=fsld|fma          genre counts for a music source (LatentFT page filter)

Music sources (fsld = Freesound Loop Dataset loops, fma = Free Music Archive clips, added 2026-10-14; jamendo =
MTG-Jamendo clips, the LatentFT model's training music, added 2026-10-15; all for the LatentFT app) are left out of a search unless `source=` names one or `all=1`, so FlowEdit's library view is
unchanged. Their rows carry bpm, genre, loop_s and license_url, and searches take bpm_min / bpm_max / genre.
Loops are cut without the 20 ms edge fades, so a whole-file cut still loops seamlessly.

FSD50K clips are cut from the local files. xeno-canto clips are fetched from
their download URL the first time, cached under <library>/xenocanto/audio/,
and cut from the cache after that; the loudest-window start is computed on
that first fetch and stored, so the next request lands on the same 10 s.

Everything is indexed. By default a search hides "no derivatives" clips (a
morph is a derivative) and human speech/music; `permissive=1` keeps only
CC0 / CC BY / CC BY-SA; `all=1` lifts every filter. The UI shows the credit
line for every clip, licence included.
"""

from __future__ import annotations

import asyncio
import io
import os
import re
import sqlite3
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import APIRouter, HTTPException, Query, Response

router = APIRouter(prefix="/library")

LIBRARY = Path(os.environ.get("FLOWEDIT_LIBRARY", "/srv/library"))
CLIP_S_DEFAULT = 10.0
CLIP_S_MAX = 47.0
MUSIC_SOURCES = ("fsld", "fma", "jamendo")
SEAMLESS_SOURCES = ("fsld",)        # files are whole loops: no fades at the cut edges
RESULT_FIELDS = ("id", "source", "grp", "title", "species", "labels", "author", "license", "license_ok",
                 "url", "duration_s", "sample_rate", "best_start_s", "quality", "country")
MUSIC_FIELDS = ("bpm", "genre", "loop_s", "license_url")


def _db() -> sqlite3.Connection:
    f = LIBRARY / "library.sqlite"
    if not f.is_file():
        raise HTTPException(404, "no sound library on this hub yet")
    db = sqlite3.connect(f"file:{f}?mode=ro", uri=True, check_same_thread=False)
    db.row_factory = sqlite3.Row
    return db


def _db_rw() -> sqlite3.Connection:
    db = sqlite3.connect(LIBRARY / "library.sqlite", check_same_thread=False, timeout=60)
    db.execute("PRAGMA busy_timeout=60000")
    return db


def _fts_query(q: str) -> str:
    """Turn free text into an FTS5 query: each word becomes a prefix term, so
    'cicad' finds cicada and cicadas; quotes and operators are stripped."""
    words = re.findall(r"[^\W_]+", q, flags=re.UNICODE)
    return " ".join(f'"{w}"*' for w in words[:12])


@router.get("/stats")
async def stats():
    db = _db()
    rows = db.execute("SELECT source, grp, license_ok, COUNT(*) n FROM clips GROUP BY 1,2,3").fetchall()
    out: dict = {"total": 0, "permissive": 0, "usable": 0, "by_source": {}, "by_group": {}}
    music = {"by_source": {}, "by_group": {}, "total": 0, "permissive": 0}
    for r in rows:
        tgt = music if r["source"] in MUSIC_SOURCES else out   # FlowEdit's totals stay what they were
        tgt["total"] += r["n"]
        if r["license_ok"]:
            tgt["permissive"] += r["n"]
    for r in db.execute(f"SELECT source, grp, COUNT(*) n FROM clips c WHERE NOT {NO_DERIVATIVES} "
                        "AND grp NOT IN ('human-or-music') GROUP BY 1,2"):
        if r["source"] in MUSIC_SOURCES:          # counted apart, so FlowEdit's numbers stay what they were
            music["by_source"][r["source"]] = music["by_source"].get(r["source"], 0) + r["n"]
            music["by_group"][r["grp"]] = music["by_group"].get(r["grp"], 0) + r["n"]
            continue
        out["usable"] += r["n"]
        out["by_source"][r["source"]] = out["by_source"].get(r["source"], 0) + r["n"]
        out["by_group"][r["grp"]] = out["by_group"].get(r["grp"], 0) + r["n"]
    if music["total"]:
        out["music"] = music
    return out


@router.get("/genres")
async def genres(source: str = Query(..., max_length=32)):
    if source not in MUSIC_SOURCES:
        raise HTTPException(400, f"source must be one of {', '.join(MUSIC_SOURCES)}")
    db = _db()
    if "genre" not in _columns(db):
        return {"source": source, "genres": []}
    rows = db.execute(f"SELECT genre, COUNT(*) n, MIN(bpm) lo, MAX(bpm) hi FROM clips c WHERE source = ? "
                      f"AND NOT {NO_DERIVATIVES} GROUP BY genre ORDER BY n DESC", (source,)).fetchall()
    return {"source": source, "genres": [{"genre": r["genre"], "count": r["n"], "bpm_min": r["lo"], "bpm_max": r["hi"]}
                                         for r in rows]}


def _columns(db) -> set:
    return {r[1] for r in db.execute("PRAGMA table_info(clips)")}


# Licence policy. A morph is a derivative work, so "no derivatives" clips are
# never offered. Non-commercial clips are: the class is non-commercial and the
# credit is always shown. `permissive=1` narrows to CC0 / CC BY / CC BY-SA
# (what you would want for anything published); `all=1` lifts every filter.
NO_DERIVATIVES = "(c.license LIKE '%-ND%' OR c.license LIKE '% ND%')"


@router.get("/search")
async def search(q: str = Query("", max_length=200), group: str | None = Query(None, max_length=32),
                 source: str | None = Query(None, max_length=32), all: int = Query(0, ge=0, le=1),
                 permissive: int = Query(0, ge=0, le=1), limit: int = Query(25, ge=1, le=100),
                 offset: int = Query(0, ge=0, le=100000),
                 bpm_min: float | None = Query(None, ge=0, le=400), bpm_max: float | None = Query(None, ge=0, le=400),
                 genre: str | None = Query(None, max_length=64)):
    db = _db()
    music_cols = MUSIC_FIELDS[0] in _columns(db)
    where, args = [], []
    if not all and not source:
        where.append("c.source NOT IN (" + ",".join("?" * len(MUSIC_SOURCES)) + ")"); args.extend(MUSIC_SOURCES)
    if music_cols:
        if bpm_min is not None:
            where.append("c.bpm >= ?"); args.append(bpm_min)
        if bpm_max is not None:
            where.append("c.bpm <= ?"); args.append(bpm_max)
        if genre:
            where.append("c.genre = ?"); args.append(genre)
    if permissive:
        where.append("c.license_ok = 1")
    if not all:
        where.append(f"NOT {NO_DERIVATIVES}")
        where.append("c.grp NOT IN ('human-or-music')")
    if group:
        where.append("c.grp = ?"); args.append(group)
    if source:
        where.append("c.source = ?"); args.append(source)
    if q.strip():
        fts = _fts_query(q)
        w = ("AND " + " AND ".join(where)) if where else ""
        sql = f"""SELECT c.*, bm25(clips_fts) AS rank FROM clips_fts f JOIN clips c ON c.id = f.id
                  WHERE clips_fts MATCH ? {w} ORDER BY rank, c.quality DESC, c.id LIMIT ? OFFSET ?"""
        count_sql = f"SELECT COUNT(*) FROM clips_fts f JOIN clips c ON c.id = f.id WHERE clips_fts MATCH ? {w}"
        count_args = [fts] + args
        args = [fts] + args + [limit, offset]
    else:
        w = ("WHERE " + " AND ".join(where)) if where else ""
        # no text: a stable alphabetical browse, so paging makes sense
        sql = f"SELECT c.*, 0 AS rank FROM clips c {w} ORDER BY c.grp, c.title COLLATE NOCASE, c.id LIMIT ? OFFSET ?"
        count_sql = f"SELECT COUNT(*) FROM clips c {w}"
        count_args = list(args)
        args = args + [limit, offset]
    try:
        total = db.execute(count_sql, count_args).fetchone()[0]
        rows = db.execute(sql, args).fetchall()
    except sqlite3.OperationalError as e:
        raise HTTPException(400, f"bad query: {e}")
    fields = RESULT_FIELDS + (MUSIC_FIELDS if music_cols else ())
    return {"query": q, "count": len(rows), "total": total, "offset": offset, "limit": limit, "results": [
        {k: r[k] for k in fields} for r in rows]}


def _fetch_xc(clip_id: str, url: str) -> Path:
    cache = LIBRARY / "xenocanto" / "audio"
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / f"{clip_id.split(':', 1)[1]}.audio"
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "flowedit-hub-library/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest.with_suffix(".part"), "wb") as f:
        f.write(r.read())
    dest.with_suffix(".part").rename(dest)
    return dest


def _loudest_start(path: Path, seconds: float) -> tuple[float, float, int]:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    dur = len(data) / sr
    n = int(seconds * sr)
    if len(data) <= n:
        return 0.0, dur, sr
    mono = data.mean(axis=1).astype(np.float64)
    csum = np.concatenate([[0.0], np.cumsum(mono * mono)])
    starts = np.arange(0, len(mono) - n + 1, max(1, sr // 2))
    energy = csum[starts + n] - csum[starts]
    return float(starts[int(energy.argmax())] / sr), dur, sr


def _cut(path: Path, start: float, seconds: float, fades: bool = True) -> bytes:
    info = sf.info(str(path))
    sr = info.samplerate
    start_f = max(0, min(int(start * sr), max(0, info.frames - 1)))
    n = int(seconds * sr)
    data, _ = sf.read(str(path), start=start_f, frames=n, dtype="float32", always_2d=True)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    f = min(int(0.02 * sr), len(data) // 2) if fades else 0
    if f > 0:
        ramp = np.linspace(0, 1, f, dtype=np.float32)[:, None]
        data = data.copy()
        data[:f] *= ramp
        data[-f:] *= ramp[::-1]
    peak = float(np.abs(data).max()) if len(data) else 0.0
    if peak > 0:
        data *= (10 ** (-1 / 20)) / peak
    buf = io.BytesIO()
    sf.write(buf, np.clip(data, -1, 1), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _prepare_clip(clip_id: str, start: float | None, seconds: float) -> tuple[bytes, dict]:
    db = _db()
    row = db.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()
    if row is None:
        raise HTTPException(404, f"unknown clip {clip_id}")
    path = Path(row["path"])
    best = row["best_start_s"]
    if row["source"] == "xenocanto":
        path = _fetch_xc(clip_id, row["path"])
        if best is None:
            best, dur, sr = _loudest_start(path, seconds)
            with _db_rw() as w:
                w.execute("UPDATE clips SET best_start_s = ?, duration_s = ?, sample_rate = ? WHERE id = ?",
                          (round(best, 2), round(dur, 2), sr, clip_id))
    if not path.is_file():
        raise HTTPException(404, f"audio for {clip_id} is not on this hub")
    if start is None:
        start = best or 0.0
    wav = _cut(path, start, seconds, fades=row["source"] not in SEAMLESS_SOURCES)
    meta = {"id": clip_id, "title": row["title"], "author": row["author"], "license": row["license"],
            "url": row["url"], "source": row["source"], "start": start}
    return wav, meta


@router.get("/clip/{clip_id}")
async def clip(clip_id: str, start: float | None = Query(None, ge=0),
               seconds: float = Query(CLIP_S_DEFAULT, gt=0, le=CLIP_S_MAX)):
    wav, meta = await asyncio.to_thread(_prepare_clip, clip_id, start, seconds)
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{meta['id']}_{meta['title']}")[:80]
    return Response(content=wav, media_type="audio/wav", headers={
        "Content-Disposition": f'inline; filename="{safe}.wav"',
        "X-Library-Title": meta["title"].encode("ascii", "replace").decode(),
        "X-Library-Author": str(meta["author"]).encode("ascii", "replace").decode(),
        "X-Library-License": meta["license"], "X-Library-Url": meta["url"], "X-Library-Source": meta["source"],
        "X-Library-Start": f"{meta['start']:.2f}", "Cache-Control": "public, max-age=86400",
    })
