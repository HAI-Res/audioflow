#!/usr/bin/env python3
"""Build the searchable sound library index: one SQLite database with an FTS5
table over FSD50K (local files) and xeno-canto (metadata now, audio fetched on
demand by the hub). Runs on the VM inside the hub's venv:

    /opt/flowedit-hub/.venv/bin/python /opt/flowedit-hub/library/build_index.py \\
        --library /srv/library fsd50k            # after fetch_fsd50k.sh finished
    ... build_index.py --library /srv/library xenocanto --groups birds,frogs,grasshoppers,bats
    ... build_index.py --library /srv/library --db library-new.sqlite rows fsld/rows.jsonl fma/rows.jsonl
                                             # music sources prepared elsewhere (not in this repo): one library row per line

Layout under --library:
    library.sqlite                 the index (this script writes it)
    fsd50k/FSD50K.{dev,eval}_audio/<id>.wav, FSD50K.ground_truth/, FSD50K.metadata/
    xenocanto/meta.jsonl           one API record per line, appended by the crawl
    xenocanto/audio/<id>.<ext>     fetched on demand by the hub, cached

Schema (table `clips`, plus FTS5 `clips_fts` over the text columns):
    id TEXT PK        'fsd:<fname>' or 'xc:<id>'
    source            'fsd50k' | 'xenocanto'
    grp               birds | insects | frogs | mammals | bats | other
    title, species, labels, description, tags, author   (searchable)
    license           short form; license_ok = 1 when CC0 / CC BY / CC BY-SA
    url               where the credit points
    path              local file (fsd50k) or remote download URL (xenocanto)
    duration_s, sample_rate, best_start_s    best_start = loudest 10 s window; NULL until known
    bpm, genre, loop_s, license_url          music sources only (fsld = Freesound Loop Dataset loops,
                                             fma = Free Music Archive clips, jamendo = MTG-Jamendo clips);
                                             NULL elsewhere. loop_s is the
                                             length of one loop when the file is that loop tiled.

FSD50K label -> group uses the leaf-first rule from samples/build_samples.py;
clips whose leaves point at two groups get 'other', and Human/Music/etc. are
kept but flagged so the UI can hide them. Everything is indexed, permissive or
not; `license_ok` is the filter, not the crawl.
"""

import argparse
import csv
import io
import json
import re
import sqlite3
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

CLIP_S = 10.0

FSD_GROUPS = {
    "birds":   ["Bird", "Bird_vocalization_and_bird_call_and_bird_song", "Chirp_and_tweet", "Crow", "Gull_and_seagull",
                "Chicken_and_rooster", "Fowl"],
    "insects": ["Insect", "Cricket"],
    "frogs":   ["Frog"],
    "mammals": ["Dog", "Bark", "Cat", "Meow", "Purr", "Growling", "Livestock_and_farm_animals_and_working_animals",
                "Domestic_animals_and_pets"],
}
FSD_ANIMAL_PARENTS = {"Animal", "Wild_animals", "Domestic_animals_and_pets", "Livestock_and_farm_animals_and_working_animals"}
FSD_HUMAN_OR_MUSIC = {"Human_voice", "Speech", "Music", "Musical_instrument", "Singing", "Laughter", "Human_group_actions"}
LICENSES = {
    "http://creativecommons.org/publicdomain/zero/1.0/": ("CC0", 1),
    "http://creativecommons.org/licenses/by/3.0/": ("CC BY 3.0", 1),
    "http://creativecommons.org/licenses/by/4.0/": ("CC BY 4.0", 1),
    "http://creativecommons.org/licenses/by-nc/3.0/": ("CC BY-NC 3.0", 0),
    "http://creativecommons.org/licenses/by-nc/4.0/": ("CC BY-NC 4.0", 0),
    "http://creativecommons.org/licenses/sampling+/1.0/": ("CC Sampling+ 1.0", 0),
}
XC_GROUP = {"birds": "birds", "frogs": "frogs", "grasshoppers": "insects", "bats": "bats"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS clips (
  id TEXT PRIMARY KEY, source TEXT NOT NULL, grp TEXT NOT NULL,
  title TEXT, species TEXT, labels TEXT, description TEXT, tags TEXT, author TEXT,
  license TEXT, license_ok INTEGER NOT NULL DEFAULT 0, url TEXT, path TEXT,
  duration_s REAL, sample_rate INTEGER, best_start_s REAL, quality TEXT, country TEXT,
  bpm REAL, genre TEXT, loop_s REAL, license_url TEXT
);
CREATE VIRTUAL TABLE IF NOT EXISTS clips_fts USING fts5(
  id UNINDEXED, title, species, labels, description, tags, author, grp, source,
  tokenize='unicode61 remove_diacritics 2'
);
CREATE INDEX IF NOT EXISTS clips_grp ON clips(grp, license_ok);
"""
MUSIC_COLUMNS = {"bpm": "REAL", "genre": "TEXT", "loop_s": "REAL", "license_url": "TEXT"}


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def connect(lib: Path, name: str = "library.sqlite") -> sqlite3.Connection:
    # timeout: the crawl and the FSD50K build may write at the same time, and
    # the hub updates best_start on first play; wait for the lock instead of
    # dying with "database is locked" (which ended the first crawl, 2026-09-22).
    db = sqlite3.connect(lib / name, timeout=300)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA busy_timeout=300000")
    db.executescript(SCHEMA)
    have = {r[1] for r in db.execute("PRAGMA table_info(clips)")}
    for col, kind in MUSIC_COLUMNS.items():          # an index built before the music sources: add the columns
        if col not in have:
            db.execute(f"ALTER TABLE clips ADD COLUMN {col} {kind}")
    db.execute("CREATE INDEX IF NOT EXISTS clips_src_bpm ON clips(source, bpm)")
    db.commit()
    return db


def upsert(db, rows):
    rows = [{**{c: None for c in MUSIC_COLUMNS}, **r} for r in rows]
    # clips_fts.id is UNINDEXED, so "DELETE FROM clips_fts WHERE id = ?" scans the whole table: only do it for ids
    # that are already in the index (new rows have nothing to delete). 5,183 new rows went from >6 min to seconds.
    known = set()
    ids_all = [r["id"] for r in rows]
    for i in range(0, len(ids_all), 500):
        chunk = ids_all[i: i + 500]
        known |= {x[0] for x in db.execute(f"SELECT id FROM clips WHERE id IN ({','.join('?' * len(chunk))})", chunk)}
    db.executemany("""INSERT OR REPLACE INTO clips
        (id, source, grp, title, species, labels, description, tags, author, license, license_ok, url, path,
         duration_s, sample_rate, best_start_s, quality, country, bpm, genre, loop_s, license_url)
        VALUES (:id, :source, :grp, :title, :species, :labels, :description, :tags, :author, :license, :license_ok,
                :url, :path, :duration_s, :sample_rate, :best_start_s, :quality, :country, :bpm, :genre, :loop_s,
                :license_url)""", rows)
    if known:
        db.executemany("DELETE FROM clips_fts WHERE id = ?", [(i,) for i in known])
    db.executemany("""INSERT INTO clips_fts (id, title, species, labels, description, tags, author, grp, source)
        VALUES (:id, :title, :species, :labels, :description, :tags, :author, :grp, :source)""", rows)


def loudest_start(path: Path, seconds=CLIP_S) -> tuple[float, float, int]:
    """(best_start_s, duration_s, sample_rate) reading the file once."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    dur = len(data) / sr
    n = int(seconds * sr)
    if len(data) <= n:
        return 0.0, dur, sr
    mono = data.mean(axis=1).astype(np.float64)
    csum = np.concatenate([[0.0], np.cumsum(mono * mono)])
    hop = sr // 2
    starts = np.arange(0, len(mono) - n + 1, hop)
    energy = csum[starts + n] - csum[starts]
    return float(starts[int(energy.argmax())] / sr), dur, sr


# ---------------------------------------------------------------- FSD50K

def fsd_group(labels):
    leaves = [l for l in labels if l not in FSD_ANIMAL_PARENTS]
    hits = {g for g, ls in FSD_GROUPS.items() for l in leaves if l in ls}
    if len(hits) == 1 and leaves and leaves[0] in FSD_GROUPS[next(iter(hits))]:
        return next(iter(hits))
    if hits or any(l in FSD_ANIMAL_PARENTS for l in labels):
        return "animal-mixed"
    return "other"


def build_fsd50k(lib: Path, workers: int):
    root = lib / "fsd50k"
    gt = root / "FSD50K.ground_truth"
    md = root / "FSD50K.metadata"
    meta = json.loads((md / "eval_clips_info_FSD50K.json").read_text())
    meta.update(json.loads((md / "dev_clips_info_FSD50K.json").read_text()))
    rows = []
    for split in ("eval", "dev"):
        for r in csv.DictReader(open(gt / f"{split}.csv", encoding="utf-8")):
            p = root / f"FSD50K.{split}_audio" / f"{r['fname']}.wav"
            if not p.exists():
                continue
            m = meta.get(r["fname"], {})
            labels = r["labels"].split(",")
            lic, ok = LICENSES.get(m.get("license", ""), (m.get("license", "unknown"), 0))
            tags = m.get("tags", "")
            if isinstance(tags, list):
                tags = " ".join(tags)
            rows.append({
                "id": f"fsd:{r['fname']}", "source": "fsd50k", "grp": fsd_group(labels),
                "title": re.sub(r"\.(wav|aiff?|flac|mp3|ogg|m4a)$", "", m.get("title", r["fname"]), flags=re.I).strip(),
                "species": "", "labels": " ".join(l.replace("_", " ") for l in labels),
                "description": (m.get("description") or "")[:1000], "tags": str(tags)[:500],
                "author": m.get("uploader", ""), "license": lic, "license_ok": ok,
                "url": f"https://freesound.org/s/{r['fname']}/", "path": str(p),
                "duration_s": None, "sample_rate": None, "best_start_s": None,
                "quality": "", "country": "",
                "_human": int(any(l in FSD_HUMAN_OR_MUSIC for l in labels)),
            })
    log(f"fsd50k: {len(rows)} files present; analysing audio with {workers} workers …")
    t0 = time.time()

    def analyse(row):
        try:
            bs, dur, sr = loudest_start(Path(row["path"]))
            row.update(best_start_s=round(bs, 2), duration_s=round(dur, 2), sample_rate=sr)
        except Exception as e:  # noqa: BLE001
            row.update(description=(row["description"] + f" [unreadable: {e}]")[:1000])
        return row

    with ThreadPoolExecutor(workers) as ex:
        for i, row in enumerate(ex.map(analyse, rows), 1):
            if row.pop("_human", 0):
                row["grp"] = "human-or-music" if row["grp"] == "other" else row["grp"]
            if i % 2000 == 0:
                log(f"  {i}/{len(rows)}  {time.time() - t0:.0f}s")
    db = connect(lib)
    with db:
        upsert(db, rows)
    log(f"fsd50k: indexed {len(rows)} in {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- xeno-canto

def xc_license(lic):
    lic = (lic or "").lower()
    m = re.search(r"/(\d\.\d)/", lic)
    v = m.group(1) if m else ""
    if "zero" in lic or "publicdomain" in lic:
        return "CC0", 1
    if "/by-sa/" in lic:
        return f"CC BY-SA {v}".strip(), 1
    if "/by/" in lic:
        return f"CC BY {v}".strip(), 1
    kind = re.search(r"licenses/([a-z-]+)/", lic)
    return f"CC {kind.group(1).upper()} {v}".strip() if kind else (lic or "unknown"), 0


def xc_length_s(s):
    try:
        parts = [int(x) for x in str(s).split(":")]
        return float(sum(p * 60 ** i for i, p in enumerate(reversed(parts))))
    except ValueError:
        return None


def xc_row(rec):
    lic, ok = xc_license(rec.get("lic"))
    name = (rec.get("en") or "").strip() or f"{rec.get('gen', '')} {rec.get('sp', '')}".strip()
    sci = f"{rec.get('gen', '')} {rec.get('sp', '')} {rec.get('ssp', '')}".strip()
    dl = rec.get("file") or ""
    if dl.startswith("//"):
        dl = "https:" + dl
    return {
        "id": f"xc:{rec['id']}", "source": "xenocanto", "grp": XC_GROUP.get(rec.get("grp", ""), rec.get("grp") or "other"),
        "title": f"{name} — {rec.get('type') or 'call'}".strip(" —"), "species": f"{name} {sci}".strip(),
        "labels": " ".join(filter(None, [rec.get("grp", ""), rec.get("type", ""), rec.get("sex", ""), rec.get("stage", "")])),
        "description": (rec.get("rmk") or "")[:1000], "tags": " ".join(filter(None, [rec.get("cnt", ""), rec.get("loc", "")]))[:500],
        "author": rec.get("rec", ""), "license": lic, "license_ok": ok,
        "url": rec.get("url") or f"https://xeno-canto.org/{rec['id']}", "path": dl,
        "duration_s": xc_length_s(rec.get("length")), "sample_rate": int(rec["smp"]) if str(rec.get("smp", "")).isdigit() else None,
        "best_start_s": None, "quality": rec.get("q", ""), "country": rec.get("cnt", ""),
    }


def crawl_xenocanto(lib: Path, key: str, groups, min_len=10, max_len=60, quality="A", max_pages=None, delay=1.0,
                    start_page=1):
    out = lib / "xenocanto"
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "meta.jsonl"
    seen = set()
    if meta_path.exists():
        for line in meta_path.open():
            try:
                seen.add(json.loads(line)["id"])
            except (ValueError, KeyError):
                pass
    db = connect(lib)
    total_new = 0
    with meta_path.open("a") as f:
        for gi, grp in enumerate(groups):
            query = f'grp:"{grp}" q:{quality} len:{min_len}-{max_len}'
            page, pages = (start_page if gi == 0 else 1), 10**9   # --start-page resumes the FIRST group listed
            while page <= pages and (max_pages is None or page <= max_pages):
                url = "https://xeno-canto.org/api/3/recordings?" + urllib.parse.urlencode({"query": query, "key": key, "page": page})
                for attempt in range(4):
                    try:
                        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "flowedit-hub-library/1.0"}), timeout=60) as r:
                            data = json.load(r)
                        break
                    except Exception as e:  # noqa: BLE001
                        log(f"  {grp} p{page}: {e}; retry in {10 * (attempt + 1)}s")
                        time.sleep(10 * (attempt + 1))
                else:
                    log(f"  {grp}: giving up at page {page}")
                    break
                pages = int(data.get("numPages", 1))
                recs = data.get("recordings", [])
                rows = []
                for rec in recs:
                    if rec["id"] in seen:
                        continue
                    seen.add(rec["id"])
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    rows.append(xc_row(rec))
                if rows:
                    with db:
                        upsert(db, rows)
                total_new += len(rows)
                log(f"  {grp}: page {page}/{pages}, {len(recs)} records, {len(rows)} new  (total new {total_new})")
                page += 1
                time.sleep(delay)
    log(f"xeno-canto: {total_new} new records")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--library", default="/srv/library")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fsd50k"); f.add_argument("--workers", type=int, default=4)
    x = sub.add_parser("xenocanto")
    x.add_argument("--key-file", default="/etc/flowedit-hub.env", help="file containing XENOCANTO_KEY=… or the bare key")
    x.add_argument("--groups", default="birds,frogs,grasshoppers,bats")
    x.add_argument("--max-pages", type=int, default=None)
    x.add_argument("--delay", type=float, default=1.0)
    x.add_argument("--start-page", type=int, default=1, help="resume the first listed group at this page")
    rw = sub.add_parser("rows", help="upsert prepared library rows (JSON lines) from the music ingesters")
    rw.add_argument("files", nargs="+")
    sub.add_parser("stats")
    ap.add_argument("--db", default="library.sqlite", help="index file under --library (build a new one beside the live one)")
    args = ap.parse_args()
    lib = Path(args.library)
    if args.cmd == "fsd50k":
        build_fsd50k(lib, args.workers)
    elif args.cmd == "rows":
        db = connect(lib, args.db)
        for fn in args.files:
            rows = [json.loads(l) for l in open(fn, encoding="utf-8") if l.strip()]
            for i in range(0, len(rows), 2000):
                with db:
                    upsert(db, rows[i: i + 2000])
            log(f"{fn}: {len(rows)} rows")
    elif args.cmd == "xenocanto":
        text = Path(args.key_file).read_text()
        m = re.search(r"XENOCANTO_KEY=(\S+)", text)
        key = m.group(1) if m else text.strip()
        crawl_xenocanto(lib, key, [g.strip() for g in args.groups.split(",") if g.strip()],
                        max_pages=args.max_pages, delay=args.delay, start_page=args.start_page)
    db = connect(lib, args.db)
    for src, grp, ok, n in db.execute("SELECT source, grp, license_ok, COUNT(*) FROM clips GROUP BY 1,2,3 ORDER BY 1,2,3"):
        log(f"{src:10} {grp:16} {'permissive' if ok else 'restricted':10} {n}")


if __name__ == "__main__":
    main()
