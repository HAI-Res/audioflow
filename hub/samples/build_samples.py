#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["soundfile>=0.13", "numpy>=1.26"]
# ///
"""Build hub/web/samples/: ~10 s bioacoustic clips people can try in the web
app without recording, plus manifest.json with the credit each licence needs.

Sources (only permissive licences: CC0, CC-BY, CC-BY-SA; never -ND, since a
morph is a derivative; -NC is skipped too so nothing has to be policed):

  FSD50K  Freesound clips with AudioSet labels. Metadata is 7 MB from Zenodo;
          each chosen clip is fetched on its own from the Hugging Face mirror
          (Fhrozen/FSD50k), so no 24 GB download.
  xeno-canto  birds, frogs, grasshoppers, bats — API v3, needs a free key in
          ~/.config/flowedit/xenocanto_key (https://xeno-canto.org/account).

Each recording is cut to its loudest 10 s window, given 20 ms fades, peak-
normalised to -1 dBFS and written as 16-bit stereo WAV at its native rate.

    uv run hub/samples/build_samples.py                 # FSD50K (+ xeno-canto if the key exists)
    uv run hub/samples/build_samples.py --per-group 8   # smaller pool
    uv run hub/samples/build_samples.py --no-xc         # FSD50K only

WAVs are
gitignored; manifest.json is not, so the credits travel with the repo.
"""

import argparse
import csv
import io
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "web" / "samples"
CACHE = HERE / ".cache"
CLIP_S = 10.0
FADE_S = 0.02

ZENODO = "https://zenodo.org/records/4060432/files/{}?download=1"
HF_CLIP = "https://huggingface.co/datasets/Fhrozen/FSD50k/resolve/main/clips/{split}/{fname}.wav"
MIN_BYTES = 600_000   # < ~7 s of 16-bit mono 44.1 kHz: not worth downloading

# FSD50K label -> our group. Leaf labels only; the parents (Animal, Wild_animals…)
# are too vague to name a sound.
FSD_GROUPS = {
    "birds":   ["Bird_vocalization_and_bird_call_and_bird_song", "Chirp_and_tweet", "Crow", "Gull_and_seagull",
                "Chicken_and_rooster", "Fowl"],
    "insects": ["Insect", "Cricket"],
    "frogs":   ["Frog"],
    "mammals": ["Dog", "Bark", "Cat", "Meow", "Purr", "Growling",
                "Livestock_and_farm_animals_and_working_animals", "Domestic_animals_and_pets"],
}
FSD_EXCLUDE = {"Human_voice", "Speech", "Music", "Musical_instrument", "Singing", "Laughter", "Human_group_actions",
               "Vehicle", "Engine", "Rain", "Wind", "Water", "Crowd", "Domestic_sounds_and_home_sounds",
               "Hiss", "Mechanisms", "Tools", "Explosion", "Fireworks", "Walk_and_footsteps", "Chewing_and_mastication"}
# FSD50K labels are crowd-sourced and sometimes wrong; a title that says what
# the sound really is overrides the label.
TITLE_BLACKLIST = ("clock", "branch", "chopping", "axe", "wings", "stove", "walkway", "bridge", "chime", "fire", "gurgle")
OK_LICENSES = {
    "http://creativecommons.org/publicdomain/zero/1.0/": "CC0",
    "http://creativecommons.org/licenses/by/3.0/": "CC BY 3.0",
    "http://creativecommons.org/licenses/by/4.0/": "CC BY 4.0",
}

XC_QUERIES = {   # group -> xeno-canto v3 query (quality A, 10–60 s)
    "birds": 'grp:"birds" q:A len:10-60',
    "frogs": 'grp:"frogs" q:A len:10-60',
    "insects": 'grp:"grasshoppers" q:A len:10-60',
    "bats": 'grp:"bats" q:A len:10-60',
}


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def fetch(url, dest, timeout=120):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "flowedit-hub-samples/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(dest, "wb") as f:
        f.write(r.read())
    return dest


def content_length(url, timeout=30):
    """Size of a remote file from a HEAD request (follows the CDN redirect); 0 if unknown."""
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "flowedit-hub-samples/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return int(r.headers.get("Content-Length") or r.headers.get("X-Linked-Size") or 0)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return 0
        raise


def loudest_window(x, sr, seconds=CLIP_S):
    """Start sample of the highest-RMS window of `seconds`, hop 0.5 s."""
    n = int(seconds * sr)
    if len(x) <= n:
        return 0
    mono = x.mean(axis=1) if x.ndim == 2 else x
    hop = sr // 2
    best, best_i = -1.0, 0
    csum = np.concatenate([[0.0], np.cumsum(mono.astype(np.float64) ** 2)])
    for i in range(0, len(mono) - n + 1, hop):
        e = csum[i + n] - csum[i]
        if e > best:
            best, best_i = e, i
    return best_i


def prepare(raw_bytes):
    """Decode, cut to the loudest 10 s, fade, normalise, stereo. Returns (int16 array, sr) or None."""
    data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
    if len(data) < int(8 * sr):
        return None
    i = loudest_window(data, sr)
    clip = data[i:i + int(CLIP_S * sr)]
    if clip.shape[1] == 1:
        clip = np.repeat(clip, 2, axis=1)
    elif clip.shape[1] > 2:
        clip = clip[:, :2]
    f = int(FADE_S * sr)
    ramp = np.linspace(0, 1, f, dtype=np.float32)[:, None]
    clip = clip.copy()
    clip[:f] *= ramp
    clip[-f:] *= ramp[::-1]
    peak = float(np.abs(clip).max()) or 1.0
    clip *= (10 ** (-1 / 20)) / peak
    return (np.clip(clip, -1, 1) * 32767).astype(np.int16), sr


def slug(s, n=40):
    s = re.sub(r"[^A-Za-z0-9]+", "-", s).strip("-").lower()
    return s[:n].rstrip("-") or "clip"


def build_fsd50k(per_group, taken):
    gt_zip = fetch(ZENODO.format("FSD50K.ground_truth.zip"), CACHE / "FSD50K.ground_truth.zip")
    md_zip = fetch(ZENODO.format("FSD50K.metadata.zip"), CACHE / "FSD50K.metadata.zip")
    with zipfile.ZipFile(gt_zip) as z:
        rows = []
        for split in ("eval", "dev"):   # eval first: cleaner labels
            for r in csv.DictReader(io.TextIOWrapper(z.open(f"FSD50K.ground_truth/{split}.csv"), encoding="utf-8")):
                r["split"] = split
                rows.append(r)
    with zipfile.ZipFile(md_zip) as z:
        meta = json.load(z.open("FSD50K.metadata/eval_clips_info_FSD50K.json"))
        meta.update(json.load(z.open("FSD50K.metadata/dev_clips_info_FSD50K.json")))

    out = []
    all_leaves = {l: g for g, ls in FSD_GROUPS.items() for l in ls}
    used = set()
    for group, leaves in FSD_GROUPS.items():
        want, got = per_group, 0
        for r in rows:
            if got >= want:
                break
            labels = r["labels"].split(",")
            # FSD50K lists leaf labels first, ancestors after. Take a clip only
            # when its first label is this group's, nothing in it belongs to
            # another group (a dog with birds behind it is neither), and
            # nothing is on the exclusion list.
            if labels[0] not in leaves or r["fname"] in used:
                continue
            if any(l in FSD_EXCLUDE for l in labels) or any(all_leaves.get(l, group) != group for l in labels):
                continue
            m = meta.get(r["fname"])
            if not m or m["license"] not in OK_LICENSES:
                continue
            if any(k in m["title"].lower() for k in TITLE_BLACKLIST):
                continue
            fname = r["fname"]
            url = HF_CLIP.format(split=r["split"], fname=fname)
            try:
                if content_length(url) < MIN_BYTES:
                    continue
                raw = fetch(url, CACHE / "fsd50k" / f"{fname}.wav").read_bytes()
                prepared = prepare(raw)
            except Exception as e:  # noqa: BLE001 — one bad clip must not stop the build
                log(f"  skip {fname}: {e}")
                continue
            if prepared is None:
                continue
            pcm, sr = prepared
            title = re.sub(r"\.(wav|aiff?|flac|mp3|ogg)$", "", m["title"], flags=re.I).strip() or f"Freesound {fname}"
            file = f"fsd_{group}_{slug(title)}_{fname}.wav"
            sf.write(OUT / file, pcm, sr, subtype="PCM_16")
            leaf = [l for l in labels if l in leaves]
            nice = [l.split("_and_")[0].replace("_", " ").lower() for l in leaf]
            out.append({
                "file": file, "group": group, "title": title[:60], "seconds": CLIP_S, "sample_rate": sr,
                "labels": [l.replace("_", " ") for l in labels],
                "src_prompt": "a field recording of " + ", ".join(dict.fromkeys(nice)),
                "author": m["uploader"], "license": OK_LICENSES[m["license"]],
                "url": f"https://freesound.org/s/{fname}/", "source": "FSD50K",
            })
            got += 1
            used.add(fname)
            taken.add(file)
            log(f"  fsd50k {group:8} {got:2}/{want}  {title[:50]!r}  {OK_LICENSES[m['license']]}")
    return out


def xc_license_ok(lic):
    lic = (lic or "").lower()
    if "-nd" in lic or "-nc" in lic:
        return None
    if "/by-sa/" in lic:
        return "CC BY-SA " + (re.search(r"/(\d\.\d)/", lic) or [None, ""])[1]
    if "/by/" in lic:
        return "CC BY " + (re.search(r"/(\d\.\d)/", lic) or [None, ""])[1]
    if "zero" in lic or "publicdomain" in lic:
        return "CC0"
    return None


def build_xenocanto(per_group, key, taken):
    out = []
    for group, query in XC_QUERIES.items():
        got, page = 0, 1
        while got < per_group and page <= 5:
            url = "https://xeno-canto.org/api/3/recordings?" + urllib.parse.urlencode({"query": query, "key": key, "page": page})
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "flowedit-hub-samples/1.0"}), timeout=60) as r:
                    data = json.load(r)
            except Exception as e:  # noqa: BLE001
                log(f"  xeno-canto {group}: query failed: {e}")
                break
            recs = data.get("recordings", [])
            if not recs:
                break
            for rec in recs:
                if got >= per_group:
                    break
                lic = xc_license_ok(rec.get("lic"))
                if not lic:
                    continue
                dl = rec.get("file") or ""
                if dl.startswith("//"):
                    dl = "https:" + dl
                if not dl:
                    continue
                try:
                    raw = fetch(dl, CACHE / "xc" / f"{rec['id']}.mp3").read_bytes()
                    prepared = prepare(raw)
                except Exception as e:  # noqa: BLE001
                    log(f"  skip XC{rec.get('id')}: {e}")
                    continue
                if prepared is None:
                    continue
                pcm, sr = prepared
                name = f"{rec.get('en', '')}".strip() or f"{rec.get('gen', '')} {rec.get('sp', '')}".strip()
                title = f"{name} ({rec.get('type', '') or 'call'})".strip()
                file = f"xc_{group}_{slug(name)}_{rec['id']}.wav"
                sf.write(OUT / file, pcm, sr, subtype="PCM_16")
                out.append({
                    "file": file, "group": group, "title": title[:60], "seconds": CLIP_S, "sample_rate": sr,
                    "labels": [name, rec.get("type", ""), rec.get("cnt", "")],
                    "src_prompt": f"a field recording of a {name.lower()} {rec.get('type', 'calling')}".strip(),
                    "author": rec.get("rec", "unknown recordist"), "license": lic,
                    "url": f"https://xeno-canto.org/{rec['id']}", "source": "xeno-canto",
                })
                got += 1
                taken.add(file)
                log(f"  xeno-canto {group:8} {got:2}/{per_group}  {title[:50]!r}  {lic}")
                time.sleep(0.3)   # be polite to their server
            page += 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--per-group", type=int, default=12, help="clips per group per source (default 12)")
    ap.add_argument("--no-xc", action="store_true", help="skip xeno-canto even if a key exists")
    ap.add_argument("--xc-key-file", default=str(Path("~/.config/flowedit/xenocanto_key").expanduser()))
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    taken = set()
    clips = []
    log("FSD50K …")
    clips += build_fsd50k(args.per_group, taken)
    key = Path(args.xc_key_file)
    if not args.no_xc and key.is_file() and key.read_text().strip():
        log("xeno-canto …")
        clips += build_xenocanto(args.per_group, key.read_text().strip(), taken)
    elif not args.no_xc:
        log(f"xeno-canto skipped: no key at {key} (https://xeno-canto.org/account)")

    # drop WAVs no longer in the manifest
    for old in OUT.glob("*.wav"):
        if old.name not in taken:
            old.unlink()
    manifest = {"built": time.strftime("%Y-%m-%d"), "clip_seconds": CLIP_S,
                "note": "Every clip is CC0, CC BY or CC BY-SA; show the credit. Cut to the loudest 10 s, -1 dBFS.",
                "clips": sorted(clips, key=lambda c: (c["group"], c["title"].lower()))}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    total = sum((OUT / c["file"]).stat().st_size for c in clips) / 2**20
    log(f"{len(clips)} clips, {total:.0f} MB -> {OUT}")


if __name__ == "__main__":
    main()
