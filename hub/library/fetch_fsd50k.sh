#!/bin/bash
# Fetch and unpack all of FSD50K onto the library volume. Run ON THE VM:
#
#   nohup bash /opt/flowedit-hub/library/fetch_fsd50k.sh > /srv/library/fsd50k/fetch.log 2>&1 &
#
# ~30 GB from Zenodo as split zips (dev: .zip + .z01–.z05, eval: .zip + .z01),
# merged with `zip -s 0` and unzipped; the archives are deleted after a good
# unzip. Result: /srv/library/fsd50k/{FSD50K.dev_audio,FSD50K.eval_audio,
# FSD50K.ground_truth,FSD50K.metadata}/ . Idempotent: finished parts are skipped.
set -euo pipefail
ROOT="${1:-/srv/library/fsd50k}"
BASE="https://zenodo.org/records/4060432/files"
mkdir -p "$ROOT" && cd "$ROOT"
echo "== $(date) start in $ROOT"

get() { # file
  if [ -s "$1" ]; then echo "have $1"; else
    echo "fetching $1"; curl -fSL --retry 5 --retry-delay 20 -o "$1.part" "$BASE/$1?download=1" && mv "$1.part" "$1"; fi
}

for small in FSD50K.ground_truth.zip FSD50K.metadata.zip FSD50K.doc.zip; do
  get "$small"; unzip -qo "$small"
done

unpack_split() { # name parts...
  local name="$1"; shift
  if [ -d "$name" ] && [ "$(ls "$name" | wc -l)" -gt 1000 ]; then echo "have $name/"; return; fi
  for p in "$@"; do get "$p"; done
  echo "merging $name"; rm -f "$name.merged.zip"
  zip -q -s 0 "$name.zip" --out "$name.merged.zip"
  echo "unzipping $name"; unzip -q "$name.merged.zip"
  [ -d "$name" ] && rm -f "$name.merged.zip" "$@"
  echo "done $name: $(ls "$name" | wc -l) files"
}
unpack_split FSD50K.eval_audio FSD50K.eval_audio.zip FSD50K.eval_audio.z01
unpack_split FSD50K.dev_audio  FSD50K.dev_audio.zip FSD50K.dev_audio.z01 FSD50K.dev_audio.z02 FSD50K.dev_audio.z03 FSD50K.dev_audio.z04 FSD50K.dev_audio.z05

du -sh "$ROOT"
echo "== $(date) FSD50K complete"
