#!/usr/bin/env python3
"""Pull Stability's own example captions out of the vendored reprompter
(stable_audio_3/interface/reprompt.py) into sa3_examples.json for the omni
server's few-shot prompts. BPM and Length clauses are dropped: FlowEdit's
output length is fixed by the input, and tempo tags are for music generation.

    python3 omni/extract_examples.py     # rewrites omni/sa3_examples.json
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "stable_audio_3" / "interface" / "reprompt.py"
src = SRC.read_text()
block = src[src.index("SYSTEM_PROMPTS = {"):]
block = block[:block.index("\n}\n") + 3]
ns = {}
exec(block, ns)   # a dict literal of strings; no imports run
prompts = ns["SYSTEM_PROMPTS"]


def examples(key):
    out = []
    text = prompts[key]
    if "Examples:" in text:                      # skip the checklist bullets above the examples
        text = text[text.rindex("Examples:"):]
    for m in re.finditer(r"^- (.+)$", text, re.M):
        s = m.group(1).strip()
        s = re.sub(r"\s*\bBPM:?\s*\d+\.?", "", s)
        s = re.sub(r"\s*\b\d+\s*BPM\b\.?", "", s)
        s = re.sub(r"\s*Length:\s*\d+\s*seconds?\.?", "", s)
        s = re.sub(r"\s{2,}", " ", s).strip().rstrip(".").strip()
        if len(s.split()) >= 5:
            out.append(s)
    return out


data = {"music": examples("Music"), "instrument": examples("Instrument"), "sfx": examples("SFX"),
        "one_shot": examples("One-shot")}
(HERE / "sa3_examples.json").write_text(json.dumps(data, indent=1, ensure_ascii=False))
for k, v in data.items():
    print(f"{k:10} {len(v):3} examples   e.g. {v[0][:90]!r}")
