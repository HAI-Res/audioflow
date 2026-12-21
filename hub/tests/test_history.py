"""Morph history: a personal token's render is spooled, ingested to FLAC +
peaks, searchable, private to its owner, downloadable as a zip, deletable."""

import asyncio
import base64
import io
import json
import sys
import wave
import zipfile
from pathlib import Path

import httpx
import numpy as np
import pytest

pytestmark = pytest.mark.anyio

HUB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HUB))

from history import Store, fts_query, peaks_at, peaks_of  # noqa: E402
from server import Settings, create_app  # noqa: E402

WORKER = "worker-token"


def tone_b64(seconds=0.5, sr=8000, amp=0.5):
    n = int(seconds * sr)
    x = (amp * 32767 * np.sin(np.arange(n) * 2 * np.pi * 440 / sr)).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(np.repeat(x, 2).tobytes())
    return base64.b64encode(buf.getvalue()).decode()


def result(seed=7):
    a = tone_b64()
    return {"intermediates": [{"label": "t=0.3", "audio_b64": a}, {"label": "t=0.9", "audio_b64": a}],
            "final": {"label": "Final", "audio_b64": a}, "seed": seed}


def H(token, **kw):
    return {"Authorization": f"Bearer {token}", **kw}


@pytest.fixture
async def env(tmp_path):
    store = Store(tmp_path / "history")
    store.ensure()
    alice, bob = store.add_user("Alice"), store.add_user("Bob")
    app = create_app(Settings(client_tokens={"class-token": "class"}, worker_token=WORKER,
                              log_path=tmp_path / "jobs.jsonl", history_dir=tmp_path / "history"))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://hub", timeout=30) as c:
            yield c, store, alice, bob


async def render(c, token, tar="a harmonium drone", parent=None, model="medium+harmonium-v2"):
    h = H(token)
    if parent:
        h["X-FlowEdit-Parent"] = parent
    t = asyncio.create_task(c.post("/generate", headers=h, json={
        "src_prompt": "a person breathing", "tar_prompt": tar, "audio_b64": tone_b64(1.0),
        "tar_lfe_cfg_scale": 5, "num_intermediates": 2}))
    r = await c.get("/worker/next", params={"worker": "w1", "wait": 5}, headers=H(WORKER))
    job = r.headers["X-FlowEdit-Job"]
    await c.post(f"/worker/result/{job}", params={"status": 200, "worker": "w1", "model": model},
                 json=result(), headers=H(WORKER))
    resp = await t
    assert resp.status_code == 200
    return job


async def test_personal_render_is_kept_private_and_searchable(env):
    c, store, alice, bob = env
    j1 = await render(c, alice, "an elephant trumpeting")
    j2 = await render(c, alice, "a harmonium drone (A3, 220 Hz)", parent=f"{j1}:3")
    await render(c, bob, "an elephant in the rain")
    assert len(store.pending()) == 3
    for p in store.pending():
        store.ingest_one(p)
    assert store.pending() == []

    me = (await c.get("/me", headers=H(alice))).json()
    assert me == {"personal": True, "name": "Alice", "morphs": 2}
    assert (await c.get("/me", headers=H("class-token"))).json() == {"personal": False}

    r = (await c.get("/history", headers=H(alice))).json()
    assert r["total"] == 2 and [m["id"] for m in r["results"]] == [j2, j1]
    m2 = r["results"][0]
    assert m2["parent_id"] == j1 and m2["parent_slot"] == 3 and m2["model"] == "medium+harmonium-v2"
    # input, captures from high t to low, final
    assert [s["label"] for s in m2["slots"]] == ["input", "t=0.9", "t=0.3", "final"]
    assert m2["params"]["tar_lfe_cfg_scale"] == 5 and "audio_b64" not in m2["params"]

    hits = (await c.get("/history", params={"q": "eleph"}, headers=H(alice))).json()
    assert [m["id"] for m in hits["results"]] == [j1]            # Bob's elephant stays Bob's

    # someone else's morph is indistinguishable from a missing one
    assert (await c.get(f"/history/{j1}", headers=H(bob))).status_code == 404
    assert (await c.get(f"/history/{j1}/slot/0", headers=H(bob))).status_code == 404
    assert (await c.get("/history", headers=H("class-token"))).status_code == 401

    f = await c.get(f"/history/{j1}/slot/1", headers=H(alice))
    assert f.status_code == 200 and f.content[:4] == b"fLaC"

    pk = (await c.get(f"/history/{j1}/peaks", params={"bins": 50}, headers=H(alice))).json()
    assert pk["bins"] == 50 and len(pk["slots"]) == 4 and len(pk["slots"][1]) == 100
    assert max(pk["slots"][1]) > 50 and min(pk["slots"][1]) < -50   # a 0.5 amplitude tone, not an average near 0


async def test_star_tag_note_sort_delete(env):
    c, store, alice, _ = env
    a = await render(c, alice, "a gull")
    b = await render(c, alice, "a frog chorus")
    for p in store.pending():
        store.ingest_one(p)
    r = await c.patch(f"/history/{a}", json={"starred": True, "tags": "birds, keep", "notes": "the good one"},
                      headers=H(alice))
    assert r.json()["starred"] and r.json()["tags"] == ["birds", "keep"]
    assert [m["id"] for m in (await c.get("/history", params={"starred": 1}, headers=H(alice))).json()["results"]] == [a]
    assert [m["id"] for m in (await c.get("/history", params={"tag": "keep"}, headers=H(alice))).json()["results"]] == [a]
    assert [m["id"] for m in (await c.get("/history", params={"q": "good"}, headers=H(alice))).json()["results"]] == [a]
    assert [m["id"] for m in (await c.get("/history", params={"sort": "tar"}, headers=H(alice))).json()["results"]] == [b, a]

    assert (await c.delete(f"/history/{a}", headers=H(alice))).json() == {"ok": True}
    assert (await c.get(f"/history/{a}", headers=H(alice))).status_code == 404
    assert not (store.audio / "1" / a).exists()


async def test_zip_download(env):
    c, store, alice, bob = env
    ids = [await render(c, alice, f"take {i}") for i in range(3)]
    for p in store.pending():
        store.ingest_one(p)
    r = await c.post("/history/download", data={"token": alice, "ids": ",".join(ids[:2]), "format": "wav"})
    assert r.status_code == 200 and "attachment" in r.headers["content-disposition"]
    z = zipfile.ZipFile(io.BytesIO(r.content))
    names = z.namelist()
    assert "flowedit-history/manifest.csv" in names
    assert sum(n.endswith(".wav") for n in names) == 8 and sum(n.endswith("params.json") for n in names) == 2

    r = await c.post("/history/download", data={"token": alice, "all": 1, "q": "take"})
    z = zipfile.ZipFile(io.BytesIO(r.content))
    assert sum(n.endswith(".flac") for n in z.namelist()) == 12
    assert (await c.post("/history/download", data={"token": bob, "ids": ids[0]})).status_code == 404


async def test_personal_token_wins_over_env_list(tmp_path):
    store = Store(tmp_path / "h"); store.ensure()
    tok = store.add_user("Alice", "alices-old-token")
    app = create_app(Settings(client_tokens={tok: "alice"}, worker_token=WORKER, log_path=tmp_path / "j.jsonl",
                              history_dir=tmp_path / "h"))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://hub", timeout=30) as c:
            await render(c, tok)
    assert len(store.pending()) == 1


async def test_shared_token_keeps_no_history(env):
    c, store, _, _ = env
    await render(c, "class-token")
    assert store.pending() == []


def test_peaks_keep_transients():
    x = np.zeros((10000, 2), np.int16)
    x[5000, 0] = 32000                        # one click
    p = peaks_of(x)
    assert max(p) > 120 if isinstance(p, list) else np.frombuffer(p, np.int8).max() > 120
    assert max(peaks_at(p, 10)) > 120          # still there after resampling to 10 columns


def test_fts_query_is_sanitised():
    assert fts_query('eleph "OR" -x') == '"eleph"* "OR"* "x"*'
    assert fts_query("   ") == ""


async def test_required_model_gates_render_workers(tmp_path):
    app = create_app(Settings(client_tokens={"t": "class"}, worker_token=WORKER, log_path=tmp_path / "j.jsonl",
                              require_model="stable-audio-3-medium"))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://hub", timeout=30) as c:
            gen = asyncio.create_task(c.post("/generate", headers=H("t"), json={
                "src_prompt": "a", "tar_prompt": "b", "audio_b64": tone_b64(0.2)}))
            await asyncio.sleep(0.1)
            lora = await c.get("/worker/next", params={"worker": "lora", "wait": 0.2, "model": "medium + harmonium"},
                               headers=H(WORKER))
            none = await c.get("/worker/next", params={"worker": "old", "wait": 0.2}, headers=H(WORKER))
            assert lora.status_code == 204 and none.status_code == 204
            ok = await c.get("/worker/next", params={"worker": "base", "wait": 1, "model": "stable-audio-3-medium"},
                             headers=H(WORKER))
            assert ok.status_code == 200
            gen.cancel()


async def test_n_max_jobs_go_only_to_workers_with_the_feature(tmp_path):
    app = create_app(Settings(client_tokens={"t": "class"}, worker_token=WORKER, log_path=tmp_path / "j.jsonl"))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://hub", timeout=30) as c:
            body = {"src_prompt": "a", "tar_prompt": "b", "audio_b64": tone_b64(0.2), "lfe_steps": 20, "n_max": 10}
            # no worker announces n_max yet: refused up front, not silently mis-rendered
            await c.get("/worker/next", params={"worker": "old", "wait": 0}, headers=H(WORKER))
            r = await c.post("/generate", headers=H("t"), json=body)
            assert r.status_code == 503 and "n_max" in r.text
            await c.get("/worker/next", params={"worker": "new", "wait": 0, "features": "n_max"}, headers=H(WORKER))
            gen = asyncio.create_task(c.post("/generate", headers=H("t"), json=body))
            await asyncio.sleep(0.1)
            old = await c.get("/worker/next", params={"worker": "old", "wait": 0.2}, headers=H(WORKER))
            assert old.status_code == 204
            new = await c.get("/worker/next", params={"worker": "new", "wait": 1, "features": "n_max"}, headers=H(WORKER))
            assert new.status_code == 200
            gen.cancel()
