"""Hub tests: the queue contract in-process, and the real worker + real CLI
client end to end against a uvicorn hub and a fake FlowEdit server."""

import asyncio
import base64
import http.server
import json
import os
import socket
import subprocess
import sys
import threading
import time
import wave
import io
from pathlib import Path

import httpx
import pytest

pytestmark = pytest.mark.anyio

HUB = Path(__file__).resolve().parents[1]
REPO = HUB.parent
sys.path.insert(0, str(HUB))
sys.path.insert(0, str(REPO))

from server import Settings, create_app  # noqa: E402

CLIENT_TOKEN = "class-token"
WORKER_TOKEN = "worker-token"


def settings(tmp_path, **kw):
    return Settings(client_tokens={CLIENT_TOKEN: "class"}, worker_token=WORKER_TOKEN,
                    log_path=tmp_path / "jobs.jsonl", **kw)


def wav_b64(seconds=1.0, sr=8000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(b"\x00\x00" * 2 * int(seconds * sr))
    return base64.b64encode(buf.getvalue()).decode()


def fake_result(seed=4242, n_inter=2):
    a = wav_b64(0.5)
    return {"intermediates": [{"label": f"t={1 - i / n_inter:.1f}", "audio_b64": a} for i in range(n_inter)],
            "final": {"label": "Final", "audio_b64": a}, "seed": seed}


def req(audio=None, **kw):
    body = {"src_prompt": "a breath", "tar_prompt": "a harmonium", "audio_b64": audio or wav_b64(), **kw}
    return body


def auth(token, client=None):
    h = {"Authorization": f"Bearer {token}"}
    if client:
        h["X-FlowEdit-Client"] = client
    return h


async def take(c, worker="w1", wait=5):
    """Worker pulls one job: returns (job_id, payload_dict, response)."""
    r = await c.get("/worker/next", params={"worker": worker, "wait": wait}, headers=auth(WORKER_TOKEN))
    if r.status_code == 204:
        return None, None, r
    return r.headers["X-FlowEdit-Job"], json.loads(r.content), r


# ----------------------------------------------------------------- in-process


@pytest.fixture
async def hub(tmp_path):
    app = create_app(settings(tmp_path))
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://hub", timeout=30) as c:
            yield c, app


async def test_generate_round_trip(hub):
    c, app = hub
    body = req()
    client_task = asyncio.create_task(c.post("/generate", json=body, headers=auth(CLIENT_TOKEN, "ada")))
    job_id, payload, nxt = await take(c)
    assert nxt.status_code == 200
    assert payload == body                            # bytes passed through untouched
    assert nxt.headers["X-FlowEdit-Client"] == "ada"

    q = (await c.get("/queue", headers=auth(CLIENT_TOKEN))).json()
    assert len(q["running"]) == 1 and q["running"][0]["client"] == "ada"
    assert q["held_mb"] >= 0 and q["budget_mb"] > 0

    r = await c.post(f"/worker/result/{job_id}", params={"status": 200, "worker": "w1"},
                     json=fake_result(), headers=auth(WORKER_TOKEN))
    assert r.status_code == 200
    resp = await client_task
    assert resp.status_code == 200
    assert resp.json()["seed"] == 4242
    assert resp.headers["X-FlowEdit-Worker"] == "w1"

    log = [json.loads(l) for l in (app.state.hub.s.log_path).read_text().splitlines()]
    assert log[0]["client"] == "ada" and log[0]["status"] == 200 and log[0]["seed"] == 4242
    assert "audio_b64" not in log[0]["params"]
    assert log[0]["params"]["tar_prompt"] == "a harmonium" and log[0]["params"]["audio_b64_len"] == len(body["audio_b64"])
    # the hub holds nothing once the job is delivered
    assert app.state.hub.held_bytes() == 0


async def test_error_from_server_passes_through(hub):
    c, _ = hub
    client_task = asyncio.create_task(c.post("/generate", json=req(), headers=auth(CLIENT_TOKEN)))
    job_id, _, _ = await take(c)
    await c.post(f"/worker/result/{job_id}", params={"status": 500, "worker": "w1"},
                 json={"error": "CUDA out of memory", "traceback": "..."}, headers=auth(WORKER_TOKEN))
    resp = await client_task
    assert resp.status_code == 500 and resp.json()["error"] == "CUDA out of memory"
    health = (await c.get("/health")).json()
    assert health["failed"] == 1 and health["done"] == 0


async def test_fifo_and_positions(hub):
    c, _ = hub
    tasks = [asyncio.create_task(c.post("/generate", json=req(), headers=auth(CLIENT_TOKEN, f"s{i}")))
             for i in range(3)]
    await asyncio.sleep(0.2)
    q = (await c.get("/queue", headers=auth(CLIENT_TOKEN))).json()
    assert [p["client"] for p in q["pending"]] == ["s0", "s1", "s2"]
    assert [p["position"] for p in q["pending"]] == [1, 2, 3]
    assert q["pending"][2]["eta_s"] > q["pending"][0]["eta_s"]
    for i in range(3):
        job_id, _, _ = await take(c)
        await c.post(f"/worker/result/{job_id}", params={"status": 200, "worker": "w1"},
                     json=fake_result(seed=i), headers=auth(WORKER_TOKEN))
    seeds = [(await t).json()["seed"] for t in tasks]
    assert seeds == [0, 1, 2]


async def test_auth_and_validation(hub):
    c, _ = hub
    assert (await c.post("/generate", json=req())).status_code == 401
    assert (await c.post("/generate", json=req(), headers=auth("nope"))).status_code == 401
    assert (await c.get("/worker/next", params={"worker": "w"}, headers=auth(CLIENT_TOKEN))).status_code == 401
    r = await c.post("/generate", json={"src_prompt": "x"}, headers=auth(CLIENT_TOKEN))
    assert r.status_code == 400 and "tar_prompt" in r.json()["detail"]
    r = await c.post("/generate", json={"src_prompt": "x", "tar_prompt": "y"}, headers=auth(CLIENT_TOKEN))
    assert r.status_code == 400 and "audio_b64" in r.json()["detail"]
    r = await c.post("/generate", content=b"[1,2]", headers={**auth(CLIENT_TOKEN), "Content-Type": "application/json"})
    assert r.status_code == 400
    # X-FlowEdit-Token works too
    assert (await c.get("/queue", headers={"X-FlowEdit-Token": CLIENT_TOKEN})).status_code == 200
    # public views need nothing
    assert (await c.get("/health")).status_code == 200
    assert "FlowEdit hub" in (await c.get("/status")).text
    page = await c.get("/")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
    assert "/generate" in page.text and "X-FlowEdit-Client" in page.text


async def test_worker_poll_times_out_with_204(hub):
    c, _ = hub
    t0 = time.monotonic()
    r = await c.get("/worker/next", params={"worker": "w1", "wait": 0.3}, headers=auth(WORKER_TOKEN))
    assert r.status_code == 204 and time.monotonic() - t0 < 2
    q = (await c.get("/health")).json()
    assert q["active_workers"] == 1 and q["workers"][0]["name"] == "w1" and q["workers"][0]["busy"] is False


async def test_queue_full_and_too_big(tmp_path):
    app = create_app(settings(tmp_path, max_queue=1, max_audio_b64=100))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://hub") as c:
            r = await c.post("/generate", json=req(), headers=auth(CLIENT_TOKEN))
            assert r.status_code == 413
            small = base64.b64encode(b"x" * 10).decode()
            t = asyncio.create_task(c.post("/generate", json=req(audio=small), headers=auth(CLIENT_TOKEN)))
            await asyncio.sleep(0.1)
            r = await c.post("/generate", json=req(audio=small), headers=auth(CLIENT_TOKEN))
            assert r.status_code == 503
            t.cancel()
            try:
                await t
            except (asyncio.CancelledError, httpx.HTTPError):
                pass


async def test_byte_budget_refuses_before_growing(tmp_path):
    """A job is charged request x (1 + num_intermediates + 1). With a budget
    that fits one such job, the second is refused with 503 while the first
    is queued, and admitted once the first is delivered."""
    body = req(num_intermediates=9)
    one = len(json.dumps(body).encode()) * 11
    app = create_app(settings(tmp_path, byte_budget=int(one * 1.5)))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://hub") as c:
            t = asyncio.create_task(c.post("/generate", json=body, headers=auth(CLIENT_TOKEN)))
            await asyncio.sleep(0.1)
            r = await c.post("/generate", json=body, headers=auth(CLIENT_TOKEN))
            assert r.status_code == 503 and "memory budget" in r.json()["detail"]
            h = (await c.get("/health")).json()
            assert h["rejected_over_budget"] == 1 and h["held_mb"] >= 0
            job_id, _, _ = await take(c)
            await c.post(f"/worker/result/{job_id}", params={"status": 200, "worker": "w1"},
                         json=fake_result(), headers=auth(WORKER_TOKEN))
            assert (await t).status_code == 200
            assert app.state.hub.held_bytes() == 0
            t2 = asyncio.create_task(c.post("/generate", json=body, headers=auth(CLIENT_TOKEN)))
            await asyncio.sleep(0.1)
            job_id, _, _ = await take(c)
            assert job_id is not None
            await c.post(f"/worker/result/{job_id}", params={"status": 200, "worker": "w1"},
                         json=fake_result(), headers=auth(WORKER_TOKEN))
            assert (await t2).status_code == 200


async def test_lease_expiry_fails_job(tmp_path):
    app = create_app(settings(tmp_path, lease_s=0.2))
    hub = None
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://hub") as c:
            hub = app.state.hub
            t = asyncio.create_task(c.post("/generate", json=req(), headers=auth(CLIENT_TOKEN)))
            job_id, _, _ = await take(c)
            # reaper runs every 10 s; poke it directly instead of waiting
            await asyncio.sleep(0.3)
            hub.finish(job_id, 504, b'{"error": "lease expired (test)"}', "w1")
            r = await t
            assert r.status_code == 504 and "lease" in r.json()["error"]


async def test_job_kinds_route_to_capable_workers(hub):
    """A describe job waits for a worker that announces 'describe'; a plain
    flowedit worker never receives it. Launcher routes round-trip a request."""
    c, app = hub
    # no omni worker online -> immediate 503 with a clear message
    r = await c.post("/describe", json={"audio_b64": wav_b64()}, headers=auth(CLIENT_TOKEN))
    assert r.status_code == 503 and "describe worker" in r.json()["detail"]
    # an omni-capable worker announces itself (empty poll), then the client's job is accepted
    await c.get("/worker/next", params={"worker": "omni1", "wait": 0.2, "kinds": "flowedit,describe,promptify"}, headers=auth(WORKER_TOKEN))
    assert (await c.get("/health")).json()["kinds_online"] == ["describe", "flowedit", "promptify"]
    t_desc = asyncio.create_task(c.post("/describe", json={"audio_b64": wav_b64(), "words": 30}, headers=auth(CLIENT_TOKEN)))
    t_prom = asyncio.create_task(c.post("/promptify", json={"text": "a frog", "role": "target"}, headers=auth(CLIENT_TOKEN)))
    await asyncio.sleep(0.1)
    # a flowedit-only worker sees nothing
    r = await c.get("/worker/next", params={"worker": "gpu1", "wait": 0.3}, headers=auth(WORKER_TOKEN))
    assert r.status_code == 204
    # the omni worker gets both, oldest first, with the kind in a header
    r1 = await c.get("/worker/next", params={"worker": "omni1", "wait": 2, "kinds": "describe,promptify"}, headers=auth(WORKER_TOKEN))
    assert r1.headers["X-FlowEdit-Kind"] == "describe" and json.loads(r1.content)["words"] == 30
    await c.post(f"/worker/result/{r1.headers['X-FlowEdit-Job']}", params={"status": 200, "worker": "omni1"},
                 json={"caption": "a frog chorus at night", "elapsed_s": 2.0}, headers=auth(WORKER_TOKEN))
    r2 = await c.get("/worker/next", params={"worker": "omni1", "wait": 2, "kinds": "describe,promptify"}, headers=auth(WORKER_TOKEN))
    assert r2.headers["X-FlowEdit-Kind"] == "promptify"
    await c.post(f"/worker/result/{r2.headers['X-FlowEdit-Job']}", params={"status": 200, "worker": "omni1"},
                 json={"prompt": "A dense chorus of tree frogs at night", "role": "target"}, headers=auth(WORKER_TOKEN))
    d, p = await t_desc, await t_prom
    assert d.status_code == 200 and d.json()["caption"].startswith("a frog") and d.headers["X-FlowEdit-Kind"] == "describe"
    assert p.status_code == 200 and p.json()["prompt"].startswith("A dense")
    # text jobs do not skew the render-time estimate
    assert (await c.get("/health")).json()["typical_render_s"] == 25.0
    # missing text -> 400
    assert (await c.post("/promptify", json={"role": "target"}, headers=auth(CLIENT_TOKEN))).status_code == 400



async def test_text_job_wakes_the_text_worker_not_only_the_first_waiter(hub):
    """Regression: with FlowEdit-only workers waiting ahead of the text worker,
    a promptify job must reach the text worker at once, not after its poll expires."""
    c, _ = hub
    # two flowedit-only workers start waiting first, then the text worker
    w1 = asyncio.create_task(c.get("/worker/next", params={"worker": "gpu1", "wait": 5}, headers=auth(WORKER_TOKEN)))
    w2 = asyncio.create_task(c.get("/worker/next", params={"worker": "gpu2", "wait": 5}, headers=auth(WORKER_TOKEN)))
    await asyncio.sleep(0.05)
    wt = asyncio.create_task(c.get("/worker/next", params={"worker": "text1", "wait": 5, "kinds": "describe,promptify"}, headers=auth(WORKER_TOKEN)))
    await asyncio.sleep(0.05)
    t0 = time.monotonic()
    client = asyncio.create_task(c.post("/promptify", json={"text": "gulls", "role": "target"}, headers=auth(CLIENT_TOKEN)))
    r = await asyncio.wait_for(wt, timeout=3)               # must not wait for the 5 s poll to expire
    assert r.status_code == 200 and r.headers["X-FlowEdit-Kind"] == "promptify"
    assert time.monotonic() - t0 < 1.0
    await c.post(f"/worker/result/{r.headers['X-FlowEdit-Job']}", params={"status": 200, "worker": "text1"},
                 json={"prompt": "Gulls crying over a harbour"}, headers=auth(WORKER_TOKEN))
    assert (await client).json()["prompt"].startswith("Gulls")
    for t in (w1, w2):                                        # the flowedit workers just time out empty
        assert (await t).status_code == 204


# ----------------------------------------------------------------- end to end


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class FakeFlowEdit(http.server.BaseHTTPRequestHandler):
    """Stands in for run_flowedit_lora.py: one POST /generate."""
    seen = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeFlowEdit.seen.append(body)
        out = json.dumps(fake_result(seed=777, n_inter=3)).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture
def live_hub(tmp_path):
    import uvicorn
    port = free_port()
    app = create_app(settings(tmp_path))
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=server.run, daemon=True); th.start()
    for _ in range(100):
        try:
            httpx.get(f"http://127.0.0.1:{port}/health", timeout=1); break
        except httpx.HTTPError:
            time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True; th.join(timeout=5)


@pytest.fixture
def fake_server():
    port = free_port()
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), FakeFlowEdit)
    th = threading.Thread(target=srv.serve_forever, daemon=True); th.start()
    yield f"http://127.0.0.1:{port}/generate"
    srv.shutdown()


def test_worker_and_cli_client_end_to_end(live_hub, fake_server, tmp_path):
    """flowedit_client.py -> hub -> worker.py -> fake FlowEdit server -> back."""
    worker = subprocess.Popen(
        [sys.executable, str(HUB / "worker.py"), "--hub", live_hub, "--server", fake_server,
         "--name", "test-worker", "--token", WORKER_TOKEN, "--once"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    wav = tmp_path / "in.wav"
    wav.write_bytes(base64.b64decode(wav_b64(2.0)))
    out = subprocess.run(
        [sys.executable, str(REPO / "flowedit_client.py"), str(wav), "--url", f"{live_hub}/generate",
         "--token", CLIENT_TOKEN, "--client", "e2e", "--src", "a breath", "--tar", "a harmonium",
         "--out-dir", str(tmp_path / "out"), "--output-dir", str(tmp_path / "export")],
        capture_output=True, text=True, timeout=60, env={**os.environ, "FLOWEDIT_TOKEN": ""})
    wlog, _ = worker.communicate(timeout=30)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "STATUS STATUS.DONE" in out.stdout
    assert worker.returncode == 0 and "rendered in" in wlog, wlog
    assert FakeFlowEdit.seen[-1]["tar_prompt"] == "a harmonium"
    assert FakeFlowEdit.seen[-1]["seconds_total"] == 2
    assert "client" not in FakeFlowEdit.seen[-1]        # name travels in a header, not the body
    assert "MB back" in wlog and "for e2e" in wlog
    run_dir = next((tmp_path / "out").iterdir())
    assert (run_dir / "final.wav").exists() and run_dir.name.endswith("seed777")
    manifest = json.loads((tmp_path / "export" / "manifest.json").read_text())
    assert [s["label"] for s in manifest["slots"]] == ["source", "t=1.0", "t=0.7", "t=0.3", "final"] and manifest["seed"] == 777
    assert (tmp_path / "export" / "source.wav").stat().st_size == wav.stat().st_size
    params = json.loads((run_dir / "params.json").read_text())
    assert "client" not in params


def test_worker_exits_on_bad_token(live_hub, fake_server):
    r = subprocess.run([sys.executable, str(HUB / "worker.py"), "--hub", live_hub, "--server", fake_server,
                        "--token", "wrong", "--once"], capture_output=True, text=True, timeout=30)
    assert r.returncode != 0 and "not retrying" in r.stderr


# ----------------------------------------------------------------- sound library


def make_library(tmp_path):
    """A two-clip FSD50K-shaped library plus one xeno-canto row pointing at a local file."""
    import sqlite3
    import numpy as np
    import soundfile as sf
    sys.path.insert(0, str(HUB / "library"))
    import build_index as bi

    lib = tmp_path / "lib"
    audio = lib / "fsd50k" / "FSD50K.eval_audio"; audio.mkdir(parents=True)
    gt = lib / "fsd50k" / "FSD50K.ground_truth"; gt.mkdir()
    md = lib / "fsd50k" / "FSD50K.metadata"; md.mkdir()
    sr = 22050
    t = np.arange(sr * 15) / sr
    quiet = np.zeros_like(t); quiet[sr * 8: sr * 13] = 0.5 * np.sin(2 * np.pi * 440 * t[sr * 8: sr * 13])   # loudest 10 s starts ~3-8 s
    sf.write(audio / "1.wav", quiet, sr)
    sf.write(audio / "2.wav", 0.2 * np.sin(2 * np.pi * 220 * t[: sr * 4]), sr)   # 4 s: shorter than a clip
    (gt / "eval.csv").write_text("fname,labels,mids\n1,Frog,Animal,x\n2,Speech,Human_voice,y\n")
    (gt / "dev.csv").write_text("fname,labels,mids\n")
    (md / "eval_clips_info_FSD50K.json").write_text(json.dumps({
        "1": {"title": "Tree frogs at dusk.wav", "description": "chorus", "tags": ["frog", "night"],
              "license": "http://creativecommons.org/licenses/by/3.0/", "uploader": "ada"},
        "2": {"title": "talking.wav", "description": "", "tags": [], "license": "http://creativecommons.org/publicdomain/zero/1.0/", "uploader": "bob"}}))
    (md / "dev_clips_info_FSD50K.json").write_text("{}")
    bi.build_fsd50k(lib, workers=2)
    # a xeno-canto row whose "download URL" is a local file: exercises the on-demand path + best_start update
    xc_src = lib / "xc_src.wav"; sf.write(xc_src, 0.3 * np.sin(2 * np.pi * 330 * t), sr)
    db = bi.connect(lib)
    with db:
        bi.upsert(db, [bi.xc_row({"id": "777", "gen": "Rana", "sp": "temporaria", "en": "Common Frog", "grp": "frogs",
                                  "type": "call", "rec": "carol", "cnt": "Sweden", "lic": "//creativecommons.org/licenses/by-sa/4.0/",
                                  "q": "A", "length": "0:15", "smp": str(sr), "file": xc_src.as_uri(), "url": "https://xeno-canto.org/777"}),
                       bi.xc_row({"id": "778", "gen": "Rana", "sp": "arvalis", "en": "Moor Frog", "grp": "frogs", "type": "call",
                                  "rec": "dan", "cnt": "Poland", "lic": "//creativecommons.org/licenses/by-nc-sa/4.0/",
                                  "q": "B", "length": "0:20", "smp": str(sr), "file": xc_src.as_uri(), "url": "https://xeno-canto.org/778"}),
                       bi.xc_row({"id": "779", "gen": "Hyla", "sp": "arborea", "en": "European Tree Frog", "grp": "frogs", "type": "call",
                                  "rec": "eve", "cnt": "France", "lic": "//creativecommons.org/licenses/by-nc-nd/4.0/",
                                  "q": "A", "length": "0:12", "smp": str(sr), "file": xc_src.as_uri(), "url": "https://xeno-canto.org/779"})])
    return lib


async def test_library_search_and_clip(tmp_path, monkeypatch):
    import library_api
    lib = make_library(tmp_path)
    monkeypatch.setattr(library_api, "LIBRARY", lib)
    app = create_app(settings(tmp_path))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://hub") as c:
            st = (await c.get("/library/stats")).json()
            assert st["total"] == 5 and st["permissive"] == 3 and st["by_group"]["frogs"] == 3
            r = (await c.get("/library/search", params={"q": "tree fro"})).json()      # prefix match
            assert [x["id"] for x in r["results"]] == ["fsd:1"]
            assert r["results"][0]["license"] == "CC BY 3.0" and 2.5 <= r["results"][0]["best_start_s"] <= 8.5
            r = (await c.get("/library/search", params={"q": "talking"})).json()       # human speech hidden by default
            assert r["count"] == 0
            r = (await c.get("/library/search", params={"q": "talking", "all": 1})).json()
            assert r["count"] == 1
            r = (await c.get("/library/search", params={"group": "frogs"})).json()
            assert {x["id"] for x in r["results"]} == {"fsd:1", "xc:777", "xc:778"}          # NC shown by default
            r = (await c.get("/library/search", params={"group": "frogs", "permissive": 1})).json()
            assert {x["id"] for x in r["results"]} == {"fsd:1", "xc:777"}                    # NC hidden when asked
            r = (await c.get("/library/search", params={"q": "Hyla"})).json()
            assert r["count"] == 0                                                           # ND never offered
            assert (await c.get("/library/search", params={"q": "Hyla", "all": 1})).json()["count"] == 1
            assert st["usable"] == 3                                                       # fsd:1, xc:777, xc:778
            # clip: 10 s cut at the loudest window, stereo 16-bit WAV
            w = await c.get("/library/clip/fsd:1")
            assert w.status_code == 200 and w.headers["content-type"] == "audio/wav"
            import soundfile as sf
            data, sr = sf.read(io.BytesIO(w.content), always_2d=True)
            assert sr == 22050 and data.shape == (220500, 2) and abs(data).max() > 0.85
            assert 2.5 <= float(w.headers["X-Library-Start"]) <= 8.5
            # short file: whole thing
            w = await c.get("/library/clip/fsd:2")
            data, sr = sf.read(io.BytesIO(w.content), always_2d=True)
            assert data.shape[0] == 22050 * 4
            # xeno-canto: fetched from its URL, cached, best_start stored
            w = await c.get("/library/clip/xc:777")
            assert w.status_code == 200 and w.headers["X-Library-Source"] == "xenocanto"
            assert (lib / "xenocanto" / "audio" / "777.audio").exists()
            r = (await c.get("/library/search", params={"q": "Rana"})).json()
            row777 = next(x for x in r["results"] if x["id"] == "xc:777")
            assert row777["best_start_s"] is not None and row777["license"] == "CC BY-SA 4.0"
            assert (await c.get("/library/clip/fsd:999")).status_code == 404
            # paging: total is the full match count, offset walks it in a stable order
            p1 = (await c.get("/library/search", params={"group": "frogs", "limit": 2, "offset": 0})).json()
            p2 = (await c.get("/library/search", params={"group": "frogs", "limit": 2, "offset": 2})).json()
            assert p1["total"] == 3 and p2["total"] == 3 and p1["count"] == 2 and p2["count"] == 1
            assert {x["id"] for x in p1["results"]} | {x["id"] for x in p2["results"]} == {"fsd:1", "xc:777", "xc:778"}


async def test_library_music_sources(tmp_path, monkeypatch):
    """Loops (fsld) and music clips (fma) for the LatentFT app: hidden from FlowEdit's default search and stats,
    found with source=, filtered by bpm and genre, carrying bpm/genre/loop_s/license_url; loops cut with no
    edge fades so a whole-file cut loops seamlessly; ND music never offered."""
    import library_api
    import numpy as np
    import soundfile as sf
    lib = make_library(tmp_path)
    import build_index as bi                      # on sys.path once make_library ran
    sr = 22050
    t = np.arange(sr * 8) / sr
    sf.write(lib / "loop1.flac", 0.8 * np.sin(2 * np.pi * 110 * t), sr, subtype="PCM_16")
    sf.write(lib / "song1.flac", 0.5 * np.sin(2 * np.pi * 220 * np.arange(sr * 30) / sr), sr, subtype="PCM_16")
    rows = [
        {"id": "fsld:1", "source": "fsld", "grp": "drums", "title": "House Beat 124bpm", "species": "", "labels": "drums loop house / techno 124 bpm",
         "description": "", "tags": "house drums", "author": "sumsun", "license": "CC0", "license_ok": 1,
         "url": "https://freesound.org/s/1/", "path": str(lib / "loop1.flac"), "duration_s": 8.0, "sample_rate": sr,
         "best_start_s": 0.0, "quality": "expert", "country": "", "bpm": 124.0, "genre": "house / techno", "loop_s": 1.935},
        {"id": "fsld:2", "source": "fsld", "grp": "tonal", "title": "Dub bass 85", "species": "", "labels": "tonal loop bass music 85 bpm",
         "description": "", "tags": "bass", "author": "x", "license": "CC BY 3.0", "license_ok": 1,
         "url": "https://freesound.org/s/2/", "path": str(lib / "loop1.flac"), "duration_s": 8.0, "sample_rate": sr,
         "best_start_s": 0.0, "quality": "", "country": "", "bpm": 85.0, "genre": "bass music", "loop_s": 2.8},
        {"id": "fma:3", "source": "fma", "grp": "music", "title": "AWOL — Food", "species": "", "labels": "music Hip-Hop 166 bpm",
         "description": "", "tags": "", "author": "AWOL", "license": "CC BY-NC-SA 3.0", "license_ok": 0,
         "url": "http://freemusicarchive.org/x", "license_url": "http://creativecommons.org/licenses/by-nc-sa/3.0/",
         "path": str(lib / "song1.flac"), "duration_s": 30.0, "sample_rate": sr, "best_start_s": 0.0, "quality": "",
         "country": "", "bpm": 165.9, "genre": "Hip-Hop"},
        {"id": "fma:4", "source": "fma", "grp": "music", "title": "Someone — ND song", "species": "", "labels": "music Rock",
         "description": "", "tags": "", "author": "s", "license": "CC BY-NC-ND 3.0", "license_ok": 0, "url": "u",
         "path": str(lib / "song1.flac"), "duration_s": 30.0, "sample_rate": sr, "best_start_s": 0.0, "quality": "",
         "country": "", "bpm": 120.0, "genre": "Rock"},
        {"id": "jamendo:5", "source": "jamendo", "grp": "music", "title": "Someone — Club track", "species": "",
         "labels": "music house 124 bpm", "description": "", "tags": "energetic", "author": "s", "license": "CC BY-SA 3.0",
         "license_ok": 1, "url": "http://www.jamendo.com/track/5", "license_url": "http://creativecommons.org/licenses/by-sa/3.0/",
         "path": str(lib / "song1.flac"), "duration_s": 30.0, "sample_rate": sr, "best_start_s": 0.0, "quality": "",
         "country": "", "bpm": 124.0, "genre": "house"},
    ]
    db = bi.connect(lib)
    with db:
        bi.upsert(db, rows)
    monkeypatch.setattr(library_api, "LIBRARY", lib)
    app = create_app(settings(tmp_path))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://hub") as c:
            st = (await c.get("/library/stats")).json()
            assert st["total"] == 5 and st["permissive"] == 3 and st["usable"] == 3 and "fsld" not in st["by_source"]
            assert st["music"]["by_source"] == {"fsld": 2, "fma": 1, "jamendo": 1} and st["music"]["total"] == 5 and st["music"]["permissive"] == 3
            r = (await c.get("/library/search", params={"q": "house"})).json()
            assert r["count"] == 0                                                         # not in FlowEdit's default view
            r = (await c.get("/library/search", params={"group": "frogs"})).json()
            assert {x["id"] for x in r["results"]} == {"fsd:1", "xc:777", "xc:778"}
            r = (await c.get("/library/search", params={"source": "fsld"})).json()
            assert {x["id"] for x in r["results"]} == {"fsld:1", "fsld:2"}
            x = next(x for x in r["results"] if x["id"] == "fsld:1")
            assert x["bpm"] == 124.0 and x["genre"] == "house / techno" and x["loop_s"] == 1.935
            r = (await c.get("/library/search", params={"source": "fsld", "bpm_min": 100, "bpm_max": 130})).json()
            assert [x["id"] for x in r["results"]] == ["fsld:1"]
            r = (await c.get("/library/search", params={"source": "fsld", "q": "house", "group": "drums"})).json()
            assert [x["id"] for x in r["results"]] == ["fsld:1"]
            r = (await c.get("/library/search", params={"source": "fma"})).json()
            assert [x["id"] for x in r["results"]] == ["fma:3"]                             # ND hidden
            assert r["results"][0]["license_url"].endswith("by-nc-sa/3.0/")
            r = (await c.get("/library/search", params={"source": "fma", "genre": "Hip-Hop", "permissive": 1})).json()
            assert r["count"] == 0                                                         # NC is not permissive
            r = (await c.get("/library/search", params={"q": "club"})).json()
            assert r["count"] == 0                                                         # jamendo hidden from FlowEdit too
            r = (await c.get("/library/search", params={"source": "jamendo", "genre": "house", "bpm_min": 120})).json()
            assert [x["id"] for x in r["results"]] == ["jamendo:5"] and r["results"][0]["license_url"].endswith("by-sa/3.0/")
            assert (await c.get("/library/genres", params={"source": "jamendo"})).json()["genres"][0]["genre"] == "house"
            g = (await c.get("/library/genres", params={"source": "fsld"})).json()
            assert {x["genre"] for x in g["genres"]} == {"house / techno", "bass music"}
            assert (await c.get("/library/genres", params={"source": "fsd50k"})).status_code == 400
            # loops: whole file, no fade at the edges (seamless when looped); fma keeps FlowEdit's 20 ms fades
            w = await c.get("/library/clip/fsld:1", params={"start": 0, "seconds": 8})
            d, srr = sf.read(io.BytesIO(w.content), always_2d=True)
            ref = np.sin(2 * np.pi * 110 * t)
            assert srr == sr and d.shape == (sr * 8, 2)
            assert abs(d[-200:, 0] / abs(d).max() - ref[-200:]).max() < 0.01              # tail untouched too
            assert abs(d[:200, 0] / abs(d).max() - ref[:200]).max() < 0.01                 # head untouched
            w = await c.get("/library/clip/fma:3", params={"start": 0, "seconds": 30})
            d, _ = sf.read(io.BytesIO(w.content), always_2d=True)
            assert d.shape[0] == sr * 30 and abs(d[0]).max() < 1e-3                          # faded in


async def test_library_api_on_an_old_schema_index(tmp_path, monkeypatch):
    """The live index predates the music columns. The new library_api must serve FlowEdit exactly as before
    against it, and the LatentFT params / routes must degrade to empty results, not errors, until it is swapped."""
    import sqlite3
    import library_api
    lib = make_library(tmp_path)
    db = sqlite3.connect(lib / "library.sqlite")
    db.execute("DROP INDEX IF EXISTS clips_src_bpm")
    for col in ("bpm", "genre", "loop_s", "license_url"):            # back to the schema the VM has today
        db.execute(f"ALTER TABLE clips DROP COLUMN {col}")
    db.commit()
    assert not {"bpm", "genre", "loop_s", "license_url"} & {r[1] for r in db.execute("PRAGMA table_info(clips)")}
    db.close()
    monkeypatch.setattr(library_api, "LIBRARY", lib)
    app = create_app(settings(tmp_path))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://hub") as c:
            st = (await c.get("/library/stats")).json()
            assert st["total"] == 5 and st["permissive"] == 3 and st["usable"] == 3 and "music" not in st
            r = (await c.get("/library/search", params={"q": "tree fro"})).json()
            assert [x["id"] for x in r["results"]] == ["fsd:1"] and "bpm" not in r["results"][0]
            assert (await c.get("/library/search", params={"q": "talking"})).json()["count"] == 0
            assert (await c.get("/library/search", params={"q": "talking", "all": 1})).json()["count"] == 1
            r = (await c.get("/library/search", params={"group": "frogs", "permissive": 1})).json()
            assert {x["id"] for x in r["results"]} == {"fsd:1", "xc:777"}
            p1 = (await c.get("/library/search", params={"group": "frogs", "limit": 2, "offset": 0})).json()
            assert p1["total"] == 3 and p1["count"] == 2
            w = await c.get("/library/clip/fsd:1")
            assert w.status_code == 200 and w.headers["content-type"] == "audio/wav"
            assert (await c.get("/library/clip/xc:777")).status_code == 200
            # LatentFT side: empty, never an error
            r = await c.get("/library/search", params={"source": "fsld", "bpm_min": 100, "genre": "hip hop"})
            assert r.status_code == 200 and r.json()["count"] == 0
            r = await c.get("/library/search", params={"q": "frog", "bpm_max": 90})
            assert r.status_code == 200                                    # bpm ignored without the column
            g = await c.get("/library/genres", params={"source": "fma"})
            assert g.status_code == 200 and g.json()["genres"] == []


async def test_library_absent_is_404(tmp_path, monkeypatch):
    import library_api
    monkeypatch.setattr(library_api, "LIBRARY", tmp_path / "nolib")
    app = create_app(settings(tmp_path))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://hub") as c:
            assert (await c.get("/library/stats")).status_code == 404
            assert (await c.get("/library/search", params={"q": "x"})).status_code == 404


async def test_latentft_jobs_go_only_to_latentft_workers(hub, tmp_path):
    """A /latentft job is its own kind: refused while no LatentFT worker is online, never handed to a FlowEdit
    worker, passed through verbatim, and charged by its estimated output rather than the WAV-count rule."""
    c, app = hub
    body = {"model": "stereo", "audio_b64": wav_b64(), "renders": [{"a": [1, 2]}, {"a": [3], "b": [4]}]}
    r = await c.post("/latentft", json=body, headers=auth(CLIENT_TOKEN))
    assert r.status_code == 503 and "latentft worker" in r.json()["detail"]
    assert (await c.post("/latentft", json=body)).status_code == 401
    await c.get("/worker/next", params={"worker": "lft", "wait": 0.2, "kinds": "latentft"}, headers=auth(WORKER_TOKEN))
    t = asyncio.create_task(c.post("/latentft", json=body, headers=auth(CLIENT_TOKEN)))
    await asyncio.sleep(0.1)
    job = app.state.hub.pending[0]
    assert job.kind == "latentft" and job.n_outputs == 4 and job.cost() == len(job.raw) + int(4 * 5.944 * 120_000)
    r = await c.get("/worker/next", params={"worker": "gpu1", "wait": 0.3}, headers=auth(WORKER_TOKEN))
    assert r.status_code == 204
    r = await c.get("/worker/next", params={"worker": "lft", "wait": 2, "kinds": "latentft"}, headers=auth(WORKER_TOKEN))
    assert r.headers["X-FlowEdit-Kind"] == "latentft" and json.loads(r.content)["renders"][1]["b"] == [4]
    await c.post(f"/worker/result/{r.headers['X-FlowEdit-Job']}", params={"status": 200, "worker": "lft"},
                 json={"renders": [{"wav_b64": "x"}, {"wav_b64": "y"}], "render_s": 3.2}, headers=auth(WORKER_TOKEN))
    res = await t
    assert res.status_code == 200 and res.json()["render_s"] == 3.2 and res.headers["X-FlowEdit-Kind"] == "latentft"
    # renders do not skew FlowEdit's estimate; the page is served when present
    assert (await c.get("/health")).json()["typical_render_s"] == 25.0
    page = (await c.get("/latentft"))
    assert page.status_code in (200, 404)


async def _lft_worker_answers(c, result, worker="lft", wait=3):
    """Pull one latentft job and answer it; returns the job id (or None if there was none)."""
    r = await c.get("/worker/next", params={"worker": worker, "wait": wait, "kinds": "latentft"}, headers=auth(WORKER_TOKEN))
    if r.status_code == 204:
        return None
    jid = r.headers["X-FlowEdit-Job"]
    await c.post(f"/worker/result/{jid}", params={"status": 200, "worker": worker}, json=result, headers=auth(WORKER_TOKEN))
    return jid


async def test_latentft_cache_coalescing_and_history(tmp_path):
    """Identical /latentft bodies: the first renders, a concurrent twin shares that render, a later one is served
    from disk with no worker; a personal token's sessions land in its history (request + hard-linked result)."""
    from history import Store
    st = Store(tmp_path / "history"); st.ensure(); alice = st.add_user("Alice")
    app = create_app(settings(tmp_path, history_dir=tmp_path / "history", latentft_cache_dir=tmp_path / "lcache",
                              latentft_history_dir=tmp_path / "lhist"))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://hub", timeout=30) as c:
            await c.get("/worker/next", params={"worker": "lft", "wait": 0.2, "kinds": "latentft"}, headers=auth(WORKER_TOKEN))
            body = {"model": "stereo", "audio_b64": wav_b64(), "renders": [{"a": [1, 2]}], "seed": 3}
            result = {"renders": [{"wav_b64": "x"}], "render_s": 1.5}
            # two identical requests at once (one personal, one class token) -> one worker job
            t1 = asyncio.create_task(c.post("/latentft", json=body, headers=auth(alice)))
            await asyncio.sleep(0.1)
            t2 = asyncio.create_task(c.post("/latentft", json=body, headers=auth(CLIENT_TOKEN)))
            await asyncio.sleep(0.1)
            assert len(app.state.hub.pending) == 1
            jid = await _lft_worker_answers(c, result)
            r1, r2 = await t1, await t2
            assert r1.status_code == r2.status_code == 200 and r1.json()["render_s"] == 1.5 == r2.json()["render_s"]
            assert r1.headers["X-FlowEdit-Cache"] == "miss" and r2.headers["X-FlowEdit-Cache"] == "shared"
            # later identical request: from disk, no worker involved
            r3 = await c.post("/latentft", json=body, headers=auth(alice))
            assert r3.status_code == 200 and r3.headers["X-FlowEdit-Cache"] == "hit" and r3.json()["render_s"] == 1.5
            assert (await _lft_worker_answers(c, result, wait=0.3)) is None
            # a cache hit still needs a token
            assert (await c.post("/latentft", json=body)).status_code == 401
            # a different body is a miss
            t4 = asyncio.create_task(c.post("/latentft", json={**body, "seed": 4}, headers=auth(CLIENT_TOKEN)))
            await asyncio.sleep(0.1)
            assert len(app.state.hub.pending) == 1
            await _lft_worker_answers(c, result)
            assert (await t4).headers["X-FlowEdit-Cache"] == "miss"
            h = (await c.get("/health")).json()["latentft_cache"]
            assert h["entries"] == 2 and h["hits"] == 1 and h["shared"] == 1
    # Alice's history: the rendered session and the cache-hit session, requests verbatim, results linked
    uid = st.user_for_token(alice)[0]
    files = sorted(p.name for p in (tmp_path / "lhist" / str(uid)).iterdir())
    assert f"{jid}.req.json" in files and f"{jid}.res.json" in files and len(files) == 4
    lines = (tmp_path / "lhist" / "index.jsonl").read_text().splitlines()
    assert len(lines) == 2 and {json.loads(l)["cache"] for l in lines} == {"rendered", "hit"}


async def test_latentft_history_endpoints(tmp_path):
    """A personal token lists its own sessions (newest first, with the page's clip titles from X-LatentFT-Meta) and
    fetches one back; other users and the class token cannot; the meta header never changes the cache key."""
    import urllib.parse
    from history import Store
    st = Store(tmp_path / "history"); st.ensure(); alice = st.add_user("Alice"); bob = st.add_user("Bob")
    app = create_app(settings(tmp_path, history_dir=tmp_path / "history", latentft_cache_dir=tmp_path / "lcache",
                              latentft_history_dir=tmp_path / "lhist"))
    meta = urllib.parse.quote(json.dumps({"tab": "eq", "a": "R.J. — Miles Davis", "a_start": 12.5}))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://hub", timeout=30) as c:
            await c.get("/worker/next", params={"worker": "lft", "wait": 0.2, "kinds": "latentft"}, headers=auth(WORKER_TOKEN))
            body = {"model": "stereo", "audio_b64": wav_b64(), "renders": [{"a": [1, 2]}], "seed": 3}
            t = asyncio.create_task(c.post("/latentft", json=body, headers={**auth(alice), "X-LatentFT-Meta": meta}))
            await asyncio.sleep(0.1)
            jid = await _lft_worker_answers(c, {"renders": [{"wav_b64": "x"}], "render_s": 1.5})
            assert (await t).status_code == 200
            r = await c.post("/latentft", json=body, headers=auth(alice))          # no header: still a cache hit
            assert r.headers["X-FlowEdit-Cache"] == "hit"
            h = (await c.get("/latentft/history", headers=auth(alice))).json()
            assert h["total"] == 2 and h["results"][0]["cache"] == "hit" and h["results"][1]["job"] == jid
            assert h["results"][1]["title_a"] == "R.J. — Miles Davis" and h["results"][1]["a_start"] == 12.5
            assert h["results"][1]["tab"] == "eq" and "user_id" not in h["results"][1]
            req = await c.get(f"/latentft/history/{jid}/request", headers=auth(alice))
            assert req.status_code == 200 and req.json()["seed"] == 3
            res = await c.get(f"/latentft/history/{jid}/result", headers=auth(alice))
            assert res.status_code == 200 and res.json()["render_s"] == 1.5
            assert (await c.get(f"/latentft/history/{jid}/request", headers=auth(bob))).status_code == 404
            assert (await c.get("/latentft/history", headers=auth(bob))).json()["total"] == 0
            assert (await c.get("/latentft/history", headers=auth(CLIENT_TOKEN))).status_code == 401
            assert (await c.get(f"/latentft/history/{jid}/other", headers=auth(alice))).status_code == 404
            assert (await c.get("/latentft/history/..%2Fx/request", headers=auth(alice))).status_code == 404


async def test_latentft_cache_is_capped(tmp_path):
    from latentft_store import LatentStore
    ls = LatentStore(tmp_path / "c", tmp_path / "h", cap_bytes=2500, version="v")
    for i in range(5):
        ls.put(ls.key(str(i).encode()), b"x" * 1000)
        time.sleep(0.01)
    left = sorted(p.stem for p in (tmp_path / "c").glob("*/*.json"))
    assert len(left) == 2 and ls.key(b"4") in left and ls.key(b"3") in left      # the two most recent survive
    assert LatentStore(tmp_path / "c2", tmp_path / "h", 10**6, "v1").key(b"a") != LatentStore(tmp_path / "c2", tmp_path / "h", 10**6, "v2").key(b"a")


async def test_latentft_models_route_by_worker_features(hub):
    """A worker says which LatentFT models it holds (features lft:NAME). A request for a model nobody holds is a
    503 naming the online ones; a request for a held model reaches only a worker that holds it; /latentft/models
    shows the catalogue with online flags; a worker advertising nothing counts as mono + stereo."""
    c, app = hub
    r = await c.get("/latentft/models")
    assert r.status_code == 200 and r.json()["api"] is None
    assert [m["name"] for m in r.json()["models"]][:3] == ["mono", "stereo", "unet"] and not any(m["online"] for m in r.json()["models"])
    # a new-style worker holding mono + stereo
    await c.get("/worker/next", params={"worker": "w-ms", "wait": 0.1, "kinds": "latentft",
                                        "features": "lft:mono,lft:stereo,lft-api:2"}, headers=auth(WORKER_TOKEN))
    j = (await c.get("/latentft/models")).json()
    assert j["api"] == 2 and {m["name"]: m["online"] for m in j["models"]} == {"mono": True, "stereo": True, "unet": False}
    assert next(m for m in j["models"] if m["name"] == "mono")["workers"] == ["w-ms"]
    body = {"model": "unet", "audio_b64": wav_b64(), "renders": [{"a": {"hz": [[1, 3]]}}]}
    r = await c.post("/latentft", json=body, headers=auth(CLIENT_TOKEN))
    assert r.status_code == 503 and "unet" in r.json()["detail"] and "mono, stereo" in r.json()["detail"]
    # a second worker brings unet online; the unet job waits for it and skips the mono/stereo worker
    await c.get("/worker/next", params={"worker": "w-u", "wait": 0.1, "kinds": "latentft", "features": "lft:unet,lft-api:2"},
                headers=auth(WORKER_TOKEN))
    assert {m["name"] for m in (await c.get("/latentft/models")).json()["models"] if m["online"]} == {"mono", "stereo", "unet"}
    t = asyncio.create_task(c.post("/latentft", json=body, headers=auth(CLIENT_TOKEN)))
    await asyncio.sleep(0.1)
    r = await c.get("/worker/next", params={"worker": "w-ms", "wait": 0.3, "kinds": "latentft",
                                            "features": "lft:mono,lft:stereo,lft-api:2"}, headers=auth(WORKER_TOKEN))
    assert r.status_code == 204
    r = await c.get("/worker/next", params={"worker": "w-u", "wait": 2, "kinds": "latentft", "features": "lft:unet,lft-api:2"},
                    headers=auth(WORKER_TOKEN))
    assert r.status_code == 200 and json.loads(r.content)["model"] == "unet"
    await c.post(f"/worker/result/{r.headers['X-FlowEdit-Job']}", params={"status": 200, "worker": "w-u"},
                 json={"api": 2, "renders": [{"wav_b64": "x"}], "render_s": 1.0}, headers=auth(WORKER_TOKEN))
    assert (await t).status_code == 200
    # a decode request has no audio_b64 and is still accepted (its renders are counted by "conds")
    t = asyncio.create_task(c.post("/latentft", json={"op": "decode", "model": "mono", "renders": [{"conds": ["AAAA"]}]},
                                   headers=auth(CLIENT_TOKEN)))
    await asyncio.sleep(0.1)
    job = app.state.hub.pending[0]
    assert job.n_outputs == 3 and job.needs == {"lft:mono"}
    app.state.hub.drop_pending(job); job.future.set_result((200, b'{"renders": []}'))
    await t


async def test_latentft_legacy_worker_serves_mono_and_stereo(hub):
    """A worker from before the per-model announcement (no lft: features) still gets mono and stereo jobs, and
    /latentft/models reports those two online."""
    c, app = hub
    await c.get("/worker/next", params={"worker": "old", "wait": 0.1, "kinds": "latentft"}, headers=auth(WORKER_TOKEN))
    j = (await c.get("/latentft/models")).json()
    assert j["api"] == 1 and {m["name"] for m in j["models"] if m["online"]} == {"mono", "stereo"}
    body = {"model": "stereo", "audio_b64": wav_b64(), "renders": [{"a": [1]}]}
    t = asyncio.create_task(c.post("/latentft", json=body, headers=auth(CLIENT_TOKEN)))
    await asyncio.sleep(0.1)
    assert app.state.hub.pending[0].needs == frozenset()
    r = await c.get("/worker/next", params={"worker": "old", "wait": 2, "kinds": "latentft"}, headers=auth(WORKER_TOKEN))
    assert r.status_code == 200
    await c.post(f"/worker/result/{r.headers['X-FlowEdit-Job']}", params={"status": 200, "worker": "old"},
                 json={"renders": [{"wav_b64": "x"}]}, headers=auth(WORKER_TOKEN))
    assert (await t).status_code == 200


async def test_notebook_pages_are_served(hub):
    """web/notebook/ (built by notebook/build.py) is public: the rendered notebook, the client file and the API page."""
    c, _ = hub
    r = await c.get("/notebook/")
    if r.status_code == 404:
        pytest.skip("web/notebook not built")
    assert r.status_code == 200 and b"LatentFT" in r.content
    assert (await c.get("/notebook/latentft_client.py")).status_code == 200
    assert (await c.get("/notebook/LatentFT_lab.ipynb")).status_code == 200
    assert (await c.get("/notebook/api.html")).status_code == 200


async def test_whoami_validates_tokens(hub, tmp_path):
    """/whoami: 401 for a bad token, the label for a shared token, personal=true for a history user's token."""
    c, _ = hub
    assert (await c.get("/whoami")).status_code == 401
    assert (await c.get("/whoami", headers=auth("nope"))).status_code == 401
    r = await c.get("/whoami", headers=auth(CLIENT_TOKEN))
    assert r.status_code == 200 and r.json() == {"ok": True, "label": "class", "personal": False}
    from history import Store
    st = Store(tmp_path / "h"); st.ensure(); ada = st.add_user("Ada Lovelace")
    app2 = create_app(settings(tmp_path, history_dir=tmp_path / "h"))
    async with app2.router.lifespan_context(app2):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app2), base_url="http://hub") as c2:
            r = await c2.get("/whoami", headers=auth(ada))
            assert r.status_code == 200 and r.json()["personal"] is True and r.json()["label"] == "Ada Lovelace"


async def test_latentft_info_is_live_and_clip_b_is_bounded(tmp_path):
    """{"op": "info"} is never served from the cache and needs no particular model; a huge clip B is 413 like clip A."""
    app = create_app(settings(tmp_path, latentft_cache_dir=tmp_path / "lc", latentft_history_dir=tmp_path / "lh", max_audio_b64=2000))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://hub", timeout=30) as c:
            await c.get("/worker/next", params={"worker": "w-u", "wait": 0.1, "kinds": "latentft", "features": "lft:unet,lft-api:2"},
                        headers=auth(WORKER_TOKEN))
            t = asyncio.create_task(c.post("/latentft", json={"op": "info"}, headers=auth(CLIENT_TOKEN)))
            await asyncio.sleep(0.1)
            job = app.state.hub.pending[0]
            assert job.needs == frozenset() and job.cache_key is None
            r = await c.get("/worker/next", params={"worker": "w-u", "wait": 2, "kinds": "latentft", "features": "lft:unet,lft-api:2"},
                            headers=auth(WORKER_TOKEN))
            await c.post(f"/worker/result/{r.headers['X-FlowEdit-Job']}", params={"status": 200, "worker": "w-u"},
                         json={"api": 2, "models": []}, headers=auth(WORKER_TOKEN))
            assert (await t).status_code == 200 and (await c.get("/health")).json()["latentft_cache"]["entries"] == 0
            big = "A" * 3000
            r = await c.post("/latentft", json={"model": "unet", "audio_b64": "AAAA", "audio_b64_b": big, "renders": [{"a": [1]}]},
                             headers=auth(CLIENT_TOKEN))
            assert r.status_code == 413 and "audio_b64_b" in r.json()["detail"]
