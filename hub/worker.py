#!/usr/bin/env python3
"""FlowEdit hub worker: pulls jobs from the hub, renders them on the local
FlowEdit server (and, with --omni, captions/rewrites on the local Qwen3-Omni
server), posts the results back. Standard library only, so it runs
with any python3 on the GPU host (a workstation, a cluster node) with no install.

    python3 hub/worker.py --hub https://hub.example.org \\
        --server http://127.0.0.1:7894/generate --name gpu1-7894

The worker token comes from --token, $FLOWEDIT_WORKER_TOKEN, or the file
~/.config/flowedit/worker_token. One worker process serves one FlowEdit
server and renders one job at a time, which is the server's own limit:
`/generate` has no lock, and two concurrent renders share the GPU and OOM.
Run one worker per server for more throughput.

Only outbound connections are made (to the hub over HTTPS, to the server on
localhost), so this works from any host that can reach the hub. Verified
2026-09-21: ordinary GPU hosts can.

Failure policy (see ~/.claude-work/CLAUDE.md on polling loops): a hub that is
unreachable is retried with backoff forever; a hub that answers 401/403 is an
auth problem and the worker exits at once rather than hammering it.
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

RENDER_TIMEOUT_S = 30 * 60      # the client side allows the same
POLL_WAIT_S = 25                # hub long-poll; nginx read timeout is far longer


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def load_token(explicit):
    if explicit:
        return explicit
    if os.environ.get("FLOWEDIT_WORKER_TOKEN"):
        return os.environ["FLOWEDIT_WORKER_TOKEN"]
    f = Path("~/.config/flowedit/worker_token").expanduser()
    if f.is_file():
        return f.read_text().strip()
    sys.exit("no worker token: pass --token, set FLOWEDIT_WORKER_TOKEN, "
             "or write ~/.config/flowedit/worker_token")


class AuthError(RuntimeError):
    pass


def _request(url, *, method="GET", data=None, headers=None, timeout=60):
    """Return (status, raw_bytes, response_headers). Bodies are bytes both
    ways: the worker never parses audio, it forwards it. Raises URLError on
    transport failure and AuthError on 401/403; other HTTP errors come back
    as their status."""
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read(), resp.headers
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise AuthError(f"{url} -> {e.code}: {e.read().decode(errors='replace')[:200]}")
        return e.code, e.read(), e.headers


def _err(msg):
    return json.dumps({"error": msg}).encode()


def _peek(raw, key, default=None):
    """One small JSON field out of a large body, for log lines only."""
    m = re.search(rb'"' + key.encode() + rb'"\s*:\s*("(?:[^"\\]|\\.)*"|[^,}\s]+)', raw)
    if not m:
        return default
    try:
        return json.loads(m.group(1))
    except ValueError:
        return default


def render(server_url, payload):
    """POST the raw payload to the local FlowEdit server. Returns (status,
    raw_body); a dead server becomes a 502 with a readable error so the
    student sees it."""
    try:
        status, raw, _ = _request(server_url, method="POST", data=payload, timeout=RENDER_TIMEOUT_S)
        return status, raw
    except AuthError as e:                    # a FlowEdit server never sends 401; treat as generic
        return 502, _err(str(e))
    except urllib.error.URLError as e:
        return 502, _err(f"worker could not reach its FlowEdit server at {server_url}: {e.reason}")
    except TimeoutError:
        return 504, _err(f"FlowEdit server did not answer within {RENDER_TIMEOUT_S}s")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hub", required=True, help="hub base URL, e.g. https://hub.example.org")
    ap.add_argument("--server", default="http://127.0.0.1:7894/generate",
                    help="local FlowEdit /generate URL (default %(default)s)")
    ap.add_argument("--name", default=None, help="worker name shown in /queue (default host-port)")
    ap.add_argument("--omni", default=None,
                    help="local Qwen3-Omni server base URL (omni/omni_server.py), e.g. http://127.0.0.1:8901; "
                         "when set this worker also serves 'describe' and 'promptify' jobs")
    ap.add_argument("--no-flowedit", action="store_true", help="serve only the omni kinds (no FlowEdit server here)")
    ap.add_argument("--token", default=None)
    ap.add_argument("--features", default=os.environ.get("FLOWEDIT_FEATURES", ""),
                    help="comma list of what the FlowEdit server supports beyond the basics, e.g. n_max; "
                         "the hub sends a render needing one only to a worker announcing it")
    ap.add_argument("--model", default=os.environ.get("FLOWEDIT_MODEL"),
                    help="what the FlowEdit server runs, e.g. 'medium + voice-v2, harmonium-v2-spn_hz'; "
                         "kept with each morph in the owner's history")
    ap.add_argument("--once", action="store_true", help="serve one job (or one empty poll) and exit")
    args = ap.parse_args()

    token = load_token(args.token)
    hub = args.hub.rstrip("/")
    name = args.name or f"{os.uname().nodename.split('.')[0]}-{args.server.rsplit(':', 1)[-1].split('/')[0]}"
    auth = {"Authorization": f"Bearer {token}"}
    kinds = ([] if args.no_flowedit else ["flowedit"]) + (["describe", "promptify"] if args.omni else [])
    if not kinds:
        sys.exit("nothing to serve: drop --no-flowedit or pass --omni")
    routes = {"flowedit": args.server}
    if args.omni:
        base = args.omni.rstrip("/")
        routes.update(describe=f"{base}/describe", promptify=f"{base}/promptify")
    next_url = (f"{hub}/worker/next?worker={urllib.parse.quote(name)}&wait={POLL_WAIT_S}"
                f"&kinds={','.join(kinds)}")
    if args.model:   # a hub with FLOWEDIT_REQUIRE_MODEL only gives renders to matching workers
        next_url += f"&model={urllib.parse.quote(args.model[:300])}"
    if args.features:   # server capabilities the hub routes on, e.g. n_max
        next_url += f"&features={urllib.parse.quote(args.features)}"

    log(f"worker {name}: hub {hub}, kinds {kinds}, routes {routes}")
    backoff = 2
    while True:
        try:
            status, payload, hdrs = _request(next_url, headers=auth, timeout=POLL_WAIT_S + 30)
        except AuthError as e:
            sys.exit(f"hub refused the worker token, not retrying: {e}")
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            log(f"hub unreachable ({getattr(e, 'reason', e)}); retry in {backoff}s")
            time.sleep(backoff)
            backoff = min(backoff * 2, 60)
            if args.once:
                return
            continue
        backoff = 2
        job_id = hdrs.get("X-FlowEdit-Job") if hdrs else None
        if status == 204 or not payload or not job_id:
            if args.once:
                return
            continue

        who = hdrs.get("X-FlowEdit-Client") or "?"
        kind = hdrs.get("X-FlowEdit-Kind") or "flowedit"
        if kind == "flowedit":
            log(f"job {job_id} for {who}: {_peek(payload, 'seconds_total', '?')}s, "
                f"steps={_peek(payload, 'lfe_steps', 20)} n_avg={_peek(payload, 'n_avg', 10)} "
                f"tar={str(_peek(payload, 'tar_prompt', ''))[:60]!r} ({len(payload) // 1024} KB)")
        else:
            log(f"{kind} job {job_id} for {who}: {str(_peek(payload, 'text', ''))[:60]!r} ({len(payload) // 1024} KB)")
        t0 = time.time()
        rstatus, result = render(routes.get(kind, args.server), payload)
        elapsed = time.time() - t0
        if rstatus == 200 and not result.lstrip().startswith(b'{"error"'):
            if kind == "flowedit":
                log(f"job {job_id}: rendered in {elapsed:.1f}s, seed {_peek(result[-4096:], 'seed')}, "
                    f"{len(result) // 2**20} MB back")
            else:
                log(f"{kind} job {job_id}: done in {elapsed:.1f}s: {str(_peek(result, 'caption') or _peek(result, 'prompt'))[:80]!r}")
        else:
            log(f"job {job_id}: FAILED ({rstatus}) after {elapsed:.1f}s: "
                f"{str(_peek(result, 'error', result[:200]))[:200]}")
        payload = None   # let the request body go before uploading the result

        result_url = f"{hub}/worker/result/{job_id}?status={rstatus}&worker={urllib.parse.quote(name)}"
        if args.model and kind == "flowedit":
            result_url += f"&model={urllib.parse.quote(args.model[:300])}"
        for attempt in range(5):
            try:
                _request(result_url, method="POST", data=result, headers=auth, timeout=300)
                break
            except AuthError as e:
                sys.exit(f"hub refused the worker token, not retrying: {e}")
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                wait = 5 * (attempt + 1)
                log(f"job {job_id}: could not post result ({getattr(e, 'reason', e)}); retry in {wait}s")
                time.sleep(wait)
        else:
            log(f"job {job_id}: giving up posting the result; the hub's lease will fail it")
        if args.once:
            return


if __name__ == "__main__":
    main()
