#!/usr/bin/env python3
# LimeRescue - AI audio restoration
# Copyright © 2026 clearact290
# SPDX-License-Identifier: GPL-3.0-only
"""LimeRescue web server (port 8640 by default).

    python server.py
    python server.py --model <path-or-id> --device auto --host 0.0.0.0 --port 8640
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
import tempfile
import threading
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lime_rescue.audio_processing import FFmpegError, probe
from lime_rescue.config import DEFAULT_PORT, VERSION, ServerConfig, get_paths
from lime_rescue.inference import Restorer
from lime_rescue.logging_config import get_logger, setup_logging
from lime_rescue.model_manager import ModelStore

log = get_logger("server")

# --------------------------------------------------------------------------- rate limiting / job store
class RateLimiter:
    def __init__(self, songs: int, window_s: int, abuse: int, cooldown_s: int):
        self.songs, self.window, self.abuse, self.cooldown = songs, window_s, abuse, cooldown_s
        self._lock = threading.Lock()
        self._events: Dict[str, deque] = defaultdict(deque)
        self._abuse: Dict[str, deque] = defaultdict(deque)
        self._cool: Dict[str, float] = {}

    def _prune(self, q: deque, now: float, win: float) -> None:
        while q and now - q[0] > win:
            q.popleft()

    def check(self, client: str) -> Optional[str]:
        now = time.time()
        with self._lock:
            if client in self._cool and now < self._cool[client]:
                left = int(self._cool[client] - now)
                return f"Rate limit: try again in {left // 60} min {left % 60} s."
            self._prune(self._events[client], now, self.window)
            self._prune(self._abuse[client], now, self.window)
            if len(self._abuse[client]) >= self.abuse:
                self._cool[client] = now + self.cooldown
                return "Too many upload attempts. Cooldown applied."
            if len(self._events[client]) >= self.songs:
                return f"Limit of {self.songs} restorations per {self.window // 60} minutes reached."
            return None

    def record_attempt(self, client: str) -> None:
        with self._lock:
            self._abuse[client].append(time.time())

    def record_success(self, client: str) -> None:
        with self._lock:
            self._events[client].append(time.time())


class JobStore:
    def __init__(self, ttl_s: int = 600):
        self.ttl = ttl_s
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    def create(self, meta: Dict[str, Any]) -> str:
        jid = uuid.uuid4().hex[:16]
        with self._lock:
            self._jobs[jid] = dict(meta, id=jid, status="queued", progress=0.0, message="Queued",
                                   created=time.time(), result_path=None, error=None)
        return jid

    def update(self, jid: str, **kw) -> None:
        with self._lock:
            if jid in self._jobs:
                self._jobs[jid].update(kw)

    def get(self, jid: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            j = self._jobs.get(jid)
            if j is None:
                return None
            return dict(j)

    def cleanup(self) -> None:
        now = time.time()
        with self._lock:
            dead = [k for k, v in self._jobs.items()
                    if v.get("status") in ("done", "error") and now - v.get("created", 0) > self.ttl]
            for k in dead:
                p = self._jobs[k].get("result_path")
                if p and Path(p).exists():
                    try:
                        Path(p).unlink()
                    except OSError:
                        pass
                del self._jobs[k]


# --------------------------------------------------------------------------- app factory
def create_app(cfg: ServerConfig, restorer: Restorer):
    try:
        from fastapi import FastAPI, HTTPException, Request
        from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
        from fastapi.staticfiles import StaticFiles
        from starlette.middleware.cors import CORSMiddleware
    except ImportError as e:
        raise SystemExit(
            "FastAPI / uvicorn are required for the web server.\n"
            "Install with:  pip install fastapi uvicorn[standard]\n"
            f"Import error: {e}"
        ) from e

    app = FastAPI(title="LimeRescue", version=VERSION, docs_url=None, redoc_url=None)
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    static = Path(__file__).resolve().parent / "web" / "static"
    if static.is_dir():
        app.mount("/static", StaticFiles(directory=str(static)), name="static")

    limiter = RateLimiter(cfg.rate_limit_songs, cfg.rate_limit_window_s, cfg.abuse_limit, cfg.cooldown_s)
    jobs = JobStore(cfg.job_ttl_s)
    work_dir = get_paths().cache / "server_jobs"
    work_dir.mkdir(parents=True, exist_ok=True)
    queue_sem = asyncio.Semaphore(cfg.max_queue)
    process_lock = threading.Lock()

    def client_ip(req: Request) -> str:
        if cfg.trust_proxy:
            xf = req.headers.get("x-forwarded-for")
            if xf:
                return xf.split(",")[0].strip()
        return req.client.host if req.client else "unknown"

    @app.get("/", response_class=HTMLResponse)
    async def index():
        html_path = static / "index.html"
        if html_path.is_file():
            return HTMLResponse(html_path.read_text(encoding="utf-8"))
        return HTMLResponse(_FALLBACK_HTML)

    @app.get("/favicon.ico")
    async def favicon():
        icon = static / "favicon.png"
        if icon.is_file():
            return FileResponse(icon, media_type="image/png")
        raise HTTPException(404)

    @app.get("/apple-touch-icon.png")
    async def apple_touch_icon():
        icon = static / "apple-touch-icon.png"
        if icon.is_file():
            return FileResponse(icon, media_type="image/png")
        raise HTTPException(404)

    @app.get("/api/status")
    async def status():
        info = restorer.info()
        return {
            "ok": True,
            "version": VERSION,
            "model": info,
            "limits": {
                "max_upload_seconds": cfg.max_upload_seconds,
                "max_upload_mb": cfg.max_upload_mb,
                "rate_limit_songs": cfg.rate_limit_songs,
                "rate_limit_window_s": cfg.rate_limit_window_s,
            },
        }

    async def restore_endpoint(request):
        """POST /api/restore — pure Starlette handler (no FastAPI param injection).

        IMPORTANT: parameter is intentionally untyped. With
        ``from __future__ import annotations``, annotating it as Request makes
        newer FastAPI/Pydantic treat it as a required body field → HTTP 422.
        """
        client = client_ip(request)
        limiter.record_attempt(client)
        err = limiter.check(client)
        if err:
            return JSONResponse({"detail": err}, status_code=429)

        ctype = (request.headers.get("content-type") or "").lower()
        if "multipart/form-data" not in ctype:
            return JSONResponse(
                {"detail": 'Expected multipart/form-data with field name "file".'},
                status_code=400,
            )

        try:
            form = await request.form()
        except Exception as e:
            return JSONResponse(
                {
                    "detail": (
                        f"Could not parse upload ({e}). "
                        "Run: pip install python-multipart"
                    )
                },
                status_code=400,
            )

        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            for v in form.values():
                if hasattr(v, "read") and getattr(v, "filename", None) is not None:
                    upload = v
                    break
        if upload is None or not hasattr(upload, "read"):
            return JSONResponse(
                {"detail": 'No file uploaded (form field name should be "file").'},
                status_code=400,
            )

        filename = getattr(upload, "filename", None) or "audio"
        raw = await upload.read()
        if not raw:
            return JSONResponse({"detail": "Empty upload."}, status_code=400)
        max_bytes = int(cfg.max_upload_mb) * 1024 * 1024
        if len(raw) > max_bytes:
            return JSONResponse(
                {"detail": f"File too large (max {cfg.max_upload_mb} MB)."},
                status_code=413,
            )

        suffix = Path(str(filename)).suffix or ".bin"
        tmp_in = work_dir / f"up_{uuid.uuid4().hex}{suffix}"
        tmp_in.write_bytes(raw)

        try:
            info = probe(tmp_in, safe=True)
            if not info.has_audio:
                tmp_in.unlink(missing_ok=True)
                return JSONResponse({"detail": "No audio stream found."}, status_code=400)
            if info.duration and info.duration > cfg.max_upload_seconds + 1:
                tmp_in.unlink(missing_ok=True)
                return JSONResponse(
                    {"detail": f"Audio longer than {int(cfg.max_upload_seconds)} s is not accepted."},
                    status_code=400,
                )
        except FFmpegError as e:
            tmp_in.unlink(missing_ok=True)
            return JSONResponse({"detail": f"Cannot read media: {e}"}, status_code=400)
        except Exception as e:
            tmp_in.unlink(missing_ok=True)
            return JSONResponse({"detail": f"Invalid media: {e}"}, status_code=400)

        jid = jobs.create(
            dict(
                filename=filename,
                client=client,
                duration=info.duration,
                channels=info.channels,
            )
        )
        jobs.update(jid, status="processing", message="Queued for restoration")

        async def run_job():
            async with queue_sem:
                try:
                    jobs.update(jid, message="Running AI restoration", progress=0.05)

                    def prog(f, m):
                        jobs.update(jid, progress=min(0.95, float(f)), message=m)

                    out_path = work_dir / f"out_{jid}.flac"
                    with process_lock:
                        meta = restorer.restore_file(
                            tmp_in,
                            out_path,
                            max_seconds=cfg.max_upload_seconds,
                            safe=True,
                            progress=prog,
                            max_channels=cfg.max_channels,
                        )
                    jobs.update(
                        jid,
                        status="done",
                        progress=1.0,
                        message="Ready",
                        result_path=str(out_path),
                        meta=meta,
                    )
                    limiter.record_success(client)
                except Exception as e:
                    log.exception("job %s failed", jid)
                    jobs.update(jid, status="error", message=str(e), error=str(e))
                finally:
                    try:
                        tmp_in.unlink(missing_ok=True)
                    except OSError:
                        pass
                    jobs.cleanup()

        asyncio.create_task(run_job())
        return JSONResponse({"job_id": jid, "status": "processing"})

    # Pure Starlette route — bypasses FastAPI dependency injection entirely.
    from starlette.routing import Route
    app.router.routes.insert(
        0, Route("/api/restore", endpoint=restore_endpoint, methods=["POST"])
    )

    @app.get("/api/job/{job_id}")
    async def job_status(job_id: str):
        j = jobs.get(job_id)
        if not j:
            raise HTTPException(404, "Unknown job")
        return {
            "id": j["id"],
            "status": j["status"],
            "progress": j.get("progress", 0),
            "message": j.get("message", ""),
            "error": j.get("error"),
            "meta": j.get("meta"),
        }

    @app.get("/api/download/{job_id}")
    async def download(job_id: str):
        j = jobs.get(job_id)
        if not j or j.get("status") != "done" or not j.get("result_path"):
            raise HTTPException(404, "Result not ready")
        path = Path(j["result_path"])
        if not path.is_file():
            raise HTTPException(404, "File missing")
        name = Path(j.get("filename") or "restored").stem + "_limerescue.flac"
        return FileResponse(path, media_type="audio/flac", filename=name)

    return app


_FALLBACK_HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LimeRescue</title>
<link rel="icon" type="image/png" href="/static/favicon.png">
<style>
body{font-family:system-ui,sans-serif;background:#07110e;color:#ecfdf5;margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;padding:1.5rem}
.card{background:#0d1a16;border:1px solid #1e3a32;border-radius:16px;padding:1.75rem;max-width:420px;width:100%;text-align:center}
h1{margin:0 0 .4rem;font-size:1.4rem}
p{color:#86a89a;margin:0 0 1.2rem;font-size:.92rem}
.btn{display:inline-block;background:#10b981;color:#042f1e;border:none;padding:.75rem 1.3rem;border-radius:10px;font-weight:700;cursor:pointer}
#status{margin-top:1rem;font-size:.9rem;color:#86a89a;min-height:1.3em}
.err{color:#f87171}.ok{color:#34d399}
progress{width:100%;margin-top:.7rem;height:6px;display:none}
a.dl{display:none;margin-top:1rem}
</style></head><body>
<div class="card">
<img src="/static/favicon.png" width="40" height="40" alt="" style="border-radius:10px;margin-bottom:.6rem">
<h1>LimeRescue</h1>
<p>AI audio restoration · public demo</p>
<label class="btn" for="f">Choose audio file</label>
<input type="file" id="f" accept="audio/*,.mp3,.wma,.m4a,.ogg,.flac,.wav" style="display:none">
<div id="status"></div>
<progress id="bar" value="0" max="1"></progress>
<a id="dl" class="btn dl" download>Download FLAC</a>
</div>
<script>
const f=document.getElementById('f'),st=document.getElementById('status'),bar=document.getElementById('bar'),dl=document.getElementById('dl');
function msg(t,k){st.textContent=t||'';st.className=k||'';}
f.onchange=async()=>{
  if(!f.files.length)return;
  const file=f.files[0];
  const fd=new FormData(); fd.append('file',file,file.name);
  msg('Uploading…'); bar.style.display='block'; bar.value=0.1; dl.style.display='none';
  try{
    const r=await fetch('/api/restore',{method:'POST',body:fd});
    const data=await r.json().catch(()=>({}));
    if(!r.ok){
      const d=data.detail;
      throw new Error(typeof d==='string'?d:(Array.isArray(d)?d.map(x=>x.msg).join('; '):(data.message||r.statusText)));
    }
    const job_id=data.job_id; if(!job_id) throw new Error('No job id');
    msg('Processing…');
    for(;;){
      await new Promise(r=>setTimeout(r,800));
      const j=await (await fetch('/api/job/'+job_id)).json();
      bar.value=j.progress||0; msg(j.message||j.status);
      if(j.status==='done'){dl.href='/api/download/'+job_id; dl.download=((file.name.lastIndexOf('.')>0?file.name.slice(0,file.name.lastIndexOf('.')):file.name)||'audio')+'_limerescue.flac'; dl.style.display='inline-block'; msg('Ready','ok'); break;}
      if(j.status==='error') throw new Error(j.error||j.message||'failed');
    }
  }catch(e){msg(e.message||String(e),'err'); bar.style.display='none';}
};
</script></body></html>
"""

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="LimeRescue web server")
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--model", default="", help="model id or folder (default: active model)")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--trust-proxy", action="store_true")
    a = ap.parse_args(argv)

    cfg = ServerConfig.from_env()
    if a.host: cfg.host = a.host
    if a.port: cfg.port = a.port
    if a.model: cfg.model = a.model
    if a.device: cfg.device = a.device
    if a.trust_proxy: cfg.trust_proxy = True

    setup_logging("server", get_paths().logs)
    store = ModelStore()
    try:
        model_path = store.resolve(cfg.model)
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        print("Train a model with start_trainer.bat or import one with import_model.bat first.", file=sys.stderr)
        return 1

    print(f"LimeRescue {VERSION} server")
    print(f"  model : {model_path}")
    print(f"  device: {cfg.device}")
    restorer = Restorer(model_path, cfg.device)
    print(f"  loaded: {restorer.model_id} on {restorer.device}")
    print(f"  listen: http://{cfg.host}:{cfg.port}")
    print(f"  server.py: {Path(__file__).resolve()}")
    print("  upload route: /api/restore (multipart field name: file)")

    try:
        import uvicorn
    except ImportError:
        print("uvicorn is required: pip install uvicorn[standard]", file=sys.stderr)
        return 1

    app = create_app(cfg, restorer)
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
