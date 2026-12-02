"""Phase 2 playground: FastAPI server that keeps the Phase 1 decoder loaded.

  cd /data1/wanshan/llm/kh-pinyin
  .venv/bin/uvicorn web.app:app --host 0.0.0.0 --port 8765

The client sends the whole uncommitted Latin buffer on every keystroke.  The
server keeps one Decoder and moves it to the new buffer by popping back to the
common prefix and pushing the rest, so a normal keystroke costs one push.
Committing is done in the browser: a candidate covers buffer[:used].
"""
import os
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)                      # engine reads data/processed/* relative paths
sys.path.insert(0, ROOT)

from fastapi import FastAPI                       # noqa: E402
from fastapi.responses import FileResponse        # noqa: E402
from fastapi.staticfiles import StaticFiles       # noqa: E402
from pydantic import BaseModel                    # noqa: E402

from engine.decoder import Decoder                # noqa: E402

MAX_BUFFER = 200
N_FULL, N_PREFIX = 3, 6
STATIC = os.path.join(ROOT, "web", "static")

t0 = time.time()
DEC = Decoder()
LOAD_S = time.time() - t0
LOCK = threading.Lock()
print(f"decoder loaded in {LOAD_S:.1f}s", flush=True)

app = FastAPI(title="Khmer pinyin-style IME playground")


class DecodeReq(BaseModel):
    text: str


def sync(text):
    """Move the incremental decoder to `text` with the fewest pops / pushes."""
    cur = DEC.lat.text
    k = 0
    while k < len(cur) and k < len(text) and cur[k] == text[k]:
        k += 1
    for _ in range(len(cur) - k):
        DEC.pop()
    for ch in text[k:]:
        DEC.push(ch)


@app.post("/api/decode")
def decode(req: DecodeReq):
    text = req.text[:MAX_BUFFER]
    with LOCK:
        t = time.perf_counter()
        sync(text)
        full = DEC.full_candidates(N_FULL)
        pref = DEC.prefix_candidates(N_PREFIX, exclude={c for c, _ in full})
        ms = (time.perf_counter() - t) * 1000
    cands = [{"text": c, "used": len(text), "kind": "full"} for c, _ in full]
    cands += [{"text": c, "used": j, "kind": "prefix"} for c, j, _ in pref]
    return {"input": text, "candidates": cands[:9], "ms": round(ms, 2)}


@app.get("/api/health")
def health():
    return {"ok": True, "load_s": round(LOAD_S, 1)}


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC, "index.html"))


app.mount("/static", StaticFiles(directory=STATIC), name="static")
