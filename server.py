"""HTTP API (FastAPI) + dispatcher of jobs to GPU worker processes."""
import hmac
import json
import multiprocessing as mp
import os
import secrets
import threading
import time
from concurrent.futures import ProcessPoolExecutor

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from data import BadJob, Formatter, validate

MODEL_PATH = os.environ["SOUP_MODEL_PATH"]
TAR_DIR = os.environ.get("SOUP_TAR_DIR", "/tmp/soup-adapters")
FAST_DEADLINE_S = 60.0   # own estimate only; the harness computes deadlines itself
BASELINE_TOK_S = 2500.0  # optimistic per-job training speed of a one-job-per-GPU service (keeps the estimate early)
BATCH_WINDOW_S = 360.0
MAX_ROWS_TOKENS = int(os.environ.get("SOUP_MAX_ROWS_TOKENS", "3072"))

app = FastAPI()
NOT_FOUND = JSONResponse({"error": "not found"}, status_code=404)


class State:
    def __init__(self):
        self.jobs = {}
        self.lock = threading.Lock()
        self.ready = False
        self.workers = []
        self.load = []          # outstanding training tokens per GPU
        self.fast_load = []     # outstanding fast-tier tokens per GPU
        self.stats = {"posted": 0, "rejected": 0, "done": 0, "failed": 0, "log": []}


S = State()
TOKENIZE = None  # process pool: chat-template rendering is pure Python and would serialise on the GIL


def _listen(out_q, n_workers):
    ready = 0
    while True:
        kind, key, val = out_q.get()
        with S.lock:
            if kind == "ready":
                ready += 1
                if ready == n_workers:
                    S.ready = True
                continue
            if kind in ("log", "fatal"):
                S.stats["log"] = (S.stats["log"] + [f"{key}: {val}"])[-50:]
                print(kind, key, val, flush=True)
                continue
            j = S.jobs.get(key)
            if j is None:
                continue
            if kind == "running":
                j["status"] = "running"
                j["done_steps"], j["total_steps"], _ = val
            elif kind == "progress":
                j["done_steps"], j["total_steps"], j["loss"] = val
            elif kind == "done":
                j["done_steps"], j["total_steps"], j["loss"], j["tar"] = val
                j["status"], j["done_at"] = "done", time.time()
                S.load[j["gpu"]] -= j["cost"]
                if j["fast"]:
                    S.fast_load[j["gpu"]] -= j["cost"]
                S.stats["done"] += 1
            elif kind == "failed":
                j["status"], j["done_at"] = "failed", time.time()
                S.load[j["gpu"]] -= j["cost"]
                if j["fast"]:
                    S.fast_load[j["gpu"]] -= j["cost"]
                S.stats["failed"] += 1
                print("job failed", key, val, flush=True)


def start_workers():
    import torch
    n = max(1, torch.cuda.device_count())
    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    S.load = [0.0] * n
    S.fast_load = [0.0] * n
    for g in range(n):
        q = ctx.Queue()
        from worker import run_worker
        p = ctx.Process(target=run_worker, args=(g, MODEL_PATH, q, out_q, TAR_DIR, MAX_ROWS_TOKENS), daemon=True)
        p.start()
        S.workers.append((p, q))
    threading.Thread(target=_listen, args=(out_q, n), daemon=True).start()


@app.on_event("startup")
def _startup():
    os.makedirs(TAR_DIR, exist_ok=True)
    global TOKENIZE
    TOKENIZE = ProcessPoolExecutor(max_workers=int(os.environ.get("SOUP_TOKENIZE_PROCS", "3")),
                                   mp_context=mp.get_context("spawn"), initializer=_proc_init,
                                   initargs=(MODEL_PATH,))
    for f in [TOKENIZE.submit(_proc_init, MODEL_PATH) for _ in range(6)]:  # warm every pool process
        f.result()
    start_workers()


def _auth(job_id, request):
    h = request.headers.get("authorization", "")
    tok = h[7:].strip() if h.lower().startswith("bearer ") else ""
    with S.lock:
        j = S.jobs.get(job_id)
    if j is None or not tok or not hmac.compare_digest(tok.encode(), j["token"].encode()):
        return None
    return j


_FMT_PROC = None


def _proc_init(model_path):
    global _FMT_PROC
    _FMT_PROC = Formatter(model_path)


def _encode(spec):
    return _FMT_PROC.encode_job(spec)


@app.post("/v1/jobs")
async def post_job(request: Request):
    try:
        body = await request.json()
        spec = validate(body)
    except (BadJob, ValueError, json.JSONDecodeError):
        S.stats["rejected"] += 1
        return JSONResponse({"error": "invalid job"}, status_code=400)
    now = time.time()
    jid = secrets.token_hex(12)
    token = secrets.token_hex(24)
    # Answer right away: the harness posts jobs one after another and counts time from the arrival moment, so
    # tokenisation (chat template, ~0.5 s per job) runs in a process pool after the response.
    cost = _cost_estimate(spec)
    fast = spec["tier"] == "fast"
    # own estimate of the fast deadline: max(60 s, 3 x an optimistic single-job time); the harness ignores it
    deadline = now + (max(FAST_DEADLINE_S, 3 * cost / BASELINE_TOK_S) if fast else BATCH_WINDOW_S)
    with S.lock:
        # fast jobs go to the GPU with the least fast work (they preempt batch work there), batch to the least loaded
        key = (lambda g: (S.fast_load[g], S.load[g])) if fast else (lambda g: S.load[g])
        gpu = min(range(len(S.load)), key=key)
        S.load[gpu] += cost
        if fast:
            S.fast_load[gpu] += cost
        S.jobs[jid] = {"token": token, "tier": spec["tier"], "status": "queued", "done_steps": 0,
                       "total_steps": None, "loss": None, "done_at": None, "tar": None, "gpu": gpu, "cost": cost,
                       "fast": fast, "arrival": now}
        S.stats["posted"] += 1
    spec["_arrival"], spec["_deadline"] = now, deadline
    fut = TOKENIZE.submit(_encode, spec)
    fut.add_done_callback(lambda f, jid=jid, spec=spec, gpu=gpu: _dispatch(jid, spec, gpu, f))
    return {"job_id": jid, "token": token, "tier": spec["tier"], "deadline": deadline}


def _cost_estimate(spec):
    """Rough token count without tokenising (~3.5 chars per token, capped by max_len) for GPU balancing."""
    ml = spec["train"]["max_len"]
    n = sum(min(ml, 16 + (len(r["instruction"]) + len(r.get("input", "")) + len(r["output"])) / 3.5)
            for r in spec["examples"])
    return float(n) * spec["train"]["epochs"]


def _dispatch(jid, spec, gpu, fut):
    try:
        ex = fut.result()
    except Exception as e:  # should not happen for a validated job; report instead of hanging
        with S.lock:
            j = S.jobs[jid]
            j["status"], j["done_at"] = "failed", time.time()
            S.load[gpu] -= j["cost"]
            if j["fast"]:
                S.fast_load[gpu] -= j["cost"]
            S.stats["failed"] += 1
        print("tokenisation failed", jid, repr(e), flush=True)
        return
    spec.pop("examples", None)
    S.workers[gpu][1].put((jid, spec, ex))


@app.get("/v1/jobs/{job_id}")
def get_job(job_id: str, request: Request):
    j = _auth(job_id, request)
    if j is None:
        return NOT_FOUND
    return {"status": j["status"], "done_steps": j["done_steps"], "total_steps": j["total_steps"],
            "loss": j["loss"], "done_at": j["done_at"]}


@app.get("/v1/jobs/{job_id}/adapter")
def get_adapter(job_id: str, request: Request):
    j = _auth(job_id, request)
    if j is None:
        return NOT_FOUND
    if j["status"] != "done" or not j["tar"]:
        return JSONResponse({"error": "not ready", "status": j["status"]}, status_code=409)
    with open(j["tar"], "rb") as f:
        data = f.read()
    return Response(data, media_type="application/x-tar")


@app.get("/v1/stats")
def stats():
    if not S.ready:
        return JSONResponse({"ready": False}, status_code=503)
    with S.lock:
        by = {}
        for j in S.jobs.values():
            by[j["status"]] = by.get(j["status"], 0) + 1
        return {"ready": True, "jobs": by, "gpu_load_tokens": S.load,
                **{k: v for k, v in S.stats.items()}}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
