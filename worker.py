"""GPU worker process: owns one Engine, receives tokenised jobs, runs shared iterations, reports progress."""
import os
import queue
import threading
import time
import traceback

# Memory: adapters are capped by count; weights + AdamW states of an r=16 all-linear adapter take ~160 MB.
MAX_ACTIVE_PARAM_BYTES = 3.0e9
ITER_TOKENS = 12288          # tokens per shared iteration when no fast job is pressed for time
MIN_ITER_TOKENS = 1024


def adapter_bytes(spec, dims, n_layers):
    r = spec["lora"]["r"]
    per = sum((dims[t][0] + dims[t][1]) * r for t in spec["lora"]["targets"]) * n_layers
    return per * 4 * 4  # weight + grad + 2 Adam moments, fp32


def run_worker(gpu, model_path, in_q, out_q, tar_dir, max_rows_tokens):
    try:
        _run(gpu, model_path, in_q, out_q, tar_dir, max_rows_tokens)
    except Exception:
        out_q.put(("fatal", gpu, traceback.format_exc()))
        raise


def _run(gpu, model_path, in_q, out_q, tar_dir, max_rows_tokens):
    import torch
    from engine import Engine
    dev = f"cuda:{gpu}" if torch.cuda.is_available() else "cpu"
    if dev.startswith("cuda"):
        torch.cuda.set_device(gpu)
    eng = Engine(model_path, dev, max_rows_tokens=max_rows_tokens)
    model_name = os.environ.get("SOUP_MODEL_NAME", "Qwen/Qwen3-0.6B")
    _warmup(eng)
    out_q.put(("ready", gpu, None))

    waiting, active = [], []   # waiting: _Pending jobs not yet materialised on the GPU
    rate = None                # tokens / second, EMA
    exporter = _Exporter(out_q, tar_dir, model_name)

    while True:
        block = not active and not waiting
        try:
            while True:
                msg = in_q.get(timeout=0.5) if block else in_q.get_nowait()
                block = False
                if msg is None:
                    exporter.close()
                    return
                jid, spec, ex = msg
                waiting.append(_Pending(jid, spec, ex))
        except queue.Empty:
            pass
        if not active and not waiting:
            continue
        now = time.time()
        r = rate or DEFAULT_RATE
        # admit waiting jobs by priority while adapter memory allows (fast jobs always admitted)
        waiting.sort(key=lambda p: priority(p, now, r))
        used = sum(j.param_bytes for j in active)
        still = []
        for p in waiting:
            need = adapter_bytes(p.spec, eng.dims, eng.n_layers)
            if p.tier == "fast" or used + need <= MAX_ACTIVE_PARAM_BYTES or not active:
                j = eng.new_job(p.id, p.spec, p.ex)
                j.param_bytes = need
                active.append(j)
                used += need
                out_q.put(("running", j.id, (0, j.total_steps, None)))
            else:
                still.append(p)
        waiting = still
        active.sort(key=lambda j: priority(j, now, r))
        budget = _budget(active, r, now)
        t0 = time.time()
        try:
            stepped, finished = eng.iterate(active, budget)
        except torch.cuda.OutOfMemoryError:
            eng.reset_iteration(active)
            torch.cuda.empty_cache()
            eng.max_rows_tokens = max(512, eng.max_rows_tokens * 3 // 4)
            out_q.put(("log", gpu, f"OOM: max_rows_tokens -> {eng.max_rows_tokens}"))
            continue
        dt = time.time() - t0
        if eng.last_tokens >= 1024 and dt > 0:  # small iterations are overhead-bound, keep them out of the rate
            rate = eng.last_tokens / dt if rate is None else 0.8 * rate + 0.2 * eng.last_tokens / dt
        for j in stepped:
            out_q.put(("progress", j.id, (j.cur, j.total_steps, j.last_loss)))
        for j in finished:
            active.remove(j)
            exporter.submit(j)


DEFAULT_RATE = 1500.0      # tokens/s before the first measurement
URGENT_MARGIN_S = 45.0     # a batch job whose slack minus its own remaining time is below this goes first (EDF)


class _Pending:
    """A job not yet materialised on the GPU."""

    def __init__(self, jid, spec, ex):
        self.id, self.spec, self.ex = jid, spec, ex
        self.tier, self.deadline = spec["tier"], spec["_deadline"]
        self.work = sum(len(e[0]) for e in ex) * spec["train"]["epochs"]

    def remaining_tokens(self):
        return self.work


def priority(j, now, rate):
    """Lower runs first. Fast: earliest deadline. Batch: urgent-but-feasible by deadline, then shortest remaining
    work first (maximises jobs on time under overload), then jobs that cannot make their window anyway."""
    if j.tier == "fast":
        return (0, j.deadline)
    need = j.remaining_tokens() / rate
    slack = j.deadline - now
    if slack < need:
        return (3, need)
    if slack - need < URGENT_MARGIN_S:
        return (1, j.deadline)
    return (2, need)


def _budget(active, rate, now):
    """Tokens of the next iteration. A fast job makes one step per iteration, so the iteration must be short enough
    for its remaining steps to fit before its deadline; batch work only fills what is left of that budget."""
    b = ITER_TOKENS
    for j in active:
        if j.tier != "fast" or j.done:
            continue
        steps_left = j.total_steps - j.cur
        slack = max(j.deadline - now, 1.0)
        b = min(b, int(0.7 * rate * slack / steps_left))
    return max(MIN_ITER_TOKENS, b)


class _Exporter:
    """Serialises finished adapters off the training loop (weights are copied to CPU first)."""

    def __init__(self, out_q, tar_dir, model_name):
        self.out_q, self.tar_dir, self.model_name = out_q, tar_dir, model_name
        self.q = queue.Queue()
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def submit(self, job):
        for p in job.plist:
            p.grad = None
        job.opt = None
        for k, (A, B) in job.params.items():
            job.params[k] = (A.detach().cpu(), B.detach().cpu())
        job.plist = []
        self.q.put(job)

    def _loop(self):
        while True:
            job = self.q.get()
            if job is None:
                return
            try:
                data = job.export_tar(self.model_name)
                path = os.path.join(self.tar_dir, f"{job.id}.tar")
                with open(path + ".tmp", "wb") as f:
                    f.write(data)
                os.replace(path + ".tmp", path)
                self.out_q.put(("done", job.id, (job.total_steps, job.total_steps, job.last_loss, path)))
            except Exception:
                self.out_q.put(("failed", job.id, traceback.format_exc()))

    def close(self):
        self.q.put(None)
        self.th.join(timeout=30)


def _warmup(eng):
    """A few iterations on synthetic jobs so kernels and allocator are warm before readiness."""
    import random
    rng = random.Random(0)
    jobs = []
    for k, (r, n, L) in enumerate([(16, 16, 512), (8, 32, 128), (64, 8, 1024)]):
        ex = []
        for _ in range(n):
            ids = [rng.randrange(1000, 100000) for _ in range(L)]
            lab = [-100] * (L // 3) + ids[L // 3:]
            ex.append((ids, lab, sum(1 for x in lab[1:] if x != -100)))
        spec = {"tier": "batch", "lora": {"r": r, "alpha": 2 * r, "targets": ["q_proj", "k_proj", "v_proj", "o_proj",
                                                                                "gate_proj", "up_proj", "down_proj"]},
                "train": {"lr": 1e-4, "epochs": 1, "batch_size": 4, "max_len": L, "seed": k},
                "_arrival": 0, "_deadline": 0}
        jobs.append(eng.new_job(f"warm{k}", spec, ex))
    import torch
    # Memory probe: hold a buffer as large as the adapter-state cap, then run full buckets; on OOM shrink the bucket.
    reserve = torch.empty(int(MAX_ACTIVE_PARAM_BYTES), dtype=torch.uint8, device=eng.device) if eng.cuda else None
    while True:
        try:
            for _ in range(3):
                eng.iterate(jobs, ITER_TOKENS)
            break
        except torch.cuda.OutOfMemoryError:
            eng.reset_iteration(jobs)
            torch.cuda.empty_cache()
            if eng.max_rows_tokens <= 512:
                raise
            eng.max_rows_tokens = eng.max_rows_tokens * 3 // 4
            print(f"warmup OOM: max_rows_tokens -> {eng.max_rows_tokens}", flush=True)
    del jobs, reserve
    if eng.cuda:
        torch.cuda.synchronize()
        print(f"warmup ok: max_rows_tokens {eng.max_rows_tokens}, peak "
              f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        torch.cuda.empty_cache()
