"""GPU micro-benchmark of one shared iteration: tiny-like (many adapters, 1-2 rows each) and burst-like loads.

Usage: python tests/bench.py   (prints ms/iteration and tokens/s for SOUP_GROUPED=0 and 1)
"""
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import engine as E  # noqa: E402

ALL = list(E.TARGETS)


def make_jobs(eng, n_jobs, bs, n_ex, L, r, seed=0):
    rng = random.Random(seed)
    jobs = []
    for k in range(n_jobs):
        ex = []
        for _ in range(n_ex):
            n = rng.randint(L // 2, L)
            ids = [rng.randrange(1000, 100000) for _ in range(n)]
            lab = [-100] * (n // 3) + ids[n // 3:]
            ex.append((ids, lab, sum(1 for x in lab[1:] if x != -100)))
        spec = {"tier": "batch", "lora": {"r": r, "alpha": 2 * r, "targets": ALL},
                "train": {"lr": 1e-4, "epochs": 1, "batch_size": bs, "max_len": L, "seed": k},
                "_arrival": 0, "_deadline": 0}
        jobs.append(eng.new_job(f"b{k}", spec, ex))
    return jobs


def bench(eng, name, n_jobs, bs, L, r, budget, iters=8):
    try:
        _bench(eng, name, n_jobs, bs, L, r, budget, iters)
    except torch.cuda.OutOfMemoryError:
        print(f"{name}: OOM", flush=True)
        torch.cuda.empty_cache()


def _bench(eng, name, n_jobs, bs, L, r, budget, iters):
    res = {}
    torch.cuda.reset_peak_memory_stats()
    for grouped in (False, True):
        eng.grouped = grouped
        jobs = make_jobs(eng, n_jobs, bs, bs * (iters + 3), L, r)
        for _ in range(2):
            eng.iterate(jobs, budget)
        torch.cuda.synchronize()
        t0 = time.time()
        toks = 0
        for _ in range(iters):
            items = eng.plan(jobs, budget)
            toks += sum(len(j.examples[i][0]) for j, idxs in items for i in idxs)
            eng.iterate(jobs, budget)
        torch.cuda.synchronize()
        dt = (time.time() - t0) / iters
        res[grouped] = dt
        print(f"{name:28s} grouped={int(grouped)}  {dt * 1000:7.1f} ms/iter  {toks / iters / dt:8.0f} tok/s  "
              f"mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        del jobs
        torch.cuda.empty_cache()
    print(f"{name:28s} speedup x{res[False] / res[True]:.2f}", flush=True)


def profile(eng, n_jobs, bs, L, r):
    from torch.profiler import profile as prof, ProfilerActivity
    jobs = make_jobs(eng, n_jobs, bs, bs * 6, L, r)
    for _ in range(2):
        eng.iterate(jobs, 12288)
    torch.cuda.synchronize()
    with prof(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        eng.iterate(jobs, 12288)
        torch.cuda.synchronize()
    print(f"profile: {n_jobs} jobs bs{bs} L{L} r{r}", flush=True)
    print(p.key_averages().table(sort_by="cuda_time_total", row_limit=22, max_name_column_width=60), flush=True)
    del jobs
    torch.cuda.empty_cache()


def main():
    from huggingface_hub import snapshot_download
    eng = E.Engine(snapshot_download("Qwen/Qwen3-0.6B"), "cuda:0", max_rows_tokens=int(os.environ.get("ROWS", 3072)))
    profile(eng, 8, 8, 512, 16)
    bench(eng, "tiny 32 adapters r8 bs1 L256", 32, 1, 256, 8, 12288)
    bench(eng, "tiny 16 adapters r16 bs2 L256", 16, 2, 256, 16, 12288)
    bench(eng, "burst 8 adapters bs8 L512", 8, 8, 512, 16, 12288)
    bench(eng, "single bs8 L512", 1, 8, 512, 16, 12288)


if __name__ == "__main__":
    main()
