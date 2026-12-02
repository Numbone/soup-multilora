"""Local quality check without the HTTP service: open-seed jobs trained together in shared iterations,
scored with the harness's own eval code against the baseline's mean loss (reference.json).

Usage: KIT=../kit python tests/local_quality.py --jobs ti-00,ti-01,st-00 [--device mps] [--half]
"""
import argparse
import json
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
KIT = os.path.abspath(os.environ.get("KIT", os.path.join(HERE, "..", "kit")))
sys.path.insert(0, KIT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--half", action="store_true", help="fp16 base + autocast, as on T4")
    ap.add_argument("--budget", type=int, default=12288)
    args = ap.parse_args()
    if args.half:
        os.environ["SOUP_HALF"] = "1"
    import torch
    import soup_ref as S
    from huggingface_hub import snapshot_download
    from engine import Engine
    from data import Formatter
    model = snapshot_download(S.MODEL)
    ref = json.load(open(os.path.join(KIT, "reference.json")))
    want = args.jobs.split(",")
    sc = S.build_scenarios(S.load_dolly(), S.Fitter(model), False, seed=ref["seed"])
    jobs = {j["job_id"]: j for js in sc.values() for j in js if j["job_id"] in want}
    fmt = Formatter(model)
    eng = Engine(model, args.device, max_rows_tokens=4096)
    active = []
    for jid in want:
        j = jobs[jid]
        spec = {"tier": j["tier"], "lora": j["lora"], "train": j["train"], "_arrival": 0, "_deadline": 0}
        active.append(eng.new_job(jid, spec, fmt.encode_job({**spec, "examples": j["examples"]})))
        print(jid, j["tier"], j["lora"]["r"], j["lora"]["targets"][:2], j["train"], "n", len(j["examples"]),
              "steps", active[-1].total_steps, flush=True)
    t0, it = time.time(), 0
    out_dir = tempfile.mkdtemp(prefix="lq-")
    left = list(active)
    while left:
        stepped, finished = eng.iterate(left, args.budget)
        it += 1
        for j in finished:
            left.remove(j)
            d = os.path.join(out_dir, j.id)
            os.makedirs(d)
            import io
            import tarfile
            with tarfile.open(fileobj=io.BytesIO(j.export_tar(S.MODEL))) as tf:
                tf.extractall(d)
            print(f"  {j.id} done after {it} iters, {time.time() - t0:.0f}s, last loss {j.last_loss:.3f}, "
                  f"retries {j.retries}, scale {j.loss_scale:g}", flush=True)
        if it % 20 == 0:
            print(f"  iter {it} {time.time() - t0:.0f}s " + " ".join(f"{j.id}:{j.cur}/{j.total_steps}" for j in left),
                  flush=True)
    del eng
    if args.device == "mps":
        torch.mps.empty_cache()
    items = [{"key": jid, "dir": os.path.join(out_dir, jid), "val": jobs[jid]["val"],
              "max_len": jobs[jid]["train"]["max_len"]} for jid in want]
    res_path = os.path.join(out_dir, "eval.json")
    S.eval_worker(0, items, model, res_path)
    ev = json.load(open(res_path))
    deltas = []
    for jid in want:
        rj = ref["jobs"][jid]
        rm = sum(rj["loss_seeds"]) / len(rj["loss_seeds"])
        spread = max(rj["loss_seeds"]) - min(rj["loss_seeds"])
        loss = ev[jid].get("loss")
        d = loss - rm
        deltas.append(d)
        print(f"{jid}: loss {loss:.4f}  ref_mean {rm:.4f}  delta {d:+.4f}  (ref seed spread {spread:.4f}, "
              f"base {rj['base_loss']:.3f})")
    print(f"mean delta {sum(deltas) / len(deltas):+.4f}  max {max(deltas):+.4f}  (gate: mean <= 0.01, max <= 0.10)")


if __name__ == "__main__":
    main()
