"""CPU checks of the engine against PEFT: same loss, gradients isolated between adapters, adapter loads in PEFT."""
import io
import os
import sys
import tarfile
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import Engine  # noqa: E402
from data import Formatter  # noqa: E402

MODEL = os.environ.get("SOUP_MODEL_PATH")


def spec(r, targets, seed, bs=2):
    return {"tier": "batch", "lora": {"r": r, "alpha": 2 * r, "targets": targets},
            "train": {"lr": 2e-4, "epochs": 1, "batch_size": bs, "max_len": 128, "seed": seed}}


ROWS_A = [{"instruction": "Name a color.", "output": "Blue is a color."},
          {"instruction": "What is 2+2?", "input": "math", "output": "It is 4."}]
ROWS_B = [{"instruction": "Say hi", "output": "Hello there, friend!"},
          {"instruction": "Capital of France?", "output": "Paris."}]


def peft_loss(model_path, adapter_dir, rows, fmt):
    from transformers import AutoModelForCausalLM
    from peft import PeftModel
    import torch.nn.functional as F
    base = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32)
    m = PeftModel.from_pretrained(base, adapter_dir).eval()
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for r in rows:
            ids, lab, _ = fmt.encode(r, 128)
            lg = m(input_ids=torch.tensor([ids])).logits[0, :-1]
            t = torch.tensor(lab[1:])
            tot += F.cross_entropy(lg, t, ignore_index=-100, reduction="sum").item()
            cnt += int((t != -100).sum())
    return tot / cnt


def main():
    torch.manual_seed(0)
    fmt = Formatter(MODEL)
    eng = Engine(MODEL, "cpu", max_rows_tokens=4096)
    exA = [fmt.encode(r, 128) for r in ROWS_A]
    exB = [fmt.encode(r, 128) for r in ROWS_B]
    allt = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    # 1) adapter A alone vs A next to B: identical A update (isolation)
    # gradients (before the optimizer) of A alone vs A beside a garbage neighbour with a different rank/targets
    import random
    rng = random.Random(0)
    garbage = [([rng.randrange(1000, 150000) for _ in range(len(x))], [-100] * 5 + [7] * (len(x) - 5), len(x) - 6)
               for x, _, _ in exB]
    a1 = eng.new_job("a1", spec(8, allt, 1), exA)
    for p in a1.plist[1::2]:
        p.data.normal_(0, 0.01)  # non-zero B so that A gets gradients too
    eng._forward_backward([(a1, 0), (a1, 1)])
    g1 = [p.grad.clone() for p in a1.plist]
    a2 = eng.new_job("a2", spec(8, allt, 1), exA)
    for p, q in zip(a2.plist, a1.plist):
        p.data.copy_(q.data)
    b2 = eng.new_job("b2", spec(16, ["q_proj", "v_proj"], 2), garbage)
    eng._forward_backward([(a2, 0), (b2, 0), (a2, 1), (b2, 1)])
    rel = max(((p.grad - g).norm() / g.norm().clamp_min(1e-12)).item() for p, g in zip(a2.plist, g1))
    print("isolation: max relative grad diff", rel)
    assert rel < 1e-4, rel
    # same rank/targets/row count -> neighbour shares the batched matmul run; grads must still be isolated
    a3g = eng.new_job("a3g", spec(8, allt, 1), exA)
    for p, q in zip(a3g.plist, a1.plist):
        p.data.copy_(q.data)
    c2 = eng.new_job("c2", spec(8, allt, 5), garbage)
    for p in c2.plist[1::2]:
        p.data.normal_(0, 1.0)  # large B: the neighbour's deltas are big
    segs_seen = []
    orig = eng._runs
    eng._runs = lambda segs, name: (lambda r: (segs_seen.append(max(len(x[2]) for x in r)), r)[1])(orig(segs, name))
    eng._forward_backward([(a3g, 0), (c2, 0), (a3g, 1), (c2, 1)])
    eng._runs = orig
    assert max(segs_seen) == 2, segs_seen  # really grouped
    rel = max(((p.grad - g).norm() / g.norm().clamp_min(1e-12)).item() for p, g in zip(a3g.plist, g1))
    print("isolation (grouped run): max relative grad diff", rel)
    assert rel < 1e-4, rel
    # grouped vs per-segment path: same gradients (summation order differs: fp32 rounding only)
    gc = [p.grad.clone() for p in c2.plist]
    ga = [p.grad.clone() for p in a3g.plist]
    for p in a3g.plist + c2.plist:
        p.grad = None
    eng.grouped = False
    eng._forward_backward([(a3g, 0), (c2, 0), (a3g, 1), (c2, 1)])
    eng.grouped = True
    rel_a = max(((p.grad - g).norm() / g.norm().clamp_min(1e-12)).item() for p, g in zip(a3g.plist, ga))
    rel_c = max(((p.grad - g).norm() / g.norm().clamp_min(1e-12)).item() for p, g in zip(c2.plist, gc))
    print("grouped vs loop: max relative grad diff, normal adapter", rel_a, "| garbage adapter with B~N(0,1)", rel_c)
    assert rel_a < 1e-4, rel_a
    assert rel_c < 1e-2, rel_c  # exploding activations amplify fp32 reordering
    # right padding without a mask: rows of different length in one bucket == each row alone (no padding)
    assert len(exA[0][0]) != len(exA[1][0])
    p1 = eng.new_job("p1", spec(8, allt, 1), exA)
    for p, q in zip(p1.plist, a1.plist):
        p.data.copy_(q.data)
    eng._forward_backward([(p1, 0)])
    eng._forward_backward([(p1, 1)])
    rel = max(((p.grad - g).norm() / g.norm().clamp_min(1e-12)).item() for p, g in zip(p1.plist, g1))
    print("padded bucket vs unpadded rows: max relative grad diff", rel)
    assert rel < 1e-4, rel
    # full iteration bookkeeping
    a1.reset_step(); a2.reset_step(); b2.reset_step()
    eng.iterate([a2, b2], 10 ** 6)
    assert a2.cur == 1 and b2.cur == 1
    # 2) loss reported by the engine before the step = PEFT loss of the untrained adapter (B=0 => base loss)
    # 3) train A a few extra steps, export, load with PEFT, compare loss with the engine's own forward
    a3 = eng.new_job("a3", dict(spec(8, allt, 3, bs=1)), exA)
    while not a3.done:
        eng.iterate([a3], 10 ** 6)
    data = a3.export_tar("Qwen/Qwen3-0.6B")
    with tarfile.open(fileobj=io.BytesIO(data)) as tf:
        names = sorted(tf.getnames())
        assert names == ["adapter_config.json", "adapter_model.safetensors"], names
        d = tempfile.mkdtemp()
        tf.extractall(d)
    l_peft = peft_loss(MODEL, d, ROWS_A, fmt)
    # engine forward loss with the trained adapter
    a4 = eng.new_job("a4", spec(8, allt, 3, bs=2), exA)
    for k in a4.params:
        a4.params[k][0].data.copy_(a3.params[k][0].data)
        a4.params[k][1].data.copy_(a3.params[k][1].data)
    a4.loss_scale = 1.0
    eng.iterate([a4], 10 ** 6)
    print("peft loss", l_peft, "engine loss", a4.last_loss)
    assert abs(l_peft - a4.last_loss) < 1e-3
    print("OK")


if __name__ == "__main__":
    main()


def test_fused_ce():
    import torch.nn.functional as F
    from engine import FusedLinearCE
    torch.manual_seed(0)
    h = torch.randn(37, 16, dtype=torch.float64, requires_grad=True)
    w = torch.randn(50, 16, dtype=torch.float64)
    t = torch.randint(0, 50, (37,))
    wt = torch.rand(37, dtype=torch.float64)
    loss, ce = FusedLinearCE.apply(h, w, t, wt, 8)
    loss.backward()
    g1 = h.grad.clone()
    h.grad = None
    ref = (F.cross_entropy(h @ w.t(), t, reduction="none") * wt).sum()
    ref.backward()
    # logits are upcast to fp32 inside (as in the baseline), so compare at fp32 precision
    assert torch.allclose(loss, ref, rtol=1e-5) and torch.allclose(g1, h.grad, atol=1e-5), (g1 - h.grad).abs().max()
    print("fused CE == autograd CE")


if __name__ == "__main__":
    test_fused_ce()
