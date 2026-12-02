"""Job validation and Soup-identical formatting (soup_cli.data.formats + build_assistant_only_labels)."""
from engine import TARGETS


class BadJob(ValueError):
    pass


def _num(x, lo, hi, kind=float):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise BadJob("not a number")
    if kind is int and int(x) != x:
        raise BadJob("not an integer")
    if not (lo <= x <= hi):
        raise BadJob("out of range")
    return kind(x)


def validate(body):
    """Returns a normalised spec or raises BadJob."""
    if not isinstance(body, dict):
        raise BadJob("body")
    tier = body.get("tier")
    if tier not in ("fast", "batch"):
        raise BadJob("tier")
    lo, tr, ex = body.get("lora"), body.get("train"), body.get("examples")
    if not isinstance(lo, dict) or not isinstance(tr, dict) or not isinstance(ex, list) or not ex:
        raise BadJob("lora/train/examples")
    r = _num(lo.get("r"), 1, 256, int)
    alpha = _num(lo.get("alpha", 2 * r), 1e-6, 1e6)
    tg = lo.get("targets")
    if not isinstance(tg, list) or not tg or any(t not in TARGETS for t in tg):
        raise BadJob("targets")
    train = {"lr": _num(tr.get("lr"), 1e-8, 1e-2), "epochs": _num(tr.get("epochs", 1), 1, 20, int),
             "batch_size": _num(tr.get("batch_size"), 1, 512, int), "max_len": _num(tr.get("max_len"), 16, 8192, int),
             "seed": _num(tr.get("seed", 0), -(1 << 63), (1 << 63) - 1, int)}
    rows = []
    for e in ex:
        if not isinstance(e, dict):
            raise BadJob("example")
        ins, out, inp = e.get("instruction"), e.get("output"), e.get("input")
        if not isinstance(ins, str) or not isinstance(out, str) or (inp is not None and not isinstance(inp, str)):
            raise BadJob("example fields")
        row = {"instruction": ins, "output": out}
        if inp:
            row["input"] = inp
        rows.append(row)
    if len(rows) > 100000:
        raise BadJob("too many examples")
    return {"tier": tier, "lora": {"r": r, "alpha": alpha, "targets": sorted(set(tg), key=TARGETS.index)},
            "train": train, "examples": rows}


class Formatter:
    def __init__(self, model_path):
        from transformers import AutoTokenizer
        from soup_cli.data.formats import format_to_messages
        from soup_cli.data.loss_mask import build_assistant_only_labels
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.fmt, self.lab = format_to_messages, build_assistant_only_labels

    def encode(self, row, max_len):
        """-> (input_ids, labels, n_target_tokens) with the causal shift already accounted for in the count."""
        m = self.fmt(row, "alpaca")
        out = self.lab(m["messages"], self.tok, max_length=max_len)
        ids, lab = list(out["input_ids"]), list(out["labels"])
        return ids, lab, sum(1 for x in lab[1:] if x != -100)

    def encode_job(self, spec):
        ml = spec["train"]["max_len"]
        return [self.encode(r, ml) for r in spec["examples"]]
