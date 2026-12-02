"""Multi-LoRA training engine: one frozen base model per GPU, many adapters trained in shared iterations.

Every row of a forward pass belongs to exactly one adapter. Each target linear adds its LoRA delta per contiguous
row segment, so an adapter's parameters only ever see the rows of its own job. Loss is normalised per adapter
(mean over the answer tokens of that adapter's step), each adapter has its own fp16 loss scale, its own inf check,
its own gradient clipping and its own AdamW.
"""
import io
import json
import math
import os
import tarfile
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")
TARGETS = ATTN + MLP

INIT_SCALE = 2.0 ** 15
MAX_SCALE = 2.0 ** 16
GROWTH_INTERVAL = 100
CE_CHUNK = 512


class MultiLoRALinear(nn.Module):
    """A frozen linear plus per-row-segment LoRA deltas. `segs` is set by the engine before every forward."""

    def __init__(self, base: nn.Linear):
        super().__init__()
        self.base = base
        self.segs = ()  # runs: [(row0, row1, k, [A], [B], scaling)]; k adapters with equal rank and row count

    @staticmethod
    def _down(xs, k, As):
        """xs @ A^T per adapter -> [k, rows*L, r] (k > 1: zero-copy view of equal-sized row blocks + bmm)."""
        if k == 1:
            return F.linear(xs, As[0].to(xs.dtype)).reshape(1, -1, As[0].shape[0])
        # Batch elements never mix, so one adapter's values (even inf) cannot reach another's rows.
        A = torch.stack([a.to(xs.dtype) for a in As])          # [k, r, in]
        return torch.bmm(xs.reshape(k, -1, xs.shape[-1]), A.transpose(1, 2))

    @staticmethod
    def _up_t(Bs, s, dtype):
        """(s * B)^T stacked: [k, r, out]; the LoRA scale is folded into the small B instead of the big output."""
        return torch.stack([(b * s).to(dtype) for b in Bs]).transpose(1, 2)

    def forward(self, x):
        y = self.base(x)
        segs = self.segs
        if not segs:
            return y
        n, out = x.shape[0], y.shape[-1]
        if len(segs) == 1 and segs[0][0] == 0 and segs[0][1] == n:
            # one run covers every row: fuse the add into the second matmul (no extra pass over y)
            _, _, k, As, Bs, s = segs[0]
            t = self._down(x, k, As)
            yk = y.reshape(k, -1, out)
            return torch.baddbmm(yk, t, self._up_t(Bs, s, x.dtype)).reshape(y.shape)
        # several runs: build the delta block by block (zeros for rows of adapters without this module), one add.
        # Out-of-place on purpose: in-place slice adds make autograd copy the whole output per slice.
        parts, pos = [], 0
        for r0, r1, k, As, Bs, s in segs:
            if r0 > pos:
                parts.append(y.new_zeros((r0 - pos,) + y.shape[1:]))
            xs = x[r0:r1]
            d = torch.bmm(self._down(xs, k, As), self._up_t(Bs, s, x.dtype))
            parts.append(d.reshape(xs.shape[:-1] + (out,)))
            pos = r1
        if pos < n:
            parts.append(y.new_zeros((n - pos,) + y.shape[1:]))
        return y + torch.cat(parts)


class AdapterJob:
    """Training state of one job: its LoRA weights, optimizer, step plan and fp16 loss scale."""

    def __init__(self, jid, spec, examples, n_layers, dims, device):
        lo, tr = spec["lora"], spec["train"]
        self.id = jid
        self.tier = spec["tier"]
        self.arrival = spec.get("_arrival", time.time())
        self.deadline = spec.get("_deadline", self.arrival + 360)
        self.r, self.alpha = int(lo["r"]), float(lo["alpha"])
        self.scaling = self.alpha / self.r
        self.targets = [t for t in TARGETS if t in lo["targets"]]
        self.lr, self.bs, self.epochs = float(tr["lr"]), int(tr["batch_size"]), int(tr["epochs"])
        self.seed = int(tr["seed"])
        self.examples = examples  # [(input_ids, labels, n_label_tokens)]
        g = torch.Generator().manual_seed(self.seed)
        # PEFT default init: A kaiming-uniform(a=sqrt(5)), B zeros; fp32 master weights.
        self.params = {}
        for layer in range(n_layers):
            for name in self.targets:
                fin, fout = dims[name]
                A = torch.empty(self.r, fin)
                nn.init.kaiming_uniform_(A, a=math.sqrt(5), generator=g)
                B = torch.zeros(fout, self.r)
                self.params[(layer, name)] = (nn.Parameter(A.to(device)), nn.Parameter(B.to(device)))
        self.plist = [p for ab in self.params.values() for p in ab]
        self.opt = torch.optim.AdamW(self.plist, lr=self.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01,
                                     foreach=True)
        # step plan: a fresh permutation each epoch, the last step of an epoch takes the remainder
        n = len(examples)
        self.steps = []
        for _ in range(self.epochs):
            perm = torch.randperm(n, generator=g).tolist()
            self.steps += [perm[i:i + self.bs] for i in range(0, n, self.bs)]
        self.total_steps = len(self.steps)
        self.step_lens = [sum(len(examples[i][0]) for i in st) for st in self.steps]  # padded-free tokens per step
        self.cur = 0  # index of the current step
        self.pos = 0  # examples of the current step already processed
        self.loss_scale = INIT_SCALE
        self.good_steps = 0
        self.step_loss_sum = None  # tensor: sum of CE over the current step's tokens
        self.last_loss = None
        self.retries = 0
        self.t_start = None

    @property
    def done(self):
        return self.cur >= self.total_steps

    def remaining_tokens(self):
        if self.done:
            return 0
        cur = self.steps[self.cur]
        return sum(self.step_lens[self.cur + 1:]) + sum(len(self.examples[i][0]) for i in cur[self.pos:])

    def step_tokens(self):
        return max(1, sum(self.examples[i][2] for i in self.steps[self.cur]))

    def remaining_in_step(self):
        return self.steps[self.cur][self.pos:]

    def reset_step(self):
        self.pos = 0
        self.step_loss_sum = None
        for p in self.plist:
            p.grad = None

    def export_tar(self, model_name):
        """tar with exactly adapter_config.json and adapter_model.safetensors, PEFT naming."""
        from safetensors.torch import save as st_save
        sd = {}
        for (layer, name), (A, B) in self.params.items():
            blk = "self_attn" if name in ATTN else "mlp"
            pre = f"base_model.model.model.layers.{layer}.{blk}.{name}"
            sd[f"{pre}.lora_A.weight"] = A.detach().float().cpu().contiguous()
            sd[f"{pre}.lora_B.weight"] = B.detach().float().cpu().contiguous()
        cfg = lora_config_dict(self.r, self.alpha, self.targets, model_name)
        files = {"adapter_config.json": json.dumps(cfg, indent=2).encode(),
                 "adapter_model.safetensors": st_save(sd, metadata={"format": "pt"})}
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            for fn, data in files.items():
                ti = tarfile.TarInfo(fn)
                ti.size = len(data)
                ti.mtime = int(time.time())
                tf.addfile(ti, io.BytesIO(data))
        return buf.getvalue()


def lora_config_dict(r, alpha, targets, model_name):
    from peft import LoraConfig
    d = LoraConfig(r=r, lora_alpha=alpha, target_modules=list(targets), lora_dropout=0.0, bias="none",
                   task_type="CAUSAL_LM", base_model_name_or_path=model_name).to_dict()
    return json.loads(json.dumps(d, default=lambda o: sorted(o) if isinstance(o, set) else str(o)))


class FusedLinearCE(torch.autograd.Function):
    """sum_i wt_i * CE(h_i @ W^T, t_i) with the gradient w.r.t. h computed in the forward pass, chunk by chunk.

    W is frozen and wt (per-token loss weights) is known before backward, so d loss / d h can be produced while the
    logits chunk is still in memory: no logits are kept and the lm_head forward is not recomputed in backward.
    Returns (weighted loss sum, per-token CE). Rows are independent, so adapters never see each other's tokens.
    """

    @staticmethod
    def forward(ctx, h, w, t, wt, chunk):
        ce = torch.empty(h.shape[0], dtype=torch.float32, device=h.device)
        gh = torch.empty_like(h)
        for c in range(0, h.shape[0], chunk):
            hc, tc = h[c:c + chunk], t[c:c + chunk]
            logits = (hc @ w.t()).float()
            lse = torch.logsumexp(logits, dim=-1)
            ce[c:c + chunk] = lse - logits.gather(1, tc[:, None]).squeeze(1)
            p = logits.sub_(lse[:, None]).exp_()                  # softmax, in place
            p.scatter_add_(1, tc[:, None], torch.full_like(lse[:, None], -1.0))
            p.mul_(wt[c:c + chunk, None])
            gh[c:c + chunk] = p.to(h.dtype) @ w
            del logits, p
        ctx.save_for_backward(gh)
        ctx.mark_non_differentiable(ce)
        return (ce * wt).sum(), ce

    @staticmethod
    def backward(ctx, g_loss, g_ce):
        (gh,) = ctx.saved_tensors
        return gh * g_loss.to(gh.dtype), None, None, None, None


class Engine:
    def __init__(self, model_path, device, max_rows_tokens=3072):
        from transformers import AutoModelForCausalLM
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        # fp16 base + autocast on CUDA (as the baseline); SOUP_HALF=1 emulates it on other devices (MPS)
        self.half = self.cuda or os.environ.get("SOUP_HALF") == "1"
        self.dtype = torch.float16 if self.half else torch.float32
        if self.cuda and torch.cuda.get_device_capability(self.device)[0] < 8:
            # Pre-Ampere (T4): SDPA with enable_gqa has no memory-efficient kernel and falls back to the math path
            # (L x L scores in memory). Repeating K/V heads instead lets SDPA use the efficient causal kernel.
            import transformers.integrations.sdpa_attention as hf_sdpa
            hf_sdpa.use_gqa_in_sdpa = lambda *a, **k: False
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=self.dtype, attn_implementation="sdpa")
        model.to(self.device).eval().requires_grad_(False)
        self.model = model
        self.body = model.model
        self.lm_w = model.lm_head.weight
        self.n_layers = len(self.body.layers)
        self.mods = {}
        self.dims = {}
        for i, layer in enumerate(self.body.layers):
            for name in TARGETS:
                parent = layer.self_attn if name in ATTN else layer.mlp
                lin = getattr(parent, name)
                self.dims[name] = (lin.in_features, lin.out_features)
                m = MultiLoRALinear(lin)
                setattr(parent, name, m)
                self.mods[(i, name)] = m
        self.max_rows_tokens = max_rows_tokens  # padded tokens per forward/backward chunk (memory bound)
        self.pad_id = 0
        self.grouped = os.environ.get("SOUP_GROUPED", "1") == "1"  # batched LoRA matmuls (H: grouped bmm)

    def new_job(self, jid, spec, examples):
        return AdapterJob(jid, spec, examples, self.n_layers, self.dims, self.device)

    # -------------------------------------------------------------- one shared iteration

    def plan(self, jobs, token_budget):
        """Pick examples for this iteration: jobs in priority order, each contributes (part of) its current step.
        Fast jobs always get their whole remaining step, so a fast step never spans several iterations."""
        items, used = [], 0
        for j in jobs:
            if j.done:
                continue
            rem = j.remaining_in_step()
            whole = j.tier == "fast"
            take = []
            for idx in rem:
                L = len(j.examples[idx][0])
                if not whole and used + L > token_budget and (items or take):
                    break
                take.append(idx)
                used += L
            if take:
                items.append((j, take))
            if used >= token_budget:
                break
        return items

    def _buckets(self, rows):
        """rows: [(job, idx)] -> list of buckets; rows sorted by length so padding stays small."""
        rows = sorted(rows, key=lambda r: -len(r[0].examples[r[1]][0]))
        out, cur, cur_max = [], [], 0
        for r in rows:
            L = len(r[0].examples[r[1]][0])
            m = max(cur_max, L)
            if cur and m * (len(cur) + 1) > self.max_rows_tokens:
                out.append(cur)
                cur, m = [], L
            cur.append(r)
            cur_max = m
        if cur:
            out.append(cur)
        return out

    def _runs(self, segs, name):
        """Merge adjacent segments of adapters that train `name` with equal rank, scale and row count."""
        runs = []
        for r0, r1, j in segs:
            if name not in j.targets:
                continue
            key = (j.r, j.scaling, r1 - r0)
            if self.grouped and runs and runs[-1][4] == key and runs[-1][1] == r0:
                runs[-1][1] = r1
                runs[-1][2].append(j)
            else:
                runs.append([r0, r1, [j], j.scaling, key])
        return [(r0, r1, js, s) for r0, r1, js, s, _ in runs]

    def _forward_backward(self, bucket):
        # rows grouped by job -> contiguous segments
        order = {}
        for j, idx in bucket:
            order.setdefault(j, []).append(idx)
        rows, segs = [], []
        # adapters with equal targets/rank/scale/row count end up adjacent -> one batched matmul per run
        for j, idxs in sorted(order.items(), key=lambda kv: (tuple(kv[0].targets), kv[0].r, kv[0].scaling,
                                                              len(kv[1]))):
            segs.append((len(rows), len(rows) + len(idxs), j))
            rows += [(j, i) for i in idxs]
        L = max(len(j.examples[i][0]) for j, i in rows)
        n = len(rows)
        ids = torch.full((n, L), self.pad_id, dtype=torch.long)
        lab = torch.full((n, L), -100, dtype=torch.long)
        wts = torch.zeros((n, L), dtype=torch.float32)
        for k, (j, i) in enumerate(rows):
            x, y, _ = j.examples[i]
            ids[k, :len(x)] = torch.tensor(x)
            lab[k, :len(y)] = torch.tensor(y)
        for r0, r1, j in segs:
            wts[r0:r1] = j.loss_scale / j.step_tokens()
        dev = self.device
        ids = ids.to(dev, non_blocking=True)
        tgt = lab[:, 1:].to(dev, non_blocking=True)
        wts = wts[:, 1:].to(dev, non_blocking=True)
        row_of = torch.arange(n).unsqueeze(1).expand(n, L - 1).to(dev)
        runs_by_name = {name: self._runs(segs, name) for name in TARGETS}
        for (layer, name), m in self.mods.items():
            m.segs = tuple((r0, r1, len(js), [j.params[(layer, name)][0] for j in js],
                            [j.params[(layer, name)][1] for j in js], s) for r0, r1, js, s in runs_by_name[name])
        try:
            with torch.autocast(dev.type, dtype=torch.float16, enabled=self.half):
                # Right padding + causal attention: a real token never attends to a later (pad) position, so no
                # padding mask is needed. Without a mask SDPA runs is_causal with the memory-efficient kernel instead
                # of materialising [rows, heads, L, L] scores. Pad positions are excluded from the loss.
                h = self.body(input_ids=ids).last_hidden_state[:, :-1]
                sel = tgt != -100
                hs, ts, ws, rs = h[sel], tgt[sel], wts[sel], row_of[sel]
            loss, ce = FusedLinearCE.apply(hs, self.lm_w, ts, ws, CE_CHUNK)
            loss.backward()
        finally:
            for m in self.mods.values():
                m.segs = ()
        # per-job unscaled CE sums for reporting (rows -> job via segments)
        ce_d = ce.detach()
        for r0, r1, j in segs:
            s = ce_d[(rs >= r0) & (rs < r1)].sum()
            j.step_loss_sum = s if j.step_loss_sum is None else j.step_loss_sum + s

    def iterate(self, jobs, token_budget):
        """Run one shared iteration. Returns the jobs whose optimizer step happened (and the finished ones)."""
        items = self.plan(jobs, token_budget)
        self.last_tokens = sum(len(j.examples[i][0]) for j, idxs in items for i in idxs)
        if not items:
            return [], []
        rows = [(j, i) for j, idxs in items for i in idxs]
        for j, _ in items:
            if j.t_start is None:
                j.t_start = time.time()
        for b in self._buckets(rows):
            self._forward_backward(b)
        stepped, finished = [], []
        complete = []
        for j, idxs in items:
            j.pos += len(idxs)
            if j.pos >= len(j.steps[j.cur]):
                complete.append(j)
        if complete:
            # unscale, per-adapter norm (one sync for all adapters)
            norms = []
            for j in complete:
                grads = [p.grad for p in j.plist if p.grad is not None]
                torch._foreach_mul_(grads, 1.0 / j.loss_scale)
                norms.append(torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads, 2.0)), 2.0))
            vals = torch.stack(norms + [j.step_loss_sum for j in complete]).tolist()
            for k, j in enumerate(complete):
                norm, lsum = vals[k], vals[len(complete) + k]
                if not math.isfinite(norm):
                    j.loss_scale /= 2.0
                    j.good_steps = 0
                    j.retries += 1
                    j.reset_step()  # redo this step with a smaller scale: every step is made exactly once
                    continue
                coef = min(1.0, 1.0 / (norm + 1e-6))
                if coef < 1.0:
                    torch._foreach_mul_([p.grad for p in j.plist if p.grad is not None], coef)
                j.opt.step()
                j.opt.zero_grad(set_to_none=True)
                j.last_loss = lsum / j.step_tokens()
                j.cur += 1
                j.pos = 0
                j.step_loss_sum = None
                j.good_steps += 1
                if j.good_steps % GROWTH_INTERVAL == 0 and j.loss_scale < MAX_SCALE:
                    j.loss_scale *= 2.0
                stepped.append(j)
                if j.done:
                    finished.append(j)
        return stepped, finished

    def reset_iteration(self, jobs):
        """After an OOM: drop partial gradients, every job restarts its current step."""
        for j in jobs:
            j.reset_step()
