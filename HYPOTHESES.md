# Hypothesis log

| # | Hypothesis | How it was tested | Result (number) | Conclusion |
|---|---|---|---|---|
| 1 | A shared step with per-row-segment LoRA gives each adapter exactly the gradient it would get alone | CPU, `tests/test_engine.py`: grads of adapter A alone vs beside a garbage neighbour (different rank and same rank) | max relative grad diff 1.0e-5 (fp32 noise) | Confirmed |
| 2 | Own training loop with Soup formatting reproduces the PEFT loss | CPU: adapter exported from the engine, loaded with `PeftModel.from_pretrained`, loss on the same rows | 2.219827 (PEFT) vs 2.219831 (engine) | Confirmed |
| 3 | Batching LoRA matmuls of adapters with equal rank and row count (zero-copy view + 2×bmm) speeds up the shared step without breaking isolation | CPU: isolation and equality with the per-segment loop; T4: `tests/bench.py`, SOUP_GROUPED=0/1 | isolation diff 1.0e-5; grouped == loop (0.0); T4 speedup: TBD | Pending |
| 4 | Our loop (shared iterations of several adapters, fp16 base + autocast, per-adapter loss scale) matches the baseline's adapter quality | Local, Apple MPS in fp16: 6 open-seed jobs (ti-00..03, st-00, st-02) trained together, scored with the harness's `eval_worker` vs the mean of the baseline's 9 seed runs | mean Δ −0.0031, max Δ +0.0009 (gate: mean ≤ 0.01, max ≤ 0.10); 0 fp16 overflow retries | Confirmed |
