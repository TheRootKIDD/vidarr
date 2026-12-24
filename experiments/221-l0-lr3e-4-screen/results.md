# 221-l0-lr3e-4-screen — L0 (dense) at lr 3e-4, `screen`

`python -m scripts.train.train --rung L0 --id 221-l0-lr3e-4-screen --tokens 1e9 --micro-batch 4 --seed 0 --lr 0.0003` (queue `queue_screen_30`, gate commit `72d3360`) · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens · config in `config.yaml`, per-step log in `log.jsonl`.

**Bears on:** H6 only through ADR-094 §2 (the lr check that must come before H6 is re-read); on its own it is silent on every H. Its comparator is `100-l0-screen`, the same model and launch at lr 6e-4: the config diff against `100` is the lr and keys added to the config since (all at values that leave L0 unchanged).

## Numbers

| | |
|---|---|
| params | 100.1 M total, 75.5 M non-embedding (as `100`) |
| tokens | 1.000 B in 1907 steps |
| lr | 3e-4 peak, 2 % warmup, cosine to 10 % |
| final val loss (full held-out, 5606 windows) | **3.5681** nats |
| final val loss, clean subset (ADR-095) | 3.5623 nats |
| final train loss (last step) | 3.5376 |
| throughput | median 71,840 tokens/s aggregate (min 67,772) |
| peak memory per GPU | 6.25 GiB |
| wall-clock | 3.94 h = 3.87 h of steps + 0.06 h evals (0.2 % unaccounted) |
| `n_thermal` | 0 in all 190 samples |
| seed | 0 |

## Against lr 6e-4

| step | `100` (lr 6e-4) | **`221` (lr 3e-4)** | Δ |
|---|---|---|---|
| 200 | 5.3003 | 5.4914 | +0.191 |
| 500 | 4.0987 | 4.4252 | +0.327 |
| 1000 | 3.5507 | 3.7992 | +0.249 |
| 1500 | 3.3844 | 3.6185 | +0.234 |
| 1907 (full set) | 3.3358 | **3.5681** | **+0.2323** (+6.96 %, +55 $\sigma_\Delta$) |

Midway rows are on 976 windows; the last on 5606. $\sigma_\Delta$ = 0.0042 (one seed against one seed, ADR-090).

## Interpretation

Halving the lr costs dense L0 0.23 nats at 1 B tokens, 55 $\sigma_\Delta$: lr 3e-4 is far too low for this model and budget, and the gap is still 0.23 at the end of the cosine, so it is not just a slower start. It says only that the optimum is not below 6e-4; whether a higher lr helps is `222`'s (1.2e-3) question: if it beats `100` by more than 4 $\sigma_\Delta$ (0.0168), ADR-094 §2 bars quoting any between-architecture gap beyond `screen` until each arm is re-read at its best lr. `221` itself does not trigger that rule (it does not beat 6e-4). The config is `100`'s apart from the lr, but the code is not: `100` predates the audit branch and every commit since 2026-09. The L1-fg / L1 pair (`220` / `106`, +0.012) is the closest check that the merged code reproduces earlier numbers, and it is for the layered MoE, not for L0; a large shift in `222` against `100` would therefore need a same-code rerun of `100` before it is read.
