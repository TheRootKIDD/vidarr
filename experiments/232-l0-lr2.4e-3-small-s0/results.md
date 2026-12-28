# 232-l0-lr2.4e-3-small-s0 — L0 (dense) at lr 2.4e-3, `small`, seed 0

`python -m scripts.train.train --rung L0 --id 232-l0-lr2.4e-3-small-s0 --tokens 2.5e9 --micro-batch 4 --seed 0 --lr 0.0024` (queue `queue_small_16`, gate commit `7dbe32d`; the queue's first run) · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens (16 × 4 × 2048 × 4) · config in `config.yaml`, per-step log in `log.jsonl`.

**Bears on:** every between-architecture comparison at `small`, through ADR-099 (the `small` re-reads at each arm's best lr, which ADR-094 §2 requires before any gap beyond `screen` is quoted). Its own reading is silent on every H. This is seed 0 of the L0 pair at L0's bracketed best lr (2.4e-3, ADR-098). Its comparator is `116-l0-small-s0`, the same model, seed and launch at lr 6e-4. The config differs from `116`'s in the lr, plus keys added to the config schema since September, all at defaults L0 does not use (attention schedule, engram, memory, halting, QAT and router fields).

## Numbers

| | |
|---|---|
| params | 100.1 M total, 75.5 M non-embedding (as `116`) |
| tokens | 2.500 B in 4768 steps |
| lr | 2.4e-3 peak, 2 % warmup, cosine to 10 % |
| final val loss (full held-out, 5606 windows) | **2.9138** nats |
| final val loss, clean subset (ADR-095) | 2.9077 nats (`116` predates ADR-095) |
| final train loss (last step, main head) | 2.9196 |
| throughput | median 71,727 tokens/s aggregate (min 68,018; `116` 71,686) |
| peak memory per GPU | 6.25 GiB |
| wall-clock | 9.83 h = 9.58 h of logged steps + 0.13 h evals + 0.01 h checkpoints (the remainder is the 48 eval steps' own training time, which the log does not row) |
| `n_thermal` | 0 in all 476 samples (hottest card 79.8 °C) |
| seed | 0 |

No non-finite value and no divergence (ADR-099 §4 does not apply). The largest rise in train loss over the previous 20 steps is +0.165 at step 138, a one-step bump (5.685 at step 135, 5.824 at 138, back to 5.703 by 140). Next come step 4762 (+0.131), the same late hard batch where `116` has its largest rise (+0.135), and step 223 (+0.126). The largest gradient norm after step 100 is 0.94 (step 111), against 1.46 in `116` (step 151).

## Against lr 6e-4 (`116`, same seed; `117` for the seed spread)

| step | `116` L0, lr 6e-4, s0 | `117` L0, lr 6e-4, s1 | **`232` L0, lr 2.4e-3, s0** | Δ vs `116` |
|---|---|---|---|---|
| 100 | 6.2433 | 6.1864 | 6.0173 | −0.226 |
| 200 | 5.2852 | 5.2479 | 5.1967 | −0.089 |
| 500 | 3.9988 | 3.9708 | 3.8384 | −0.160 |
| 1000 | 3.4832 | 3.4776 | 3.3946 | −0.089 |
| 1500 | 3.3061 | 3.3044 | 3.2312 | −0.075 |
| 2000 | 3.2048 | 3.2035 | 3.1376 | −0.067 |
| 2500 | 3.1351 | 3.1332 | 3.0687 | −0.066 |
| 3000 | 3.0834 | 3.0797 | 3.0159 | −0.068 |
| 3500 | 3.0433 | 3.0418 | 2.9700 | −0.073 |
| 4000 | 3.0148 | 3.0132 | 2.9369 | −0.078 |
| 4500 | 2.9976 | 2.9953 | 2.9156 | −0.082 |
| 4768 (full set) | 2.9971 | 2.9945 | **2.9138** | **−0.0833** (−2.78 %, −19.8 $\sigma_\Delta$) |

Rows before the last use 976 windows; the last uses all 5606. $\sigma_\Delta$ = 0.0042 (one seed against one seed, ADR-090).

## The lr gain at `screen` and at `small`

| | 6e-4 | 2.4e-3 | gain |
|---|---|---|---|
| `screen` (1 B tokens) | 3.3358 (`100`) | 3.1768 (`227`) | −0.1590 (−4.77 %) |
| `small` (2.5 B tokens), seed 0 | 2.9971 (`116`) | **2.9138** (`232`) | −0.0833 (−2.78 %) |

## Interpretation

At L0's bracketed best lr, dense L0 at `small` reaches 2.9138, 0.0833 below the same seed at 6e-4 (−19.8 $\sigma_\Delta$, one seed). That is 52 % of the gain the same lr change gave at `screen` (−0.159). The lead is largest early (−0.23 at step 100), narrows to about −0.066 by steps 2000–3000, and widens again to −0.083 over the cosine tail. The run is stable: no divergence, a lower gradient-norm peak than `116`, and one short bump at step 138. On its own this reading is silent on every H. The `small` record at each arm's best lr comes from the pairs: L0's pair needs `235` (seed 1), and the gaps against L1 (`233`/`236`) and L5 (`234`/`237`) are read pair against pair ($\sigma_\Delta$ 0.0030) once all six runs are done. One seed.
