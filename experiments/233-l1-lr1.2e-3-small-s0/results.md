# 233-l1-lr1.2e-3-small-s0 — L1 (layered MoE, 8 experts top-2) at lr 1.2e-3, `small`, seed 0

`python -m scripts.train.train --rung L1 --id 233-l1-lr1.2e-3-small-s0 --tokens 2.5e9 --micro-batch 2 --seed 0 --lr 0.0012` (queue `queue_small_16`, gate commit `7dbe32d`; the queue's second run) · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens (32 × 2 × 2048 × 4) · config in `config.yaml`, per-step log in `log.jsonl`.

**Bears on:** every between-architecture comparison at `small`, through ADR-099 (the `small` re-reads at each arm's best lr, which ADR-094 §2 requires before any gap beyond `screen` is quoted), and through them H6, whose L5-pm side runs later (`238`, then `queue_small_17`). Its own reading is silent on every H. This is seed 0 of the L1 pair at L1's bracketed best lr (1.2e-3, ADR-098). Its comparator is `130-l1-small-s0`, the same model, seed and launch at lr 6e-4. The config differs from `130`'s in the lr, plus keys added to the config schema since September at their defaults.

## Numbers

| | |
|---|---|
| params | 271.2 M total, 246.6 M non-embedding (as `130`) |
| tokens | 2.500 B in 4768 steps |
| lr | 1.2e-3 peak, 2 % warmup, cosine to 10 % |
| final val loss (full held-out, 5606 windows) | **2.8422** nats |
| final val loss, clean subset (ADR-095) | 2.8365 nats (`130` predates ADR-095) |
| final train loss (last step) | 2.8594 total, 2.8472 main head |
| throughput | median 50,245 tokens/s aggregate (min 46,749; `130` 50,304) |
| peak memory per GPU | 8.72 GiB |
| wall-clock | 14.02 h = 13.69 h of logged steps + 0.16 h evals + 0.02 h checkpoints (the remainder is the 48 eval steps' own training time, which the log does not row) |
| `n_thermal` | 0 in all 476 samples (hottest card 79.2 °C) |
| seed | 0 |

No non-finite value and no divergence (ADR-099 §4 does not apply). The three largest rises in train loss over the previous 20 steps fall on the recurring hard batches: step 4762 (+0.128), 2536 (+0.112) and 1645 (+0.111). `130`'s top three are 4762, 2536 and 2541. The largest gradient norm after step 100 is 1.10 (step 154), against 1.26 in `130` (step 106).

**Routing.** The final routing is even. Over the last 100 steps the median expert load runs from 0.117 to 0.134 (1.15× spread, against 1.12× in `130`), the effective number of experts is 7.99 of 8, and no expert is dead. As at `screen` (`228` against `224`), the doubled lr slows recovery from the early routing collapse that every L1 run shows around steps 25–100. At step 500 the load spread is 13.4× (`130`: 2.9×) and the effective-expert minimum 6.55 (`130`: 7.60). At step 1000 the figures are 5.1× and 7.42 (`130`: 1.6× and 7.94). The recovery is complete well before the end.

## Against lr 6e-4 (`130`, same seed; `119` for the seed spread)

| step | `130` L1, lr 6e-4, s0 | `119` L1, lr 6e-4, s1 | **`233` L1, lr 1.2e-3, s0** | Δ vs `130` |
|---|---|---|---|---|
| 100 | 6.1921 | 6.2616 | 6.1363 | −0.056 |
| 200 | 5.0994 | 5.1992 | 5.0638 | −0.036 |
| 500 | 3.8219 | 3.8813 | 3.7536 | −0.068 |
| 1000 | 3.3603 | 3.3836 | 3.3283 | −0.032 |
| 1500 | 3.1896 | 3.2074 | 3.1650 | −0.025 |
| 2000 | 3.0925 | 3.1049 | 3.0669 | −0.026 |
| 2500 | 3.0212 | 3.0303 | 2.9953 | −0.026 |
| 3000 | 2.9702 | 2.9771 | 2.9404 | −0.030 |
| 3500 | 2.9278 | 2.9365 | 2.8958 | −0.032 |
| 4000 | 2.8992 | 2.9073 | 2.8646 | −0.035 |
| 4500 | 2.8814 | 2.8887 | 2.8449 | −0.037 |
| 4768 (full set) | 2.8808 | 2.8869 | **2.8422** | **−0.0386** (−1.34 %, −9.2 $\sigma_\Delta$) |

Rows before the last use 976 windows; the last uses all 5606. $\sigma_\Delta$ = 0.0042 (one seed against one seed, ADR-090).

## The lr gain at `screen` and at `small`, and seed 0 against L0

| | L1 at 6e-4 | L1 at 1.2e-3 | gain | L1 − L0, each at its best lr |
|---|---|---|---|---|
| `screen` (1 B tokens) | 3.2048 (`106`) | 3.1318 (`224`) | −0.0730 | −0.0450 (`224` − `227`) |
| `small`, seed 0 | 2.8808 (`130`) | **2.8422** (`233`) | −0.0386 | **−0.0716** (`233` − `232`; −2.46 %, 17.0 $\sigma_\Delta$, provisional) |

At lr 6e-4, seed 0 gives L1 − L0 = `130` − `116` = −0.1163.

## Interpretation

At L1's bracketed best lr, L1 at `small` reaches 2.8422, 0.0386 below the same seed at 6e-4 (−9.2 $\sigma_\Delta$, one seed). That is 53 % of the gain the same lr change gave at `screen` (−0.073), the same fraction as L0's (52 %, `232`). The lead is a steady −0.025 to −0.037 from step 1500 on, widening through the cosine tail. Doubling the lr slows L1's recovery from its early routing collapse, as it did at `screen`, but the routing ends even and the run is stable. On seed 0 alone, at each arm's best lr, L1 leads dense L0 by 0.0716 (−2.46 %) at `small`, against 0.1163 at 6e-4 and 0.0450 at `screen`. That is a provisional one-seed figure, not the `small` record. The record is read pair against pair ($\sigma_\Delta$ 0.0030) once `235` and `236` are done. One seed.
