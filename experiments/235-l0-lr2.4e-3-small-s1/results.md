# 235-l0-lr2.4e-3-small-s1 — L0 (dense) at lr 2.4e-3, `small`, seed 1: the L0 pair at its best lr is 2.9117

`python -m scripts.train.train --rung L0 --id 235-l0-lr2.4e-3-small-s1 --tokens 2.5e9 --micro-batch 4 --seed 1 --lr 0.0024` (queue `queue_small_16`, gate commit `7dbe32d`; the queue's fourth run) · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens (16 × 4 × 2048 × 4) · config in `config.yaml`, per-step log in `log.jsonl`.

**Bears on:** every between-architecture comparison at `small`, through ADR-099; it completes the L0 pair at L0's bracketed best lr (2.4e-3, ADR-098). Its own reading is silent on every H. Its comparators are `117-l0-small-s1` (same seed at lr 6e-4) and, for the pair, `116`/`117` (2.9958). The config differs from `232`'s only in the id and seed.

## Numbers

| | |
|---|---|
| params | 100.1 M total, 75.5 M non-embedding |
| tokens | 2.500 B in 4768 steps |
| lr | 2.4e-3 peak, 2 % warmup, cosine to 10 % |
| final val loss (full held-out, 5606 windows) | **2.9096** nats |
| final val loss, clean subset (ADR-095) | 2.9036 nats (`232`: 2.9077) |
| final train loss (last step) | 2.8911 |
| throughput | median 71,742 tokens/s aggregate (min 67,423) |
| peak memory per GPU | 6.25 GiB |
| wall-clock | 9.83 h = 9.58 h of logged steps + 0.13 h evals + 0.01 h checkpoints (the remainder is the 48 eval steps' own training time) |
| `n_thermal` | 0 in all 476 samples (hottest card 80.3 °C) |
| seed | 1 |

No non-finite value and no divergence (ADR-099 §4 does not apply). The largest rise in train loss over the previous 20 steps is +0.222 at step 154, a one-step bump about 60 steps after the lr peak (5.475 at step 152, 5.697 at 154, 5.542 at 155, 5.495 at 156; gradient norm 0.93). It is the same kind of bump as `232`'s at step 138, so it is a trait of this lr just after warmup, not a divergence. Next come steps 3633 (+0.124) and 4164 (+0.115), the hard batches of seed 1's data order, which are also `117`'s largest rises. The largest gradient norm after step 100 is 0.97 (step 129), against 1.39 in `117` (step 224).

## Against lr 6e-4 (`117`, same seed) and against seed 0 (`232`)

| step | `117` L0, lr 6e-4, s1 | `232` L0, lr 2.4e-3, s0 | **`235` L0, lr 2.4e-3, s1** | Δ vs `117` |
|---|---|---|---|---|
| 100 | 6.1864 | 6.0173 | 5.9717 | −0.215 |
| 200 | 5.2479 | 5.1967 | 5.1086 | −0.139 |
| 500 | 3.9708 | 3.8384 | 3.8065 | −0.164 |
| 1000 | 3.4776 | 3.3946 | 3.3835 | −0.094 |
| 1500 | 3.3044 | 3.2312 | 3.2292 | −0.075 |
| 2000 | 3.2035 | 3.1376 | 3.1302 | −0.073 |
| 2500 | 3.1332 | 3.0687 | 3.0625 | −0.071 |
| 3000 | 3.0797 | 3.0159 | 3.0088 | −0.071 |
| 3500 | 3.0418 | 2.9700 | 2.9664 | −0.075 |
| 4000 | 3.0132 | 2.9369 | 2.9323 | −0.081 |
| 4500 | 2.9953 | 2.9156 | 2.9112 | −0.084 |
| 4768 (full set) | 2.9945 | 2.9138 | **2.9096** | **−0.0849** (−2.84 %, −20.2 $\sigma_\Delta$) |

Rows before the last use 976 windows; the last uses all 5606. $\sigma_\Delta$ = 0.0042 (one seed against one seed, ADR-090).

## The L0 pair at lr 2.4e-3

| | lr 6e-4 (`116`/`117`) | **lr 2.4e-3 (`232`/`235`)** |
|---|---|---|
| seed 0 | 2.9971 | 2.9138 |
| seed 1 | 2.9945 | 2.9096 |
| pair mean | 2.9958 | **2.9117** |
| seed spread | 0.0026 | 0.0042 (1.0 $\sigma_\Delta$ for one seed against one seed) |
| pair vs the 6e-4 pair | — | **−0.0841** (−2.81 %, −28.0 $\sigma_\Delta$, pair vs pair, $\sigma_\Delta$ 0.0030) |

The same lr change gained −0.1590 at `screen` (`100` → `227`), so the `small` gain is 53 % of it.

Provisional, against the other arms' seed 0 only (one seed against a pair, $\sigma_\Delta$ 0.0036): L1 (`233`) − L0 pair = −0.0695; L5 (`234`) − L0 pair = +0.0490. These are not the `small` record; that is read pair against pair once `236` and `237` are done.

## Interpretation

Seed 1 lands 0.0042 below seed 0, inside one run's spread, and repeats `232`'s reading: −0.0849 against the same seed at 6e-4. **The L0 pair at L0's bracketed best lr is 2.9117, 0.0841 (2.81 %) below the 6e-4 pair, 28 $\sigma_\Delta$ pair against pair.** This is the dense reference every `small` gap at each arm's best lr is read against: L1 − L0 and L5 − L0 now, L5-pm − L0 after `queue_small_17`. The run is stable apart from one bump just after warmup, which `232` also shows. On its own the pair is silent on every H.
