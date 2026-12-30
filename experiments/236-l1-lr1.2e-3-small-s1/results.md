# 236-l1-lr1.2e-3-small-s1 — L1 (layered MoE, 8 experts top-2) at lr 1.2e-3, `small`, seed 1: the L1 pair at its best lr is 2.8413

`python -m scripts.train.train --rung L1 --id 236-l1-lr1.2e-3-small-s1 --tokens 2.5e9 --micro-batch 2 --seed 1 --lr 0.0012` (queue `queue_small_16`, gate commit `7dbe32d`; the queue's fifth run) · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens (32 × 2 × 2048 × 4) · config in `config.yaml`, per-step log in `log.jsonl`.

**Bears on:** every between-architecture comparison at `small`, through ADR-099; it completes the L1 pair at L1's bracketed best lr (1.2e-3, ADR-098). It is the L1 side of H6's re-read, whose L5-pm side runs in `queue_small_17`. Its own reading is silent on every H. Its comparators are `119-l1-small-s1` (same seed at lr 6e-4) and, for the pair, `130`/`119` (2.8839). The config differs from `233`'s only in the id and seed.

## Numbers

| | |
|---|---|
| params | 271.2 M total, 246.6 M non-embedding |
| tokens | 2.500 B in 4768 steps |
| lr | 1.2e-3 peak, 2 % warmup, cosine to 10 % |
| final val loss (full held-out, 5606 windows) | **2.8404** nats |
| final val loss, clean subset (ADR-095) | 2.8346 nats (`233`: 2.8365) |
| final train loss (last step) | 2.8323 total, 2.8201 main head |
| throughput | median 50,253 tokens/s aggregate (min 46,784; `119` 50,256) |
| peak memory per GPU | 8.72 GiB |
| wall-clock | 14.02 h = 13.69 h of logged steps + 0.16 h evals + 0.02 h checkpoints (the remainder is the 48 eval steps' own training time) |
| `n_thermal` | 0 in all 476 samples (hottest card 78.6 °C) |
| seed | 1 |

No non-finite value and no divergence (ADR-099 §4 does not apply). The three largest rises in train loss over the previous 20 steps fall on seed 1's hard batches: step 3633 (+0.124), 2891 (+0.118) and 3491 (+0.117). `119`'s top three are 3633, 2891 and 4333. The largest gradient norm after step 100 is 1.05 (step 105), against 1.17 in `119` (step 236).

**Routing.** The final routing is even. Over the last 100 steps the median expert load runs from 0.117 to 0.134 (1.15× spread; `119` 1.14×), the effective number of experts is 7.99 of 8, and no expert is dead. As in `233` and at `screen`, the higher lr slows recovery from the early collapse, here more than in `233`. The load spread is 69.9× at step 500 (`119`: 17.1×), 4.7× at step 1000 (2.7×) and still 5.8× at step 2000, against 1.2× for `119` from step 1500. It is down to 1.3× by step 2500 and stays there.

## Against lr 6e-4 (`119`, same seed) and against seed 0 (`233`)

| step | `119` L1, lr 6e-4, s1 | `233` L1, lr 1.2e-3, s0 | **`236` L1, lr 1.2e-3, s1** | Δ vs `119` |
|---|---|---|---|---|
| 100 | 6.2616 | 6.1363 | 6.0629 | −0.199 |
| 200 | 5.1992 | 5.0638 | 5.0372 | −0.162 |
| 500 | 3.8813 | 3.7536 | 3.7572 | −0.124 |
| 1000 | 3.3836 | 3.3283 | 3.3281 | −0.056 |
| 1500 | 3.2074 | 3.1650 | 3.1636 | −0.044 |
| 2000 | 3.1049 | 3.0669 | 3.0631 | −0.042 |
| 2500 | 3.0303 | 2.9953 | 2.9924 | −0.038 |
| 3000 | 2.9771 | 2.9404 | 2.9368 | −0.040 |
| 3500 | 2.9365 | 2.8958 | 2.8944 | −0.042 |
| 4000 | 2.9073 | 2.8646 | 2.8628 | −0.045 |
| 4500 | 2.8887 | 2.8449 | 2.8422 | −0.047 |
| 4768 (full set) | 2.8869 | 2.8422 | **2.8404** | **−0.0465** (−1.61 %, −11.1 $\sigma_\Delta$) |

Rows before the last use 976 windows; the last uses all 5606. $\sigma_\Delta$ = 0.0042 (one seed against one seed, ADR-090).

## The L1 pair at lr 1.2e-3, and against the L0 pair

| | lr 6e-4 (`130`/`119`) | **lr 1.2e-3 (`233`/`236`)** |
|---|---|---|
| seed 0 | 2.8808 | 2.8422 |
| seed 1 | 2.8869 | 2.8404 |
| pair mean | 2.8839 | **2.8413** |
| seed spread | 0.0061 | 0.0018 |
| pair vs the 6e-4 pair | — | **−0.0426** (−1.48 %, −14.2 $\sigma_\Delta$, pair vs pair, $\sigma_\Delta$ 0.0030) |

The same lr change gained −0.0730 at `screen` (`106` → `224`), so the `small` gain is 58 % of it (L0's pair: 53 %).

| L1 − L0, pair vs pair | lr 6e-4 (`130`/`119` − `116`/`117`) | **each arm's best lr (`233`/`236` − `232`/`235`)** | each arm's best lr, `screen` (`224` − `227`) |
|---|---|---|---|
| Δ | −0.1119 (−3.74 %) | **−0.0704 (−2.42 %, −23.5 $\sigma_\Delta$)** | −0.0450 (−1.42 %) |

## Interpretation

Seed 1 lands 0.0018 below seed 0, well inside one run's spread, and repeats `233`'s reading: −0.0465 against the same seed at 6e-4. **The L1 pair at L1's bracketed best lr is 2.8413, 0.0426 below the 6e-4 pair (−14.2 $\sigma_\Delta$).** So **at each arm's best lr the layered MoE beats dense by 0.0704 (−2.42 %) at `small`, 23.5 $\sigma_\Delta$ pair against pair**. At 6e-4 the lead was −0.1119 (−3.74 %): 37 % of the 6e-4 lead at `small` came from the untuned lr, against two thirds at `screen`. The lead is robust; only its size changed. This replaces −3.74 % as the `small` record of L1 − L0 once the queue's report confirms it. The higher lr again slows the router's recovery from its early collapse, by about 1000 steps more than at 6e-4, but the routing ends even and the run is stable. The pair is silent on every H: H6 needs L5-pm at its best lr (`queue_small_17`), and L5's own pair completes with `237`.
