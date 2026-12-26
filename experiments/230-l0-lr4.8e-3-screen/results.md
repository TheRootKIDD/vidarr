# 230-l0-lr4.8e-3-screen — L0 (dense) at lr 4.8e-3, `screen`

`python -m scripts.train.train --rung L0 --id 230-l0-lr4.8e-3-screen --tokens 1e9 --micro-batch 4 --seed 0 --lr 0.0048` (queue `queue_screen_31`, gate commit `27f6dd5`; run because `227` beat `222` by more than 4 $\sigma_\Delta$, ADR-098 §1) · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens · config in `config.yaml`, per-step log in `log.jsonl`.

**Bears on:** every between-architecture comparison, through ADR-098's lr bracket. On its own it is silent on every H. Its comparator is `227-l0-lr2.4e-3-screen`, the same model and launch at lr 2.4e-3. The config differs from `227`'s only in the lr.

## Numbers

| | |
|---|---|
| params | 100.1 M total, 75.5 M non-embedding (as `100`/`222`/`227`) |
| tokens | 1.000 B in 1907 steps |
| lr | 4.8e-3 peak, 2 % warmup, cosine to 10 % |
| final val loss (full held-out, 5606 windows) | **3.4160** nats |
| final val loss, clean subset (ADR-095) | 3.4097 nats (`227`: 3.1705) |
| final train loss (last step) | 3.3834 |
| throughput | median 71,719 tokens/s aggregate (min 67,457) |
| peak memory per GPU | 6.25 GiB |
| wall-clock | 3.94 h = 3.87 h of steps + 0.06 h evals (0.1 % unaccounted) |
| `n_thermal` | 0 in all 190 samples (hottest card 79.1 °C) |
| seed | 0 |

No non-finite value and no divergence: the run completes with exit 0, and the loss falls throughout. It brackets L0 by its loss, not by failure (ADR-098 §2). The largest rise in train loss over the previous 20 steps (+0.111) falls at step 1645, the hard batch seen in every run of `queue_screen_30`/`31`; then steps 1697 (+0.107) and 1720 (+0.103). The largest gradient norm after step 100 is 0.95 at step 1762: one step, with the loss unmoved (3.410 → 3.398 → 3.430) and norms of 0.10–0.12 on either side. The training does stall for a while: the train loss sits near 4.40–4.45 from step 480 to 540, while `227` falls from 3.96 to 3.80 over the same steps.

## Against lr 2.4e-3 and 1.2e-3

| step | `100` L0, lr 6e-4 | `222` L0, lr 1.2e-3 | `227` L0, lr 2.4e-3 | **`230` L0, lr 4.8e-3** | Δ vs `227` | Δ vs `222` |
|---|---|---|---|---|---|---|
| 100 | 6.0833 | 6.1237 | 6.0041 | 6.1401 | +0.136 | +0.016 |
| 200 | 5.3003 | 5.3691 | 5.2032 | 5.4571 | +0.254 | +0.088 |
| 500 | 4.0987 | 4.0534 | 3.9012 | 4.4541 | +0.553 | +0.401 |
| 1000 | 3.5507 | 3.4687 | 3.4102 | 3.7495 | +0.339 | +0.281 |
| 1500 | 3.3844 | 3.2863 | 3.2332 | 3.4995 | +0.266 | +0.213 |
| 1907 (full set) | 3.3358 | 3.2321 | 3.1768 | **3.4160** | **+0.2392** (+7.53 %, 57 $\sigma_\Delta$) | +0.1839 |

Rows before the last use 976 windows; the last uses all 5606. $\sigma_\Delta$ = 0.0042 (one seed against one seed, ADR-090). L5 at the same lr (`231`) is running; L1 has no 4.8e-3 run (bracketed at 1.2e-3).

## L0 across the lr grid (final val loss, `screen`, one seed)

| lr | 3e-4 (`221`) | 6e-4 (`100`) | 1.2e-3 (`222`) | **2.4e-3 (`227`)** | 4.8e-3 (`230`) |
|---|---|---|---|---|---|
| val loss | 3.5681 | 3.3358 | 3.2321 | **3.1768** | 3.4160 |
| change from the lr below | — | −0.232 | −0.104 | −0.055 | +0.239 |

## Interpretation

Doubling the lr past 2.4e-3 costs L0 0.239 nats at 1 B tokens (57 $\sigma_\Delta$), more than going down from 6e-4 to 3e-4. 4.8e-3 is worse than 6e-4. **So L0's optimum is bracketed: its best lr is 2.4e-3**, with both neighbours worse by more than 4 $\sigma_\Delta$ (1.2e-3 by 0.055, 4.8e-3 by 0.239), so it is not a near-tie under ADR-098 §3. The curve is lopsided: shallow below the optimum and a cliff above it. The deficit opens at once and is widest at step 500 (+0.55, where the run stalls for about 60 steps), then narrows as the cosine schedule lowers the lr. It never closes. **With L1 bracketed at 1.2e-3 (`228`), the gap between the MoE and dense at each arm's best lr is final at `screen`: L1 − L0 = 3.1318 − 3.1768 = −0.0450 (−1.42 %, 10.7 $\sigma_\Delta$)**, against −0.1003 when both were at 1.2e-3 and −0.1310 at 6e-4. So about two thirds of the 6e-4 lead was the untuned lr. The rest survives at 1.2 % more FLOPs as built (0.573 vs 0.566). L5's bracket waits on `231`. One seed; `screen` only, so the `small` re-reads (ADR-098 §4) decide what is quoted beyond it.
