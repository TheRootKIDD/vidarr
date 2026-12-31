# 238-l5pm-lr2.4e-3-screen — L5-pm (parameter-matched recurrent MoE) at lr 2.4e-3, `screen`

`python -m scripts.train.train --rung L5-pm --id 238-l5pm-lr2.4e-3-screen --tokens 1e9 --micro-batch 4 --seed 0 --lr 0.0024` (queue `queue_small_16`, gate commit `7dbe32d`; the queue's seventh and last run) · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens (16 × 4 × 2048 × 4) · config in `config.yaml`, per-step log in `log.jsonl`.

**Bears on:** H6, through ADR-099 §5's gate on `queue_small_17`. ADR-094 §2 owes L5-pm in the `small` re-reads because L5's best lr (2.4e-3, ADR-098) differs from L1's (1.2e-3). The compute envelope requires a finished `screen` of the same config before a run longer than a node-day, and this is it. Its comparator is `153-l5-pm-screen`, the same model, seed and launch at lr 6e-4. The config differs from `153`'s in the lr, plus keys added to the config schema since October at their defaults. The code has moved since `153` (ADR-096's fixes, merged as `72d3360`), as it has for every `queue_small_16` run against its 6e-4 comparator. **No H6 verdict here:** H6 is read at `small` with the pair (`239`/`240`, ADR-099), and `screen` has not predicted `small` for L5-pm (see the interpretation).

## Numbers

| | |
|---|---|
| params | 271.6 M total, 247.0 M non-embedding (as `153`; L1: 271.2 / 246.6) |
| experts | $N_e$ = 204, $k$ = 4, $d_{ff}$ = 448, one shared pool over $r$ = 8 iterations |
| tokens | 1.000 B in 1907 steps |
| lr | 2.4e-3 peak, 2 % warmup (38 steps), cosine to 10 % |
| final val loss (full held-out, 5606 windows) | **3.0524** nats |
| final val loss, clean subset (ADR-095) | 3.0463 nats |
| final train loss (last step): main / router aux | 3.0235 / 0.0072 |
| throughput | median 11,036 tokens/s aggregate (min 10,855; `153`: 11,257) |
| peak memory per GPU | 7.56 GiB (as `153`) |
| wall-clock | 25.36 h = 25.16 h of steps (median 47.5 s/step) + 0.15 h evals + 0.04 h checkpoints (0.02 % unaccounted) |
| `n_thermal` | 0 in all 190 samples (hottest card 67.0 °C) |
| routing, median of the last 100 steps | `load_max` 0.0066 / `load_min` 0.0037 (uniform 0.0049): 1.78× spread (`153` at its last step: 2.43×); min effective experts 203.2 of 204; 0 dead |
| FLOPs as built (ADR-093) | 0.601 GFLOP/token (L1 0.573, L0 0.566, L5 0.600) |
| seed | 0 |

No non-finite value and no divergence. The two largest rises in train loss over the previous 20 steps fall inside warmup: +0.209 at step 20 and +0.175 at step 27. Next comes step 1645 (+0.111), the hard batch of the seed-0 data order seen in every `screen` run since `queue_screen_30`. The largest gradient norm after step 100 is 0.50 (step 110). At this lr L5-pm shows no bump just after warmup, unlike L0 and L5 at 2.4e-3. The router collapses early, as at 6e-4: min effective experts 8.8 of 204 at step 12 (`153`: 13.6 at step 23), with experts at zero load until about step 100. It recovers *faster* than at 6e-4: load spread 105× at step 200 (`153`: 1157×), 11.7× at step 500 (17.0×), 2.9× at step 1000 (5.9×) and 1.6× at the end (2.4×). So the higher lr speeds up L5-pm's routing recovery, as it does L5's and the opposite of L1's (`228`, `233`, `236`).

## Against lr 6e-4, against L5 at the same lr, and against L1 and L0 at their best lr

| step | `153` L5-pm, lr 6e-4 | **`238` L5-pm, lr 2.4e-3** | Δ vs `153` | `229` L5, 2.4e-3 | Δ vs `229` | `224` L1, 1.2e-3 (best) | Δ vs `224` | `227` L0, 2.4e-3 (best) | Δ vs `227` |
|---|---|---|---|---|---|---|---|---|---|
| 100 | 5.4703 | 5.5309 | +0.061 | 5.6130 | −0.082 | 5.9947 | −0.464 | 6.0041 | −0.473 |
| 200 | 4.6386 | 4.6318 | −0.007 | 4.7746 | −0.143 | 5.1154 | −0.484 | 5.2032 | −0.571 |
| 500 | 3.7277 | 3.6022 | −0.126 | 3.6908 | −0.089 | 3.8461 | −0.244 | 3.9012 | −0.299 |
| 1000 | 3.3668 | 3.2546 | −0.112 | 3.3473 | −0.093 | 3.3578 | −0.103 | 3.4102 | −0.156 |
| 1500 | 3.2338 | 3.1024 | −0.131 | 3.2020 | −0.100 | 3.1869 | −0.085 | 3.2332 | −0.131 |
| 1907 (full set) | 3.1942 | **3.0524** | **−0.1418** (−4.44 %, −33.9 $\sigma_\Delta$) | 3.1564 | **−0.1040** (−3.29 %, −24.8 $\sigma_\Delta$) | 3.1318 | **−0.0794** (−2.54 %, −18.9 $\sigma_\Delta$) | 3.1768 | **−0.1244** (−3.92 %, −29.6 $\sigma_\Delta$) |

Rows before the last use 976 windows; the last uses all 5606. $\sigma_\Delta$ = 0.0042 (one seed against one seed, ADR-090).

## ADR-099 §5 gate

`queue_small_17` is armed unless a §1 run failed or `238` is more than 4 $\sigma_\Delta$ (0.0168) above `153`, that is above 3.2110. No §1 run failed (`232`–`237` all exit 0, no divergence), and `238` is 0.1418 *below* `153`. **The gate passes, so `queue_small_17` (`239`/`240`) is armed.**

## Interpretation

Quadrupling the lr gains L5-pm 0.142 nats at 1 B tokens (−33.9 $\sigma_\Delta$). That is close to L5's gain over the same range (−0.176, `110` → `229`) and twice L1's from 6e-4 to its best lr (−0.073, `106` → `224`). As with L5, the gain is won by step 500 and holds to the end. The higher lr also speeds up the router's recovery from its early collapse. At `screen`, at each arm's best lr, L5-pm now leads L1 by 0.0794 (−18.9 $\sigma_\Delta$), against 0.0106 at 6e-4 for both, and L0 by 0.124. It does so at L1's parameters and +4.9 % FLOPs as built (0.601 vs 0.573). This is **not** an H6 reading, for two reasons. It is one seed at `screen`, and `screen` has misread L5-pm before. At 6e-4 it led L1 by 0.0106 at `screen` (`153`), then trailed by 0.0482 (+1.67 %) at `small` (`160`/`161`), a shift of +0.059 against it. The other arms kept 53–68 % of their `screen` lr gain at `small` (`232`–`237`). If L5-pm keeps the same share, its pair would land at about 2.836–2.857, against L1's 2.8413: between 0.006 ahead and 0.016 behind. That is a rough guide only, and it says the H6 question is still open, which is why the pair runs. The `small` pair at 2.4e-3 (`queue_small_17`, about 124 h) decides H6, read against the L1 pair at its best lr (`233`/`236`) and against `160`/`161`. One seed; `screen` only.
