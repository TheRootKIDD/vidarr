# 229-l5-lr2.4e-3-screen — L5 (recurrent MoE, $N_e$ = 8) at lr 2.4e-3, `screen`

`python -m scripts.train.train --rung L5 --id 229-l5-lr2.4e-3-screen --tokens 1e9 --micro-batch 4 --seed 0 --lr 0.0024` (queue `queue_screen_31`, gate commit `27f6dd5`) · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens · config in `config.yaml`, per-step log in `log.jsonl`.

**Bears on:** H6 and every between-architecture comparison, through ADR-098's lr bracket (ADR-094 §2 is already triggered). On its own it is silent on every H. Its comparator is `226-l5-lr1.2e-3-screen`, the same model and launch at lr 1.2e-3. The config differs from `226`'s only in the lr. With `227` (L0) and `228` (L1) it completes the comparison of the three arms at 2.4e-3.

## Numbers

| | |
|---|---|
| params | 77.5 M total, 52.9 M non-embedding (as `110`/`226`) |
| tokens | 1.000 B in 1907 steps, $r$ = 8 |
| lr | 2.4e-3 peak, 2 % warmup, cosine to 10 % |
| final val loss (full held-out, 5606 windows) | **3.1564** nats |
| final val loss, clean subset (ADR-095) | 3.1501 nats (`226`: 3.1939) |
| final train loss (last step, main head) | 3.1268 |
| throughput | median 49,126 tokens/s aggregate (min 45,936) |
| peak memory per GPU | 3.86 GiB (as `226`) |
| wall-clock | 5.72 h = 5.64 h of steps + 0.08 h evals (0.06 % unaccounted) |
| `n_thermal` | 0 in all 190 samples (hottest card 79.9 °C) |
| routing, median of the last 100 steps | load 0.120–0.130 per expert (uniform 0.125), as in `110`/`225`/`226`; min effective experts 8.00 of 8; 0 dead |
| seed | 0 |

No non-finite value and no divergence, so by ADR-098 §2 this run does not bracket L5. The largest rise in train loss over the previous 20 steps (+0.159) falls at step 32, inside warmup (38 steps): one step (6.707 at step 30, 6.866 at step 32, 6.622 at step 34) with a gradient norm of 1.35; `226` has none there. Next come step 1645 (+0.106), the hard batch seen in every run of `queue_screen_30`/`31`, and step 1697 (+0.103). The largest gradient norm after step 100 is 0.65 (step 117). The router dips early (min effective experts 3.1 at step 10, 5 slots below a tenth of uniform) and is even again by step 100. Unlike L1 at this lr (`228`, an 8.9× load spread at the end), L5's routing stays as even as at 6e-4.

## Against lr 1.2e-3 and 6e-4, and against L0 and L1 at the same lr

| step | `110` L5, lr 6e-4 | `226` L5, lr 1.2e-3 | **`229` L5, lr 2.4e-3** | Δ vs `226` | Δ vs `110` | L5 − L0 at 2.4e-3 (`227`) | L5 − L1 at 2.4e-3 (`228`) | L5 − L0 at 1.2e-3 | L5 − L1 at 1.2e-3 |
|---|---|---|---|---|---|---|---|---|---|
| 100 | 5.6159 | 5.5907 | 5.6130 | +0.022 | −0.003 | −0.391 | −0.533 | −0.533 | −0.404 |
| 200 | 4.7547 | 4.7326 | 4.7746 | +0.042 | +0.020 | −0.429 | −0.600 | −0.637 | −0.383 |
| 500 | 3.8804 | 3.7215 | 3.6908 | −0.031 | −0.190 | −0.210 | −0.327 | −0.332 | −0.125 |
| 1000 | 3.4995 | 3.3770 | 3.3473 | −0.030 | −0.152 | −0.063 | −0.089 | −0.092 | +0.019 |
| 1500 | 3.3697 | 3.2423 | 3.2020 | −0.040 | −0.168 | −0.031 | −0.032 | −0.044 | +0.055 |
| 1907 (full set) | 3.3328 | 3.2002 | **3.1564** | **−0.0438** (−1.37 %, −10.4 $\sigma_\Delta$) | −0.1764 (−5.29 %) | **−0.0204** (−0.64 %, −4.9 $\sigma_\Delta$) | **−0.0147** (−0.46 %, −3.5 $\sigma_\Delta$) | −0.0319 | +0.0684 |

Rows before the last use 976 windows; the last uses all 5606. $\sigma_\Delta$ = 0.0042 (one seed against one seed, ADR-090).

## The three arms at each lr (final val loss, `screen`, one seed each)

| lr | L0 (dense) | L1 (MoE, 8 × top-2) | L5 (recurrent MoE) |
|---|---|---|---|
| 3e-4 | 3.5681 (`221`) | 3.4111 (`223`) | 3.5771 (`225`) |
| 6e-4 | 3.3358 (`100`) | 3.2048 (`106`) | 3.3328 (`110`) |
| 1.2e-3 | 3.2321 (`222`) | **3.1318** (`224`, best, bracketed) | 3.2002 (`226`) |
| 2.4e-3 | 3.1768 (`227`) | 3.1711 (`228`) | 3.1564 (`229`) |
| 4.8e-3 | `230` running | — (bracketed) | `231` queued |
| FLOPs as built (GFLOP/token, ADR-093) | 0.566 | 0.573 | 0.600 |

## Interpretation

Doubling the lr again gains L5 0.044 nats at 1 B tokens (−10.4 $\sigma_\Delta$), less than the 0.133 from 6e-4 to 1.2e-3 but past ADR-098's 4 $\sigma_\Delta$ line. So L5 is not bracketed. The queue has logged L0's 4.8e-3 run (`230`, running), and its loop gives L5 its 4.8e-3 run as `231` after `230`. Unlike the gain from 6e-4 to 1.2e-3, which was won by mid-run, this one starts behind (+0.02 to +0.04 to step 200, the larger warmup steps) and grows from step 500 to the end. L5 tolerates the high lr that hurt L1: its routing stays even, where L1's router recovered only slowly from its early collapse. **L5's best lr is now at least 2.4e-3 and so differs from L1's (1.2e-3), whatever `231` gives. By ADR-094 §2's second clause, L5-pm is therefore owed in the `small` re-reads** (it was not owed after `queue_screen_30`). At each arm's best lr so far, L5 (2.4e-3) trails L1 (1.2e-3) by 0.0246 (+0.79 %, 5.9 $\sigma_\Delta$), against 0.068 at 1.2e-3 for both and 0.128 at 6e-4. It beats L0 (2.4e-3, not yet bracketed) by 0.0204 (4.9 $\sigma_\Delta$) at +5.9 % FLOPs as built. At the same lr of 2.4e-3, L5 is ahead of both arms, but the 0.0147 over L1 is 3.5 $\sigma_\Delta$, short of the 4 $\sigma_\Delta$ line, and 2.4e-3 is past L1's optimum. None of these is a final gap: L0 and L5 are still to be bracketed. One seed; `screen` only.
