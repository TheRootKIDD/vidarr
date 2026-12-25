# 226-l5-lr1.2e-3-screen — L5 (recurrent MoE, $N_e$ = 8) at lr 1.2e-3, `screen`

`python -m scripts.train.train --rung L5 --id 226-l5-lr1.2e-3-screen --tokens 1e9 --micro-batch 4 --seed 0 --lr 0.0012` (queue `queue_screen_30`, gate commit `72d3360`; the queue's last run, QUEUE DONE 2026-12-25 07:03) · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens · config in `config.yaml`, per-step log in `log.jsonl`.

**Bears on:** H6, and on every between-architecture comparison, through ADR-094's lr check (§2 was already triggered by `222`). On its own it is silent on every H. Its comparator is `110-l5-screen`, the same model and launch at lr 6e-4. The config differs from `110`'s only in the lr and in keys added since then, all at values that leave L5 unchanged (as for `225`). With `222` (L0) and `224` (L1) it completes the comparison of the three arms at the grid's top lr.

## Numbers

| | |
|---|---|
| params | 77.5 M total, 52.9 M non-embedding (as `110`) |
| tokens | 1.000 B in 1907 steps, $r$ = 8 |
| lr | 1.2e-3 peak, 2 % warmup, cosine to 10 % |
| final val loss (full held-out, 5606 windows) | **3.2002** nats |
| final val loss, clean subset (ADR-095) | 3.1939 nats |
| final train loss (last step, main head) | 3.1700 |
| throughput | median 49,296 tokens/s aggregate (min 47,649) |
| peak memory per GPU | 3.86 GiB |
| wall-clock | 5.70 h = 5.62 h of steps + 0.08 h evals (0.06 % unaccounted) |
| `n_thermal` | 0 in all 190 samples (hottest card 79.2 °C) |
| routing, median of the last 100 steps | load 0.121–0.129 per expert (uniform 0.125), as in `110` and `225`; min effective experts 8.00 of 8; 0 dead |
| seed | 0 |

No non-finite value. The largest rise in train loss over the previous 20 steps (+0.108) falls at step 1645: the same hard batch as in every run of this queue. The largest gradient norm after step 100 is 0.93 (step 128, in warmup). Unlike L1 at this lr (`224`, a 2.5× load spread), L5's routing stays as even as at 6e-4.

## Against lr 6e-4, and against L0 and L1 at the same lr

| step | `110` L5, lr 6e-4 | **`226` L5, lr 1.2e-3** | Δ vs `110` | L5 − L0 at 1.2e-3 (`222`) | L5 − L1 at 1.2e-3 (`224`) | L5 − L0 at 6e-4 | L5 − L1 at 6e-4 |
|---|---|---|---|---|---|---|---|
| 100 | 5.6159 | 5.5907 | −0.025 | −0.533 | −0.404 | −0.467 | −0.593 |
| 200 | 4.7547 | 4.7326 | −0.022 | −0.637 | −0.383 | −0.546 | −0.550 |
| 500 | 3.8804 | 3.7215 | −0.159 | −0.332 | −0.125 | −0.218 | −0.065 |
| 1000 | 3.4995 | 3.3770 | −0.122 | −0.092 | +0.019 | −0.051 | +0.081 |
| 1500 | 3.3697 | 3.2423 | −0.127 | −0.044 | +0.055 | −0.015 | +0.115 |
| 1907 (full set) | 3.3328 | **3.2002** | **−0.1326** (−3.98 %, −31.7 $\sigma_\Delta$) | **−0.0319** (−0.99 %, −7.6 $\sigma_\Delta$) | **+0.0684** (+2.18 %, 16.3 $\sigma_\Delta$) | −0.0030 | +0.1280 |

Rows before the last use 976 windows; the last uses all 5606. $\sigma_\Delta$ = 0.0042 (one seed against one seed, ADR-090).

## The three arms at each lr (final val loss, `screen`, one seed each)

| lr | L0 (dense) | L1 (MoE, 8 × top-2) | L5 (recurrent MoE) |
|---|---|---|---|
| 3e-4 | 3.5681 (`221`) | 3.4111 (`223`) | 3.5771 (`225`) |
| 6e-4 | 3.3358 (`100`) | 3.2048 (`106`) | 3.3328 (`110`) |
| 1.2e-3 | **3.2321** (`222`) | **3.1318** (`224`) | **3.2002** (`226`) |
| gain 6e-4 → 1.2e-3 | −0.104 | −0.073 | −0.133 |
| FLOPs as built (GFLOP/token, ADR-093) | 0.566 | 0.573 | 0.600 |

## Interpretation

Doubling the lr gains L5 0.133 nats at 1 B tokens (−31.7 $\sigma_\Delta$), the most of the three arms. As with L1, the lead over 6e-4 is set by mid-run (−0.16 at step 500, then −0.12 to −0.13). So every arm's best lr on the grid is its top, 1.2e-3. **At that lr the ranking changes at `screen`:** L5 now beats dense L0 by 0.032 (−0.99 %, −7.6 $\sigma_\Delta$), where at 6e-4 the two were level (−0.003). It trails L1 by 0.068, against 0.128 at 6e-4: 47 % of the L5–L1 gap at 6e-4 was the lr. Both changes clear the noise on a difference of differences (four one-seed runs, $\sigma_\Delta$ = 0.0059): −0.029 against L0 (4.9 $\sigma_\Delta$), −0.060 against L1 (10.1 $\sigma_\Delta$). L5 still spends +5.9 % more FLOPs as built than L0 for its 0.99 %. Three limits. One seed. No optimum is bracketed: all three arms are best at the grid's top, and they gain at different rates (L5 > L0 > L1), so readings at 1.2e-3 are not readings at each arm's optimum. And `screen` did not predict `small` at 6e-4: there L5 was level with dense at `screen` but +2.64 % worse at `small`. ADR-094 §2 therefore still stands. No between-architecture gap beyond `screen` is quoted until the arms are re-read at their best lr, and what "best" means (the grid's top, or a bracketed optimum) is the user's call. By ADR-094 §2's second clause, L5-pm does not run: L5's best lr on the grid equals L1's.
