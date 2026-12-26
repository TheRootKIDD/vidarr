# 231-l5-lr4.8e-3-screen — L5 (recurrent MoE, $N_e$ = 8) at lr 4.8e-3, `screen`

`python -m scripts.train.train --rung L5 --id 231-l5-lr4.8e-3-screen --tokens 1e9 --micro-batch 4 --seed 0 --lr 0.0048` (queue `queue_screen_31`, gate commit `27f6dd5`; run because `229` beat `226` by more than 4 $\sigma_\Delta$, ADR-098 §1; the queue's last run, QUEUE DONE 2026-12-26 12:52) · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens · config in `config.yaml`, per-step log in `log.jsonl`.

**Bears on:** H6 and every between-architecture comparison, through ADR-098's lr bracket. On its own it is silent on every H. Its comparator is `229-l5-lr2.4e-3-screen`, the same model and launch at lr 2.4e-3. The config differs from `229`'s only in the lr.

## Numbers

| | |
|---|---|
| params | 77.5 M total, 52.9 M non-embedding (as `110`/`226`/`229`) |
| tokens | 1.000 B in 1907 steps, $r$ = 8 |
| lr | 4.8e-3 peak, 2 % warmup, cosine to 10 % |
| final val loss (full held-out, 5606 windows) | **3.1662** nats |
| final val loss, clean subset (ADR-095) | 3.1598 nats (`229`: 3.1501) |
| final train loss (last step, main head) | 3.1352 |
| throughput | median 49,229 tokens/s aggregate (min 45,933) |
| peak memory per GPU | 3.86 GiB |
| wall-clock | 5.71 h = 5.63 h of steps + 0.08 h evals (0.06 % unaccounted) |
| `n_thermal` | 0 in all 190 samples (hottest card 78.8 °C) |
| routing, median of the last 100 steps | load 0.121–0.129 per expert (uniform 0.125), as at every lr; min effective experts 8.00 of 8; 0 dead |
| seed | 0 |

No non-finite value and no divergence, so by ADR-098 §2 this run does not bracket L5 by failure. The largest rises in train loss over the previous 20 steps fall at steps 16 (+0.111) and 13 (+0.108), inside warmup, at a loss near 8, and at step 1645 (+0.109), the hard batch seen in every run of `queue_screen_30`/`31`. The largest gradient norm after step 100 is 0.55 (step 118), lower than at 2.4e-3 (0.65). The router dips for longer than at 2.4e-3 (min effective experts 3.5 at step 50, 4 slots below a tenth of uniform, 3 still at step 100) and is even by step 300.

## Against lr 2.4e-3 and 1.2e-3, and against L0 at the same lr

| step | `110` L5, lr 6e-4 | `226` L5, lr 1.2e-3 | `229` L5, lr 2.4e-3 | **`231` L5, lr 4.8e-3** | Δ vs `229` | Δ vs `226` | L5 − L0 at 4.8e-3 (`230`) |
|---|---|---|---|---|---|---|---|
| 100 | 5.6159 | 5.5907 | 5.6130 | 5.7192 | +0.106 | +0.129 | −0.421 |
| 200 | 4.7547 | 4.7326 | 4.7746 | 4.8145 | +0.040 | +0.082 | −0.643 |
| 500 | 3.8804 | 3.7215 | 3.6908 | 3.7718 | +0.081 | +0.050 | −0.682 |
| 1000 | 3.4995 | 3.3770 | 3.3473 | 3.3852 | +0.038 | +0.008 | −0.364 |
| 1500 | 3.3697 | 3.2423 | 3.2020 | 3.2199 | +0.018 | −0.022 | −0.280 |
| 1907 (full set) | 3.3328 | 3.2002 | 3.1564 | **3.1662** | **+0.0098** (+0.31 %, 2.3 $\sigma_\Delta$) | −0.0340 (−8.1 $\sigma_\Delta$) | −0.2498 |

Rows before the last use 976 windows; the last uses all 5606. $\sigma_\Delta$ = 0.0042 (one seed against one seed, ADR-090). L1 has no 4.8e-3 run (bracketed at 1.2e-3 by `228`). The gap to `229` is still closing at the end: +0.0179 at step 1500, +0.0128 at 1700, +0.0099 at 1900.

## The three arms across the lr grid (final val loss, `screen`, one seed each)

| lr | L0 (dense) | L1 (MoE, 8 × top-2) | L5 (recurrent MoE) |
|---|---|---|---|
| 3e-4 | 3.5681 (`221`) | 3.4111 (`223`) | 3.5771 (`225`) |
| 6e-4 | 3.3358 (`100`) | 3.2048 (`106`) | 3.3328 (`110`) |
| 1.2e-3 | 3.2321 (`222`) | **3.1318** (`224`) | 3.2002 (`226`) |
| 2.4e-3 | **3.1768** (`227`) | 3.1711 (`228`) | **3.1564** (`229`) |
| 4.8e-3 | 3.4160 (`230`) | — | 3.1662 (`231`) |
| best lr | 2.4e-3, bracketed | 1.2e-3, bracketed | 2.4e-3, bracketed; **4.8e-3 within 4 $\sigma_\Delta$** |
| FLOPs as built (GFLOP/token, ADR-093) | 0.566 | 0.573 | 0.600 |

## Interpretation

Doubling the lr past 2.4e-3 costs L5 0.0098 nats (2.3 $\sigma_\Delta$), so by ADR-098 §3 L5's best lr is 2.4e-3, bracketed (1.2e-3 is worse by 0.044). **But 4.8e-3 is within 4 $\sigma_\Delta$ of it, so that is reported as a near-tie.** Which of the two L5 uses at `small` is for the re-read ADR (§4). L5's curve is flat across 2.4e-3–4.8e-3, where dense L0 falls off a cliff (+0.239 at 4.8e-3, `230`) and L1 already loses 0.039 at 2.4e-3 (`228`). The recurrent MoE tolerates the highest lr of the three arms, and its router stays even at every lr. **The gaps at each arm's best lr are now final at `screen`** (one seed each; `post_queue31/report.txt`): L1 − L0 = −0.0450 (−1.42 %, 10.7 $\sigma_\Delta$); **L5 − L0 = −0.0204 (−0.64 %, 4.9 $\sigma_\Delta$)**, at +5.9 % FLOPs as built; L5 − L1 = +0.0246 (+0.79 %, 5.9 $\sigma_\Delta$). At lr 6e-4 these were −0.131, −0.003 and +0.128. So untuned lrs overstated the MoE's lead over dense by two thirds, and 81 % of L5's deficit to L1 was the lr. The near-tie matters for one reading. With L5 at 4.8e-3 instead, L5 − L0 would be −0.0106 (2.5 $\sigma_\Delta$, silent) and L5 − L1 +0.0344. L5's lead over dense therefore rests on the choice between the tied points. L5's best lr (2.4e-3 or 4.8e-3) differs from L1's (1.2e-3) either way, so by ADR-094 §2 L5-pm is owed in the `small` re-reads. None of this is quoted beyond `screen` until those re-reads run (ADR-098 §4, I63).
