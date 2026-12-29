# 234-l5-lr2.4e-3-small-s0 — L5 (recurrent MoE, shared block, r = 8, $N_e$ = 8) at lr 2.4e-3, `small`, seed 0

`python -m scripts.train.train --rung L5 --id 234-l5-lr2.4e-3-small-s0 --tokens 2.5e9 --micro-batch 4 --seed 0 --lr 0.0024` (queue `queue_small_16`, gate commit `7dbe32d`; the queue's third run) · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens (16 × 4 × 2048 × 4) · config in `config.yaml`, per-step log in `log.jsonl`.

**Bears on:** every between-architecture comparison at `small`, through ADR-099, above all ADR-093's lead line (the design point L5 against dense L0), which ADR-094 §2 suspended until it is re-read at each arm's best lr. Its own reading is silent on every H. As with `132`, it gives no H6 verdict: H6 is stated at matched params, and L5 has 52.9 M non-embedding params against L1's 246.6 M. The parameter-matched arm, L5-pm, runs at this lr as `238`, then as a pair in `queue_small_17`. This is seed 0 of the L5 pair at L5's bracketed best lr (2.4e-3, ADR-098; 4.8e-3 was a near-tie and ADR-099 §3 chose 2.4e-3). Its comparator is `132-l5-small-s0`, the same model, seed and launch at lr 6e-4. The config differs from `132`'s in the lr, plus keys added to the config schema since September at their defaults.

## Numbers

| | |
|---|---|
| params | 77.5 M total, 52.9 M non-embedding (as `132`) |
| tokens | 2.500 B in 4768 steps |
| lr | 2.4e-3 peak, 2 % warmup, cosine to 10 % |
| final val loss (full held-out, 5606 windows) | **2.9607** nats |
| final val loss, clean subset (ADR-095) | 2.9546 nats (`132` predates ADR-095) |
| final train loss (last step) | 2.9751 total, 2.9671 main head |
| throughput | median 49,282 tokens/s aggregate (min 45,906; `132` 49,232) |
| peak memory per GPU | 3.86 GiB |
| wall-clock | 14.24 h = 13.92 h of logged steps + 0.16 h evals + 0.01 h checkpoints (the remainder is the 48 eval steps' own training time, which the log does not row) |
| `n_thermal` | 0 in all 476 samples (hottest card 80.2 °C) |
| seed | 0 |

No non-finite value and no divergence (ADR-099 §4 does not apply). The largest rises in train loss over the previous 20 steps are step 4762 (+0.134), the recurring late hard batch; step 112 (+0.132), a one-step bump (5.364 at step 110, 5.482 at 112, 5.363 by 115); and step 2536 (+0.116), another recurring batch. The largest gradient norm after step 100 is 0.87 (step 112, the same bump), against 1.44 in `132` (step 125).

**Routing.** The final routing is even. Over the last 100 steps the median expert load runs from 0.121 to 0.129 (1.07× spread; `132` 1.06×), the effective number of experts is 8.00 of 8, and no expert is dead. Unlike L1, L5 recovers *faster* at the higher lr. The early collapse around step 50 is sharper than `132`'s, but the load spread is back to 2.8× by step 100 and 1.2× by step 500 (`132`: 3.3× and 2.8×).

## Against lr 6e-4 (`132`, same seed; `133` for the seed spread)

| step | `132` L5, lr 6e-4, s0 | `133` L5, lr 6e-4, s1 | **`234` L5, lr 2.4e-3, s0** | Δ vs `132` |
|---|---|---|---|---|
| 100 | 5.6986 | 5.6983 | 5.5056 | −0.193 |
| 200 | 4.7568 | 4.7554 | 4.5765 | −0.180 |
| 500 | 3.8561 | 3.8977 | 3.6435 | −0.213 |
| 1000 | 3.4914 | 3.4923 | 3.3521 | −0.139 |
| 1500 | 3.3481 | 3.3462 | 3.2316 | −0.117 |
| 2000 | 3.2627 | 3.2565 | 3.1555 | −0.107 |
| 2500 | 3.2008 | 3.1948 | 3.0985 | −0.102 |
| 3000 | 3.1541 | 3.1485 | 3.0499 | −0.104 |
| 3500 | 3.1187 | 3.1136 | 3.0100 | −0.109 |
| 4000 | 3.0940 | 3.0884 | 2.9804 | −0.114 |
| 4500 | 3.0782 | 3.0720 | 2.9616 | −0.117 |
| 4768 (full set) | 3.0778 | 3.0717 | **2.9607** | **−0.1171** (−3.80 %, −27.9 $\sigma_\Delta$) |

Rows before the last use 976 windows; the last uses all 5606. $\sigma_\Delta$ = 0.0042 (one seed against one seed, ADR-090).

## The lr gain at `screen` and at `small`, and seed 0 against L0 and L1

| | L5 at 6e-4 | L5 at 2.4e-3 | gain (share of `screen`'s) |
|---|---|---|---|
| `screen` (1 B tokens) | 3.3328 (`110`) | 3.1564 (`229`) | −0.1764 |
| `small`, seed 0 | 3.0778 (`132`) | **2.9607** (`234`) | −0.1171 (66 %; L0 52 %, L1 53 %) |

| seed 0, at `small` | at lr 6e-4 | at each arm's best lr (provisional, one seed) | at each arm's best lr, `screen` |
|---|---|---|---|
| L5 − L0 | +0.0807 (`132` − `116`) | **+0.0469** (`234` − `232`; +1.61 %, 11.2 $\sigma_\Delta$) | −0.0204 |
| L5 − L1 | +0.1970 (`132` − `130`) | **+0.1185** (`234` − `233`; +4.17 %, 28.2 $\sigma_\Delta$) | +0.0246 |

## Interpretation

At L5's bracketed best lr, L5 at `small` reaches 2.9607, 0.1171 below the same seed at 6e-4 (−27.9 $\sigma_\Delta$, one seed). That is 66 % of the gain the same lr change gave at `screen`, a larger share than dense L0's 52 % or L1's 53 %. So the untuned lr hurt the recurrent design most at `small` too. The higher lr also speeds L5's routing recovery, where it slowed L1's. The run is stable. On seed 0 alone, at each arm's best lr, **the design point is still worse than dense at `small`: L5 − L0 = +0.0469 (+1.61 %)**, against +0.0807 at 6e-4. Tuning the lr removes 42 % of L5's deficit to dense at `small`, not all of it. At `screen` the same comparison had L5 *ahead* by 0.0204, so `screen` again fails to predict `small` for this arm. L5 trails L1 by 0.1185 (+0.197 at 6e-4). These are provisional one-seed figures. The `small` record, and ADR-093's lead line restated from it, are read pair against pair ($\sigma_\Delta$ 0.0030) once `235`–`237` are done. One seed.
