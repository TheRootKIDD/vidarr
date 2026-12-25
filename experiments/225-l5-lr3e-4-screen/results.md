# 225-l5-lr3e-4-screen — L5 (recurrent MoE, $N_e$ = 8) at lr 3e-4, `screen`

`python -m scripts.train.train --rung L5 --id 225-l5-lr3e-4-screen --tokens 1e9 --micro-batch 4 --seed 0 --lr 0.0003` (queue `queue_screen_30`, gate commit `72d3360`) · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens · config in `config.yaml`, per-step log in `log.jsonl`.

**Bears on:** H6, and on every between-architecture comparison, only through ADR-094's lr check (§2 was already triggered by `222`). On its own it is silent on every H. Its comparator is `110-l5-screen`, the same model and launch at lr 6e-4. The config differs from `110`'s only in the lr and in keys added since then, all at values that leave L5 unchanged (as for `221`/`223`).

## Numbers

| | |
|---|---|
| params | 77.5 M total, 52.9 M non-embedding (as `110`) |
| tokens | 1.000 B in 1907 steps, $r$ = 8 |
| lr | 3e-4 peak, 2 % warmup, cosine to 10 % |
| final val loss (full held-out, 5606 windows) | **3.5771** nats |
| final val loss, clean subset (ADR-095) | 3.5712 nats |
| final train loss (last step, main head) | 3.5431 |
| throughput | median 49,237 tokens/s aggregate (min 48,087; `110` ended at 48,707) |
| peak memory per GPU | 3.86 GiB |
| wall-clock | 5.71 h = 5.63 h of steps + 0.08 h evals (0.06 % unaccounted) |
| `n_thermal` | 0 in all 190 samples (hottest card 78.8 °C) |
| routing at the last step | load 0.120–0.128 per expert (uniform 0.125), min effective experts 8.00 of 8, 0 dead |
| seed | 0 |

No non-finite value. The largest rise in train loss over the previous 20 steps (+0.108) falls at step 1645, as in `110` (+0.109) and every other run of this queue: the same hard batch, not an instability. The five largest gradient norms (1.38–1.79) all come in steps 164–219, during the fast early descent, and clipping at 1.0 handles them. After step 300 there are none of that size.

## Against lr 6e-4, and against L0 and L1 at the same lr

| step | `110` L5, lr 6e-4 | **`225` L5, lr 3e-4** | Δ vs `110` | L5 − L0 at 3e-4 (`221`) | L5 − L1 at 3e-4 (`223`) | L5 − L0 at 6e-4 | L5 − L1 at 6e-4 |
|---|---|---|---|---|---|---|---|
| 100 | 5.6159 | 5.7587 | +0.143 | −0.564 | −0.648 | −0.467 | −0.593 |
| 200 | 4.7547 | 4.9747 | +0.220 | −0.517 | −0.451 | −0.546 | −0.550 |
| 500 | 3.8804 | 4.2322 | +0.352 | −0.193 | +0.006 | −0.218 | −0.065 |
| 1000 | 3.4995 | 3.7629 | +0.263 | −0.036 | +0.133 | −0.051 | +0.081 |
| 1500 | 3.3697 | 3.6175 | +0.248 | −0.001 | +0.159 | −0.015 | +0.115 |
| 1907 (full set) | 3.3328 | **3.5771** | **+0.2443** (+7.33 %, +58 $\sigma_\Delta$) | **+0.0090** (2.1 $\sigma_\Delta$) | **+0.1660** (40 $\sigma_\Delta$) | −0.0030 | +0.1280 |

Rows before the last use 976 windows; the last uses all 5606. $\sigma_\Delta$ = 0.0042 (one seed against one seed, ADR-090).

## Interpretation

Halving the lr costs L5 0.244 nats at 1 B tokens (58 $\sigma_\Delta$). The gap is still 0.24 at the end of the cosine, so lr 3e-4 is far too low for L5, as for L0 (+0.232) and L1 (+0.206). L5 loses the most of the three. `225` does not trigger ADR-094 §2: that rule fires when some lr beats 6e-4, and `222` already triggered it. At 3e-4 L5 sits 0.009 behind dense L0 (2.1 $\sigma_\Delta$, silent). At 6e-4 it was 0.003 ahead, so it is level with dense at both lrs. It trails L1 by 0.166, against 0.128 at 6e-4. As at 6e-4, L5 leads early (−0.5 against both at step 100–200) and is overtaken through the run. All three arms here are at an lr already shown to be too low, so this run does not bear on the comparison at each arm's best lr. That comparison needs `226` (L5 at 1.2e-3) beside `222` (L0, 3.2321) and `224` (L1, 3.1318). One seed.
