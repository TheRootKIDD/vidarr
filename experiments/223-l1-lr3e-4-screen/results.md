# 223-l1-lr3e-4-screen — L1 (8 experts, top-2) at lr 3e-4, `screen`

`python -m scripts.train.train --rung L1 --id 223-l1-lr3e-4-screen --tokens 1e9 --micro-batch 2 --seed 0 --lr 0.0003` (queue `queue_screen_30`, gate commit `72d3360`) · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens (32 × 2 × 2048 × 4) · config in `config.yaml`, per-step log in `log.jsonl`.

**Bears on:** H6, and on every between-architecture comparison, only through ADR-094's lr check. On its own it is silent on every H. Its comparator is `106-l1-screen`, the same model and launch at lr 6e-4. The config differs from `106`'s only in the lr and in keys added to the config since then, all at values that leave L1 unchanged (as for `221` against `100`).

## Numbers

| | |
|---|---|
| params | 271.2 M total, 246.6 M non-embedding (as `106`) |
| tokens | 1.000 B in 1907 steps |
| lr | 3e-4 peak, 2 % warmup, cosine to 10 % |
| final val loss (full held-out, 5606 windows) | **3.4111** nats |
| final val loss, clean subset (ADR-095) | 3.4051 nats |
| final train loss (last step, main head) | 3.3802 |
| throughput | median 50,275 tokens/s aggregate (min 48,691; `106` ended at 50,142) |
| peak memory per GPU | 8.72 GiB (as `106`) |
| wall-clock | 5.62 h = 5.53 h of steps + 0.08 h evals + 0.01 h checkpoints (0.05 % unaccounted) |
| `n_thermal` | 0 in all 190 samples (hottest card 78.6 °C) |
| routing at the last step | load 0.115–0.138 per expert (uniform 0.125), min effective experts 7.99 of 8, 0 dead |
| seed | 0 |

No non-finite value. The largest rise in train loss over the previous 20 steps (+0.113, step 1645) falls at the same step in `106` (+0.111) and `222` (+0.109). All three runs read the data in the same order, so this is one hard batch, not an instability.

## Against lr 6e-4, and against L0 at the same lr

| step | `106` L1, lr 6e-4 | **`223` L1, lr 3e-4** | Δ vs `106` | `221` L0, lr 3e-4 | L1 − L0 at 3e-4 | L1 − L0 at 6e-4 (`106` − `100`) |
|---|---|---|---|---|---|---|
| 100 | 6.2088 | 6.4065 | +0.198 | 6.3223 | +0.084 | +0.126 |
| 200 | 5.3050 | 5.4253 | +0.120 | 5.4914 | −0.066 | +0.005 |
| 500 | 3.9453 | 4.2266 | +0.281 | 4.4252 | −0.199 | −0.153 |
| 1000 | 3.4184 | 3.6298 | +0.211 | 3.7992 | −0.169 | −0.132 |
| 1500 | 3.2543 | 3.4581 | +0.204 | 3.6185 | −0.160 | −0.130 |
| 1907 (full set) | 3.2048 | **3.4111** | **+0.2063** (+6.44 %, +49 $\sigma_\Delta$) | 3.5681 | **−0.1570** (37 $\sigma_\Delta$) | −0.1310 |

Rows before the last use 976 windows; the last uses all 5606. $\sigma_\Delta$ = 0.0042 (one seed against one seed, ADR-090).

## Interpretation

Halving the lr costs L1 0.206 nats at 1 B tokens (49 $\sigma_\Delta$). At the end of the cosine the gap is still 0.21, so this is not only a slower start: lr 3e-4 is far too low for L1, as it was for L0 (`221`, +0.232). So `223` does not trigger ADR-094 §2, which fires only when some lr beats 6e-4. That rule was already triggered by `222`. At 3e-4 L1 leads L0 by 0.157. At 6e-4 the lead was 0.131, so halving the lr costs dense L0 slightly more (0.026: a difference of differences over four one-seed runs, $\sigma_\Delta$ = 2σ = 0.0059, so 4.4 $\sigma_\Delta$). On this side of the grid the MoE's lead does not shrink. Every arm is at an lr already shown to be too low, though, so this says nothing about the comparison that matters: the arms at their best lr. That needs `224` (L1 at 1.2e-3) beside `222` (L0 at 1.2e-3, which closed 79 % of the 6e-4 gap). One seed. There is no same-code rerun of `106`, but `220` (L1-fg on the merged code, +0.012 against `106`) and the matching config diff give no sign of code drift for the layered MoE.
