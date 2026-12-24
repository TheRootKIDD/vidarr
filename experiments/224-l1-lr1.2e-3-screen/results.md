# 224-l1-lr1.2e-3-screen — L1 (8 experts, top-2) at lr 1.2e-3, `screen`

`python -m scripts.train.train --rung L1 --id 224-l1-lr1.2e-3-screen --tokens 1e9 --micro-batch 2 --seed 0 --lr 0.0012` (queue `queue_screen_30`, gate commit `72d3360`) · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens (32 × 2 × 2048 × 4) · config in `config.yaml`, per-step log in `log.jsonl`.

**Bears on:** H6, and on every between-architecture comparison, through ADR-094's lr check (§2 was already triggered by `222`). On its own it is silent on every H. Its comparator is `106-l1-screen`, the same model and launch at lr 6e-4. The config differs from `106`'s only in the lr and in keys added since then, all at values that leave L1 unchanged (as for `223`). It is also the L1 side of the first same-lr comparison at the top of the grid, against `222` (L0 at 1.2e-3).

## Numbers

| | |
|---|---|
| params | 271.2 M total, 246.6 M non-embedding (as `106`) |
| tokens | 1.000 B in 1907 steps |
| lr | 1.2e-3 peak, 2 % warmup, cosine to 10 % |
| final val loss (full held-out, 5606 windows) | **3.1318** nats |
| final val loss, clean subset (ADR-095) | 3.1256 nats |
| final train loss (last step, main head) | 3.1046 |
| throughput | median 50,214 tokens/s aggregate (min 48,574) |
| peak memory per GPU | 8.72 GiB (as `106`) |
| wall-clock | 5.63 h = 5.54 h of steps + 0.08 h evals + 0.01 h checkpoints (0.05 % unaccounted) |
| `n_thermal` | 0 in all 190 samples (hottest card 78.4 °C) |
| routing, median of the last 100 steps | load 0.076–0.192 per expert (uniform 0.125); min effective experts 7.79 of 8; 0 dead |
| seed | 0 |

No non-finite value. The largest rise in train loss over the previous 20 steps (+0.110) falls at step 1645, as in `106`, `222` and `223`: the same hard batch, not an instability. The largest gradient norm after step 100 is 0.90 (`106`: 1.30).

**Routing is less even at this lr.** Over the last 100 steps the busiest expert takes 0.192 of the load and the idlest 0.076. That is a 2.5× spread, against 1.2× in `106` (0.135 / 0.117) and `223` (0.139 / 0.112). The bias update rate (ADR-004, 0.001) is unchanged while the router's gradient steps are twice as large, which may be the cause. That is untested. No expert is dead, and each still takes at least 0.6× its share. This is recorded and not read further.

## Against lr 6e-4, and against L0 at the same lr

| step | `106` L1, lr 6e-4 | **`224` L1, lr 1.2e-3** | Δ vs `106` | `222` L0, lr 1.2e-3 | L1 − L0 at 1.2e-3 | L1 − L0 at 6e-4 (`106` − `100`) |
|---|---|---|---|---|---|---|
| 100 | 6.2088 | 5.9947 | −0.214 | 6.1237 | −0.129 | +0.125 |
| 200 | 5.3050 | 5.1154 | −0.190 | 5.3691 | −0.254 | +0.005 |
| 500 | 3.9453 | 3.8461 | −0.099 | 4.0534 | −0.207 | −0.153 |
| 1000 | 3.4184 | 3.3578 | −0.061 | 3.4687 | −0.111 | −0.132 |
| 1500 | 3.2543 | 3.1869 | −0.067 | 3.2863 | −0.099 | −0.130 |
| 1907 (full set) | 3.2048 | **3.1318** | **−0.0730** (−2.28 %, −17.4 $\sigma_\Delta$) | 3.2321 | **−0.1003** (−3.10 %, 23.9 $\sigma_\Delta$) | −0.1310 (−3.93 %) |

Rows before the last use 976 windows; the last uses all 5606. $\sigma_\Delta$ = 0.0042 (one seed against one seed, ADR-090).

## Interpretation

Doubling the lr gains L1 0.073 nats at 1 B tokens (−17.4 $\sigma_\Delta$), so L1's best lr on the grid {3e-4, 6e-4, 1.2e-3} is also the top, 1.2e-3, as for L0. Unlike L0's (`222`), L1's lead over 6e-4 does not grow through the run: −0.21 at step 100, −0.10 at 500, then a steady −0.06 to −0.07 from step 1000. **The key reading: at the grid's best lr for both arms, the MoE still beats dense by 0.100 nats (−3.10 %, 23.9 $\sigma_\Delta$).** At 6e-4 the lead was 0.131 (−3.93 %). Dense L0 gains more from the higher lr (0.104 against 0.073). So at lr 6e-4 the MoE's lead was overstated by 0.031 nats (a difference of differences over four one-seed runs: $\sigma_\Delta$ = 2σ = 0.0059, so 5.2 $\sigma_\Delta$), about a quarter of it. The lead survives tuning; it is smaller. This holds at `screen` with one seed. Both optima are unbracketed: 1.2e-3 is the top of the grid for both arms, and L0 is still gaining faster, so the gap at each arm's true optimum may be smaller again. That is the open question for the user once `225`/`226` are in. Until it is settled, ADR-094 §2 still bars quoting any between-architecture gap beyond `screen`.
