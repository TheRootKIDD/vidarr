# 228-l1-lr2.4e-3-screen — L1 (MoE, 8 experts, top-2) at lr 2.4e-3, `screen`

`python -m scripts.train.train --rung L1 --id 228-l1-lr2.4e-3-screen --tokens 1e9 --micro-batch 2 --seed 0 --lr 0.0024` (queue `queue_screen_31`, gate commit `27f6dd5`) · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens · config in `config.yaml`, per-step log in `log.jsonl`.

**Bears on:** every between-architecture comparison, through ADR-098's lr bracket (ADR-094 §2 is already triggered). On its own it is silent on every H. Its comparator is `224-l1-lr1.2e-3-screen`, the same model and launch at lr 1.2e-3. The config differs from `224`'s only in the lr.

## Numbers

| | |
|---|---|
| params | 271.2 M total, 246.6 M non-embedding (as `106`/`224`) |
| tokens | 1.000 B in 1907 steps |
| lr | 2.4e-3 peak, 2 % warmup, cosine to 10 % |
| final val loss (full held-out, 5606 windows) | **3.1711** nats |
| final val loss, clean subset (ADR-095) | 3.1649 nats (`224`: 3.1256) |
| final train loss (last step) | 3.1423 |
| throughput | median 50,055 tokens/s aggregate (min 46,801) |
| peak memory per GPU | 8.72 GiB (as `224`) |
| wall-clock | 5.65 h = 5.56 h of steps + 0.08 h evals + 0.01 h checkpoints (0.07 % unaccounted) |
| `n_thermal` | 0 in all 190 samples (hottest card 78.8 °C) |
| routing, median of the last 100 steps | load 0.027–0.241 per expert (uniform 0.125): an 8.9× spread, against 2.5× in `224` and 1.2× in `106`; min effective experts 6.93 of 8 (`224`: 7.79); 0 dead |
| seed | 0 |

No non-finite value and no divergence, so by ADR-098 §2 this run does not bracket L1 by failure; it brackets it by its loss (below). The largest rise in train loss over the previous 20 steps (+0.109) falls at step 1645, the same hard batch as in every run of `queue_screen_30`/`31`; then steps 1697 (+0.106) and 1720 (+0.104). The largest gradient norm after step 100 is 0.89 at step 1475: one step, with the loss unmoved (3.274 → 3.239 → 3.214) and norms of 0.13–0.15 on either side. `224`'s peak was 0.90 (step 217).

**Routing.** As in `224`, the router collapses at the start: by step 10, one layer routes to two experts (min effective experts 2.0), and 67 expert slots (layers × experts) are below a tenth of the uniform load. `224` recovered by step 300 (2 such slots); `228` recovers far more slowly (10 at step 300, 4 at 396, 2 at 1074, 1 at 1413, 0 at the end), and its final load spread is 8.9×, against 2.5×. The mid-run deficit tracks this: `228` is 0.17–0.26 behind `224` at steps 200–500, while the dense arm at the same doubling (`227` vs `222`) is 0.15–0.17 *ahead* there.

## Against lr 1.2e-3 and 6e-4, and against L0 at the same lr

| step | `106` L1, lr 6e-4 | `224` L1, lr 1.2e-3 | **`228` L1, lr 2.4e-3** | Δ vs `224` | Δ vs `106` | `227` L0, lr 2.4e-3 | L1 − L0 at 2.4e-3 | L1 − L0 at 1.2e-3 |
|---|---|---|---|---|---|---|---|---|
| 100 | 6.2088 | 5.9947 | 6.1459 | +0.151 | −0.063 | 6.0041 | +0.142 | −0.129 |
| 200 | 5.3050 | 5.1154 | 5.3749 | +0.260 | +0.070 | 5.2032 | +0.172 | −0.254 |
| 500 | 3.9453 | 3.8461 | 4.0175 | +0.171 | +0.072 | 3.9012 | +0.116 | −0.207 |
| 1000 | 3.4184 | 3.3578 | 3.4359 | +0.078 | +0.018 | 3.4102 | +0.026 | −0.111 |
| 1500 | 3.2543 | 3.1869 | 3.2339 | +0.047 | −0.020 | 3.2332 | +0.001 | −0.099 |
| 1907 (full set) | 3.2048 | 3.1318 | **3.1711** | **+0.0393** (+1.25 %, 9.4 $\sigma_\Delta$) | −0.0337 | 3.1768 | **−0.0057** (−1.4 $\sigma_\Delta$) | −0.1003 |

Rows before the last use 976 windows; the last uses all 5606. $\sigma_\Delta$ = 0.0042 (one seed against one seed, ADR-090).

## L1 across the lr grid (final val loss, `screen`, one seed)

| lr | 3e-4 (`223`) | 6e-4 (`106`) | **1.2e-3 (`224`)** | 2.4e-3 (`228`) |
|---|---|---|---|---|
| val loss | 3.4111 | 3.2048 | **3.1318** | 3.1711 |
| change from the lr below | — | −0.206 | −0.073 | +0.039 |

## Interpretation

Doubling the lr past 1.2e-3 costs L1 0.039 nats at 1 B tokens (9.4 $\sigma_\Delta$). **So L1's optimum is bracketed: its best lr is 1.2e-3**, with both neighbours worse by more than 4 $\sigma_\Delta$ (6e-4 by 0.073, 2.4e-3 by 0.039), so it is not a near-tie under ADR-098 §3. No 4.8e-3 run for L1. The loss follows the router: at 2.4e-3 the early routing collapse, which `224` also had, takes about four times as long to clear, and the run ends with an 8.9× load spread. At the same lr, the MoE and dense are now level (−0.006, 1.4 $\sigma_\Delta$), but that is a reading at an lr past L1's optimum, not the gap ADR-098 asks for. The gap at each arm's best lr so far is L1 at 1.2e-3 against L0 at 2.4e-3: **−0.0450 (−1.42 %, 10.7 $\sigma_\Delta$)**, against −0.100 when both were at 1.2e-3 and −0.131 at 6e-4. L0 is not bracketed yet (`230`, L0 at 4.8e-3, runs after `229`), so this gap may shrink again. Whether L5-pm runs (ADR-094 §2) depends on whether L5's best lr is also 1.2e-3; `229` (L5 at 2.4e-3) is running. One seed; `screen` only.
