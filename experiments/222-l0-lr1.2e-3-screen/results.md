# 222-l0-lr1.2e-3-screen — L0 (dense) at lr 1.2e-3, `screen`

`python -m scripts.train.train --rung L0 --id 222-l0-lr1.2e-3-screen --tokens 1e9 --micro-batch 4 --seed 0 --lr 0.0012` (queue `queue_screen_30`, gate commit `72d3360`) · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens · config in `config.yaml`, per-step log in `log.jsonl`.

**Bears on:** H6 and every between-architecture comparison, through ADR-094 §2, **which this run triggers**; on its own it is silent on every H. Its comparator is `100-l0-screen`, the same model and launch at lr 6e-4: the config diff against `100` is the lr and keys added to the config since (all at values that leave L0 unchanged), exactly as for `221`.

## Numbers

| | |
|---|---|
| params | 100.1 M total, 75.5 M non-embedding (as `100`) |
| tokens | 1.000 B in 1907 steps |
| lr | 1.2e-3 peak, 2 % warmup, cosine to 10 % |
| final val loss (full held-out, 5606 windows) | **3.2321** nats |
| final val loss, clean subset (ADR-095) | 3.2258 nats |
| final train loss (last step) | 3.2002 |
| throughput | median 71,846 tokens/s aggregate (min 67,860) |
| peak memory per GPU | 6.25 GiB |
| wall-clock | 3.94 h = 3.87 h of steps + 0.06 h evals (0.1 % unaccounted) |
| `n_thermal` | 0 in all 190 samples (hottest card 79.6 °C) |
| seed | 0 |

No loss spike or non-finite value in `train.log`.

## Against lr 6e-4 (and L1)

| step | `100` L0, lr 6e-4 | **`222` L0, lr 1.2e-3** | Δ vs `100` | `106` L1, lr 6e-4 | Δ vs `106` |
|---|---|---|---|---|---|
| 100 | 6.0833 | 6.1237 | +0.040 | 6.2088 | −0.085 |
| 200 | 5.3003 | 5.3691 | +0.069 | 5.3050 | +0.064 |
| 500 | 4.0987 | 4.0534 | −0.045 | 3.9453 | +0.108 |
| 1000 | 3.5507 | 3.4687 | −0.082 | 3.4184 | +0.050 |
| 1500 | 3.3844 | 3.2863 | −0.098 | 3.2543 | +0.032 |
| 1907 (full set) | 3.3358 | **3.2321** | **−0.1037** (−3.11 %, −24.7 $\sigma_\Delta$) | 3.2048 | +0.0273 (6.5 $\sigma_\Delta$) |

Midway rows are on 976 windows; the last on 5606. $\sigma_\Delta$ = 0.0042 (one seed against one seed, ADR-090).

**Is it the code, not the lr?** `100` ran on 2026-09-02 code. `199-l0-qat-late-screen` is L0 at lr 6e-4 on 2026-11-25 code (`d4d0dfd`) with FP4 QAT switched on only for the last 2 % of steps; before that it is plain L0, and it tracks `100` to within 0.0135 at every eval to step 1800 (largest at step 400), within 0.0022 from step 900, and 0.0004 at step 1800. So L0's training did not drift between September and late November. The code between `d4d0dfd` and the gate (`72d3360`: `model/config.py`, `model.py`, `moe.py`, `quant.py`, `train.py`, mostly ADR-093–096) is not checked this way. But a code shift would move `221` and `222` the same way, and they moved in opposite directions by 0.23 and 0.10. `222`'s curve also starts *behind* `100` (+0.04 to +0.07 to step 200, the larger steps during warmup) and overtakes it by step 500. Both point to the lr, not the code.

## Interpretation

Doubling the lr gains dense L0 0.104 nats at 1 B tokens (−24.7 $\sigma_\Delta$), and the lead grows through the run (−0.045 at step 500, −0.082 at 1000, −0.098 at 1500). **This triggers ADR-094 §2:** L0's best lr on the grid {3e-4, 6e-4, 1.2e-3} beats 6e-4 by more than 4 $\sigma_\Delta$. So no between-architecture gap is quoted beyond `screen` until it is re-read at each arm's best lr. That covers every between-architecture figure at `small`, `medium` and 8 k, including ADR-093's lead line (L5 against dense) and every percentage taken against $L_{ref}$; within-architecture comparisons at one lr are untouched. At `screen`, L0 at 1.2e-3 closes 79 % of the 0.131 L1–L0 gap measured at 6e-4. That figure is provisional: L1 at 1.2e-3 (`224`) has not run, and L1 may gain as much. Two limits: one seed; and 1.2e-3 is the top of the grid, so L0's optimum is not bracketed. It may lie higher. Whether "best lr" means the best on the grid or a bracketed optimum is a question to settle once `223`–`226` are in.
