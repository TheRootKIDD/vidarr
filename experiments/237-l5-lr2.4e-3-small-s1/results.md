# 237-l5-lr2.4e-3-small-s1 — L5 (recurrent MoE, shared block, r = 8, $N_e$ = 8) at lr 2.4e-3, `small`, seed 1: the L5 pair at its best lr is 2.9543, still +1.46 % behind dense

`python -m scripts.train.train --rung L5 --id 237-l5-lr2.4e-3-small-s1 --tokens 2.5e9 --micro-batch 4 --seed 1 --lr 0.0024` (queue `queue_small_16`, gate commit `7dbe32d`; the queue's sixth run, the last of ADR-099 §1) · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens (16 × 4 × 2048 × 4) · config in `config.yaml`, per-step log in `log.jsonl`.

**Bears on:** ADR-093's lead line (the design point L5 against dense L0), re-read at each arm's best lr as ADR-094 §2 requires; with it, every between-architecture gap at `small`. It completes the L5 pair at L5's bracketed best lr (2.4e-3, ADR-098/099 §3). On H6 it is silent: L5 is not parameter-matched to L1 (52.9 M against 246.6 M non-embedding); L5-pm at this lr runs as `238` (`screen`) and `queue_small_17`. Its comparators are `133-l5-small-s1` (same seed at lr 6e-4) and, for the pair, `132`/`133` (3.0748). The config differs from `234`'s only in the id and seed.

## Numbers

| | |
|---|---|
| params | 77.5 M total, 52.9 M non-embedding |
| tokens | 2.500 B in 4768 steps |
| lr | 2.4e-3 peak, 2 % warmup, cosine to 10 % |
| final val loss (full held-out, 5606 windows) | **2.9480** nats |
| final val loss, clean subset (ADR-095) | 2.9418 nats (`234`: 2.9546) |
| final train loss (last step) | 2.9362 total, 2.9282 main head |
| throughput | median 49,247 tokens/s aggregate (min 45,910; `133` 49,171) |
| peak memory per GPU | 3.86 GiB |
| wall-clock | 14.25 h = 13.93 h of logged steps + 0.16 h evals + 0.01 h checkpoints (the remainder is the 48 eval steps' own training time) |
| `n_thermal` | 0 in all 476 samples (hottest card 81.0 °C) |
| seed | 1 |

No non-finite value and no divergence (ADR-099 §4 does not apply). The three largest rises in train loss over the previous 20 steps fall on seed 1's hard batches: step 3633 (+0.125), 4164 (+0.116) and 4333 (+0.114), the same three as in `133`. Unlike in `232`, `234` and `235`, no bump just after warmup is among its largest rises (every rise before step 3000 is under +0.114). The largest gradient norm after step 100 is 0.73 (step 111), against 1.54 in `133` (step 109).

**Routing.** The final routing is even. Over the last 100 steps the median expert load runs from 0.121 to 0.130 (1.07× spread; `133` 1.07×), the effective number of experts is 8.00 of 8, and no expert is dead. As in `234`, the higher lr does not slow L5's routing recovery. The load spread is 7.9× at step 50 and 1.5× at step 500 (`133`: 4.0× and 2.3×), and 1.1× for both by step 1000.

## Against lr 6e-4 (`133`, same seed) and against seed 0 (`234`)

| step | `133` L5, lr 6e-4, s1 | `234` L5, lr 2.4e-3, s0 | **`237` L5, lr 2.4e-3, s1** | Δ vs `133` |
|---|---|---|---|---|
| 100 | 5.6983 | 5.5056 | 5.4693 | −0.229 |
| 200 | 4.7554 | 4.5765 | 4.5395 | −0.216 |
| 500 | 3.8977 | 3.6435 | 3.6235 | −0.274 |
| 1000 | 3.4923 | 3.3521 | 3.3437 | −0.149 |
| 1500 | 3.3462 | 3.2316 | 3.2249 | −0.121 |
| 2000 | 3.2565 | 3.1555 | 3.1438 | −0.113 |
| 2500 | 3.1948 | 3.0985 | 3.0854 | −0.109 |
| 3000 | 3.1485 | 3.0499 | 3.0379 | −0.111 |
| 3500 | 3.1136 | 3.0100 | 2.9990 | −0.115 |
| 4000 | 3.0884 | 2.9804 | 2.9684 | −0.120 |
| 4500 | 3.0720 | 2.9616 | 2.9487 | −0.123 |
| 4768 (full set) | 3.0717 | 2.9607 | **2.9480** | **−0.1237** (−4.03 %, −29.5 $\sigma_\Delta$) |

Rows before the last use 976 windows; the last uses all 5606. $\sigma_\Delta$ = 0.0042 (one seed against one seed, ADR-090).

## The L5 pair at lr 2.4e-3

| | lr 6e-4 (`132`/`133`) | **lr 2.4e-3 (`234`/`237`)** |
|---|---|---|
| seed 0 | 3.0778 | 2.9607 |
| seed 1 | 3.0717 | 2.9480 |
| pair mean | 3.0748 | **2.9543** |
| seed spread | 0.0061 | 0.0127 (3.0 $\sigma_\Delta$ for one seed against one seed: the widest of the three pairs, under the 4 $\sigma_\Delta$ line) |
| pair vs the 6e-4 pair | — | **−0.1204** (−3.92 %, −40.1 $\sigma_\Delta$, pair vs pair, $\sigma_\Delta$ 0.0030) |

The same lr change gained −0.1764 at `screen` (`110` → `229`), so the `small` gain is 68 % of it (L0 53 %, L1 58 %).

## The `small` gaps at each arm's best lr, pair against pair

| | lr 6e-4 (ADR-093's record) | **each arm's best lr** (`232`/`235`, `233`/`236`, `234`/`237`) | each arm's best lr, `screen` (one seed) |
|---|---|---|---|
| L1 − L0 | −0.1119 (−3.74 %) | **−0.0704 (−2.42 %, −23.5 $\sigma_\Delta$)** | −0.0450 (−1.42 %) |
| **L5 − L0** | +0.0790 (+2.64 %) | **+0.0426 (+1.46 %, +14.2 $\sigma_\Delta$)** | −0.0204 (−0.64 %) |
| L5 − L1 | +0.1909 (+6.62 %) | **+0.1130 (+3.98 %, +37.7 $\sigma_\Delta$)** | +0.0246 (+0.79 %) |

$\sigma_\Delta$ = 0.0030 (pair against pair, ADR-090); every gap is far past 4 $\sigma_\Delta$ (0.0119). FLOPs as built: L0 0.566, L1 0.573, L5 0.600 GFLOP/token (ADR-093).

## Interpretation

Seed 1 lands 0.0127 below seed 0. That is the widest seed spread of the three pairs (3.0 $\sigma_\Delta$), but it repeats the reading: −0.1237 against the same seed at 6e-4. **The L5 pair at L5's bracketed best lr is 2.9543, 0.1204 below the 6e-4 pair (−40 $\sigma_\Delta$).** The recurrent design gains the most from tuning the lr, as it did at `screen`. **ADR-093's lead line, restated at each arm's best lr: the design point L5 ($N_e$ = 8) is +1.46 % worse than dense L0 at `small` (+0.0426, 14 $\sigma_\Delta$), at +5.9 % FLOPs as built.** At 6e-4 the deficit was +2.64 %, so tuning removes 46 % of it, not all of it. At `screen` the same comparison had L5 ahead by 0.64 %, so for the second time a `screen` lead of the recurrent design over dense does not survive 2.5 B tokens. The layered MoE's lead over dense survives at −2.42 % (−3.74 % at 6e-4), and L5 trails L1 by 3.98 % (6.62 % at 6e-4). On H6 this is silent: that is L5-pm at its best lr against the L1 pair, run next (`238`, then `queue_small_17`). The run is stable, with even routing and no divergence. These are two-seed readings at one model size and 2.5 B tokens.
