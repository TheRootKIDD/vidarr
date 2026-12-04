# 211-eqb-step-ne128-small-s0 — L5-ne128 with Exact Quantile Balancing per step at `small`, seed 0 (ADR-079): 2.9531 nats, **−0.0056 vs `138`** (the same seed of the L5-ne128 comparator, 1.9σ) and −0.0056 vs the comparator pair; **per-seed and provisional: inside H26 clause 3's "supported" band (≤ +0.0059), not past the "beats" line (−0.0119)**; the `screen` gain (−0.0119) has halved at 2.5 B tokens; the verdict waits for `212`

`python -m scripts.train.train --rung L5-ne128-eqb-step --id 211-eqb-step-ne128-small-s0 --tokens 2.5e+09 --micro-batch 4 --seed 0` · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens (16 × 4 × 2048 × 4) · config in `config.yaml` (`193`'s config at 2.5 B tokens: the L5-ne128 preset, $N_e$ = 128, $k$ = 4, width 448, `router.balance: eqb_step`, no auxiliary loss), per-step log in `log.jsonl`. Code at `ee2ccda` (`config.yaml`). Run 2026-12-02 15:07 – 2026-12-04 11:55.

**Bears on:** **H26 clause 3** (EQB per step matches or beats ADR-004's bias-update balancer),
by **ADR-079 §3**, which reads Δ(EQB-step pair − L5-ne128 pair `138`/`142` = 2.9587) on
**pair means**: supported ≤ +0.0059 (2σ), weakened > +0.0119 (4σ), silent between; Δ < −0.0119
is recorded as "beats ADR-004's balancer at two seeds". Also **H6**, reported without a
verdict (ADR-079 §3).

**Per-seed and provisional.** No verdict is taken from one seed; `212` (seed 1) is running.

| | this seed | reference | Δ | in σ |
|---|---|---|---|---|
| vs `138` (L5-ne128, seed 0) | 2.9531 | 2.9588 | **−0.0056** | 1.9 |
| vs the comparator pair `138`/`142` | 2.9531 | 2.9587 | −0.0056 | 1.9 |
| vs the L5-pm pair `160`/`161` (H6, no verdict) | 2.9531 | 2.9321 | +0.0210 | 7.1 |
| vs the L1 pair `130`/`119` (H6, no verdict) | 2.9531 | 2.8839 | +0.0692 (+2.40 %) | 23 |

σ = 0.0030 (2σ 0.0059, 4σ 0.0119; twelve `small` pairs), σ multiples on the unrounded 0.00296.

Per-seed reading against ADR-079 §3's lines: Δ is 0.0115 inside the "supported" line and
0.0062 short of the "beats" line, and it is inside 2σ of the comparator, so on this seed
per-step EQB matches ADR-004's balancer and does not beat it. For the pair:

| pair reading | needs the pair mean | i.e. `212` (`142`, its same-seed comparator, is 2.9586) |
|---|---|---|
| supported | ≤ 2.9646 | ≤ 2.9761 |
| beats at two seeds | < 2.9469 | < 2.9406 (0.018 below `142`) |
| weakened | > 2.9705 | > 2.9879 |

H6: the arm closes 0.0056 of L5-ne128's 0.0748 gap to the L1 pair (7 %) on this seed. H6's
*weakened* stands.

## Numbers

| | |
|---|---|
| params | 193.1 M total, 168.5 M non-embedding (the same as `138`) |
| tokens | 2.500 B in 4768 steps |
| final val loss (full held-out, 5606 windows) | **2.9531** nats |
| final train loss (last step, main head) | 2.9575 |
| router aux | none (EQB has no auxiliary loss) |
| throughput (median step) | 15,615 tokens/s aggregate (0.953× `138`'s 16,381) |
| peak memory per GPU | 6.26 GiB (`138`: 6.01) |
| wall-clock (this session) | 44.81 h (`138`: 42.70 h) |
| seed | 0 |
| $r$ | fixed 8 |
| EQB share error (`eqb_err`) | median 1.1 % over the run, 1.2 % over the last 100 steps (the solver's own test is 1 %) |
| routing in the logged iteration, last 100 steps | 24 effective experts of 128, 95 with no load, largest share 6.4 % (uniform 0.8 %); `138`: 127.8 effective, 0 dead |

**Curve** (976-window evals; last row full held-out).

| step | `138` (L5-ne128) | `211` | `211` − `138` |
|---|---|---|---|
| 500 | 3.7567 | 3.7375 | −0.0192 |
| 1000 | 3.3931 | 3.3803 | −0.0128 |
| 1500 | 3.2439 | 3.2359 | −0.0080 |
| 2000 | 3.1544 | 3.1483 | −0.0061 |
| 2500 | 3.0899 | 3.0837 | −0.0063 |
| 3000 | 3.0403 | 3.0350 | −0.0054 |
| 3500 | 3.0034 | 2.9975 | −0.0059 |
| 4000 | 2.9764 | 2.9704 | −0.0060 |
| 4500 | 2.9603 | 2.9542 | −0.0061 |
| 4768 (full) | 2.9588 | 2.9531 | −0.0056 |

**Train loss** (main head, same seed and data order, step-matched means): `211` − `138` =
−0.0148 over steps 500–1000, −0.0076 over 1000–2000, −0.0059 over 2000–3000, −0.0058 over
3000–4000, −0.0059 over 4000–4768.

**Does the `screen` gain carry?** Half of it. `193` was −0.0119 below `112` at 1 B tokens
(1907 steps), steady from step 700. Here the lead is −0.019 at step 500, −0.008 at step 1500,
and flat at −0.006 from step 2000 to the end on both the evals and the train loss. The lead
did not keep shrinking over the last 1.4 B tokens.

**Routing.** The per-step log records one iteration's histogram. There the arm ends with 24
effective experts and 95 of 128 unused, more concentrated than `193`'s logged iteration at
`screen` (40 effective, 59 unused). That is the depth partition `193`'s probe found
(each iteration uses a subset, the pool is flat over the step), not a collapse: EQB balances
over all (token, iteration) pairs of the step. Per-iteration histograms, experts live per
depth and the cross-iteration correlation come from the routing probe on both checkpoints,
which the queue runs after `212`.

## Run health

| | |
|---|---|
| wall-clock | 44.81 h; summed `step_s` 44.476 h + evals 0.273 h + checkpoints 0.049 h → **0.02 % unaccounted** |
| throughput | 15.6 k tok/s median, flat (first and last 300 steps agree to 1.6 %) |
| thermal | **0 of 476 records with `n_thermal` > 0**, max 67 °C, min clock 1912 MHz |

## Limits

One seed. One pool size ($N_e$ = 128) and one $k$. The solver's share error sits at 1.1–1.2 %,
above its own 1 % test, as at `screen` (ADR-079, context). The routing numbers above are one
iteration's; the probe is owed after `212`. Clause 2 (per-iteration EQB) is not re-tested at
`small` (ADR-079 §3). The run costs 4.7 % of throughput and 0.25 GiB against `138`, which was
trained at an older commit and driver.

## Interpretation

Seed 0 of the per-step EQB pair at $N_e$ = 128 ends at 2.9531 nats, 0.0056 below `138`, the
same seed of the L5-ne128 comparator (1.9σ), and 0.0056 below the comparator pair. Under
ADR-079 §3 this seed sits 0.0115 inside H26 clause 3's "supported" line (Δ ≤ +0.0059) and
0.0062 short of the "beats" line (−0.0119), so on this seed exact quantile balancing per step
matches ADR-004's bias-update balancer and is not shown to beat it; the rule reads pair means,
so this is per-seed and provisional and `212` decides. The `screen` result (−0.0119, on the 4σ
line) has halved at 2.5 B tokens: the lead falls from −0.019 at step 500 to −0.006 by step
2000 and stays there. The pair reads *supported* unless `212` ends above 2.9761, and "beats"
only if `212` ends below 2.9406, 0.018 under its comparator seed. The cost is 4.7 % of
throughput and 0.25 GiB. Against H6 the arm closes 7 % of L5-ne128's gap to the L1 pair;
H6's *weakened* stands.
