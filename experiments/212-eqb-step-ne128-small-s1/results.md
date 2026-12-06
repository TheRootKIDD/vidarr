# 212-eqb-step-ne128-small-s1 — L5-ne128 with Exact Quantile Balancing per step at `small`, seed 1 (ADR-079): 2.9494 nats → **EQB-step pair `211`/`212` = 2.9513, −0.0074 vs the L5-ne128 pair `138`/`142` (2.5σ) → H26 clause 3 *supported* at two seeds** (ADR-079 §3); not past the "beats" line (−0.0119); per-step EQB partitions the pool by depth on both seeds; ADR-064 now goes to the user (I50)

`python -m scripts.train.train --rung L5-ne128-eqb-step --id 212-eqb-step-ne128-small-s1 --tokens 2.5e+09 --micro-batch 4 --seed 1` · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens (16 × 4 × 2048 × 4) · config in `config.yaml` (`193`'s config at 2.5 B tokens: the L5-ne128 preset, $N_e$ = 128, $k$ = 4, width 448, `router.balance: eqb_step`, no auxiliary loss), per-step log in `log.jsonl`. Code at `a4e31c2` (`config.yaml`; no file under `model/`, `scripts/`, `costmodel/` or `sim/` differs from `211`'s `ee2ccda`). Run 2026-12-04 11:55 – 2026-12-06 08:45; the routing probe ran 08:45 on single GPUs with the rig otherwise idle.

**Bears on:** **H26 clause 3** (EQB per step matches or beats ADR-004's bias-update balancer),
by **ADR-079 §3** on pair means against the L5-ne128 pair `138`/`142`, σ = 0.0030. Also **H6**,
reported without a verdict (ADR-079 §3).

## Verdict (ADR-079 §3, pair means)

| | seed 0 | seed 1 | pair mean |
|---|---|---|---|
| L5-ne128 EQB per step `211` / `212` | 2.9531 | 2.9494 | **2.9513** |
| L5-ne128 `138` / `142` (comparator, ADR-004's controller) | 2.9588 | 2.9586 | 2.9587 |
| L5-pm `160` / `161` | | | 2.9321 |
| L1 `130` / `119` | | | 2.8839 |

| rule | measured | reading |
|---|---|---|
| clause 3: *supported* if Δ ≤ +2σ = +0.0059; *weakened* if Δ > +4σ = +0.0119 | **Δ = −0.0074** (−0.25 %, 2.5σ) | **supported** (0.0133 inside the line) |
| improvement: Δ < −4σ = −0.0119 is "beats ADR-004's balancer at two seeds" | −0.0074 | **not reached** (0.0045 short); the pair is better than the comparator by 2.5σ, which the rule does not name |
| clause 2 (per-iteration EQB) | not re-tested at `small` (ADR-079 §3) | stays: silent, pointing against, at `screen` |
| H6, no verdict: pair − L1 pair | +0.0674 (+2.34 %, 23σ) | H6's *weakened* stands; the arm closes 0.0074 of L5-ne128's 0.0748 gap (10 %) |
| H6, no verdict: pair − L5-pm pair | +0.0192 (6.5σ) | |

Per seed: `211` − `138` = −0.0056 (1.9σ), `212` − `142` = −0.0092 (3.1σ). The two EQB seeds
differ by 0.0037; the comparator's by 0.0001.

H26 is now quoted as: clause 1 supported at `screen`; clause 2 silent, pointing against, at
`screen`; **clause 3 supported at `small`, two seeds, $N_e$ = 128**.

σ multiples use the unrounded 0.00296; the unrounded pair means are 2.951287 and 2.958707.

## What follows (ADR-079 §4, "supported")

ADR-064 (EQB per step replaces ADR-004's bias update as the router balancer) is put to the
user, with the caveats ADR-079 lists: the evidence is $N_e$ = 128 at `small` and $N_e$ = 8 at
`screen` only; the solver misses its own 1 % share test (1.1 % here); and a default change
needs new baselines wherever old and new arms are compared. Opened as **I50**; nothing is
queued and no default changes with this write-up. The "beats" consequence (the depth
partition as a finding for `02`'s placement controller) is not triggered by the rule, though
the partition itself is measured below on both seeds.

## Numbers

| | |
|---|---|
| params | 193.1 M total, 168.5 M non-embedding (the same as `142`) |
| tokens | 2.500 B in 4768 steps |
| final val loss (full held-out, 5606 windows) | **2.9494** nats |
| final train loss (last step, main head) | 2.9311 |
| router aux | none (EQB has no auxiliary loss) |
| throughput (median step) | 15,606 tokens/s aggregate (0.943× `142`'s 16,543) |
| peak memory per GPU | 6.26 GiB (`142`: 6.01) |
| wall-clock (this session) | 44.83 h (`142`: 42.29 h) |
| seed | 1 |
| $r$ | fixed 8 |
| EQB share error (`eqb_err`) | median 1.1 % over the run and over the last 100 steps (the solver's own test is 1 %) |
| routing in the logged iteration, last 100 steps | 21 effective experts of 128, 101 with no load, largest share 6.5 % |

**Curve** (976-window evals; last row full held-out). "pair" is the mean of
`211` − `138` and `212` − `142`.

| step | `142` (L5-ne128) | `212` | `212` − `142` | pair Δ |
|---|---|---|---|---|
| 500 | 3.7483 | 3.7328 | −0.0155 | −0.0173 |
| 1000 | 3.3909 | 3.3779 | −0.0130 | −0.0129 |
| 1500 | 3.2445 | 3.2320 | −0.0125 | −0.0102 |
| 2000 | 3.1546 | 3.1438 | −0.0108 | −0.0084 |
| 2500 | 3.0898 | 3.0788 | −0.0110 | −0.0086 |
| 3000 | 3.0409 | 3.0311 | −0.0098 | −0.0076 |
| 3500 | 3.0038 | 2.9940 | −0.0098 | −0.0079 |
| 4000 | 2.9776 | 2.9675 | −0.0101 | −0.0081 |
| 4500 | 2.9606 | 2.9499 | −0.0107 | −0.0084 |
| 4768 (full) | 2.9586 | 2.9494 | −0.0092 | −0.0074 |

**Train loss** (main head, same seed and data order, step-matched means): `212` − `142` =
−0.0142 over steps 500–1000, −0.0112 over 1000–2000, −0.0095 over 2000–3000, −0.0093 over
3000–4000, −0.0095 over 4000–4768.

The pair's lead is −0.017 at step 500, −0.008 by step 2000, and flat within ±0.0005 of −0.008
from there to the end. `193` at `screen` was −0.0119 at 1 B tokens (step 1907); at the same
token count this pair is at about −0.009. The lead shrank over the first 1 B tokens and did
not shrink further over the last 1.5 B.

## Routing probe (`post_queue_small13/routing_211.log`, `routing_212.log`; `routing.json` in each run; GPU, 32 × 4 held-out sequences of 2048)

An expert is "live" at an iteration if its share there is at least a tenth of uniform.

| | `211` | `212` | `193` (`screen`) | `138` | `142` |
|---|---|---|---|---|---|
| effective experts per iteration (min – max of 8) | 24 – 69 | 21 – 65 | 40 – 74 | 87 – 128 | 83 – 128 |
| experts not live, per iteration (min – max) | 31 – 95 | 28 – 100 | 26 – 62 | 0 – 8 | 0 – 8 |
| pool over all iterations: effective experts | 127.9 | 127.8 | 127.9 | 116.2 | 117.6 |
| pool: largest / smallest share (uniform 0.78 %) | 0.87 % / 0.71 % | 0.97 % / 0.71 % | 0.88 % / 0.69 % | 3.13 % / 0.38 % | 2.78 % / 0.41 % |
| experts live at all 8 iterations | 8 | 4 | 14 | 114 | 117 |
| experts live at 4 iterations or fewer | 63 | 60 | 50 | 0 | 0 |
| experts live at exactly 1 iteration | 17 | 13 | 7 | 0 | 0 |
| mean iterations an expert is live at | 4.4 | 4.4 | 5.1 | 7.8 | 7.9 |
| mean cross-iteration correlation of the load vectors | −0.14 | −0.14 | −0.14 | 0.35 | 0.32 |

Per-step EQB turns the pool into depth specialists on both seeds, and more sharply at 2.5 B
tokens than at 1 B: the first iteration uses 21–24 effective experts, about half the pool
works at four depths or fewer, and only 4–8 experts work at all eight. Over the whole step
the pool is flatter than under ADR-004's controller (127.8–127.9 effective against 116–118;
largest share 0.9–1.0 % against 2.8–3.1 %), and no expert is unused. The comparator keeps
nearly every expert live at every depth. The cross-iteration correlation is the same −0.14 as
at `screen`.

## Run health

| | |
|---|---|
| wall-clock | 44.83 h; summed `step_s` 44.496 h + evals 0.273 h + checkpoints 0.049 h → **0.02 % unaccounted** |
| throughput | 15.6 k tok/s median, flat (first and last 300 steps agree to 0.6 %) |
| thermal | **0 of 476 records with `n_thermal` > 0**, max 67 °C, min clock 1912 MHz |

A 201 GB download to the same NVMe ran at lowest priority for 40 minutes on Dec 5 (steps
≈ 2450–2530); the logged throughput over that window is 15.5–15.7 k tok/s, inside the run's
normal range.

## Limits

Two seeds, one pool size ($N_e$ = 128), one $k$, 2 k context. The two seeds' gains differ by
0.0036 (−0.0056 and −0.0092), more than the comparator's own seed spread, so the size of the
gain is known to about ±0.002; its sign holds on both. The solver's share error is 1.1 %,
above its own 1 % test, as at `screen`. Clause 2 is not re-tested at `small`. The arm costs
5.7 % of throughput and 0.25 GiB against `142`, which was trained at an older commit and
driver, so the cost is not a same-commit measurement. At $N_e$ = 8 the only evidence is one
`screen` seed (`191`, −0.0042).

## Interpretation

Seed 1 ends at 2.9494 nats and the per-step EQB pair at 2.9513, 0.0074 below the L5-ne128
pair that uses ADR-004's bias controller and auxiliary loss (2.5σ). Under ADR-079 §3 that is
0.0133 inside the line for H26's third clause (Δ ≤ +0.0059), so **H26 clause 3 is supported
at two seeds**: exact quantile balancing per step, with no auxiliary loss and no step size,
matches the bias-update balancer at $N_e$ = 128 and 2.5 B tokens. It does not reach the
"beats at two seeds" line (−0.0119); both seeds are below their comparator seed (1.9σ and
3.1σ), so the pair is better by a margin the rule leaves unnamed. The `screen` gain (−0.0119)
shrank to about −0.008 by 1 B tokens and then held to the end. The routing probe shows what
the balancer permits on both seeds: a pool that is flat over the step and split by depth
within it, with about half the experts working at four iterations or fewer, against a
comparator in which nearly every expert works at every depth. Against H6 the arm closes a
tenth of L5-ne128's gap to the L1 pair; H6's *weakened* stands. By ADR-079 §4, ADR-064 (EQB
per step as the default balancer) now goes to the user, with its caveats on pool sizes
tested, the solver's 1 % test and the need for new baselines.
