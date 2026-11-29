# 207-l5h-jb1-small-s0 — L5h, $\mathcal{G}$ bridged from iteration $j_b$ = 1, at `small`, seed 0 (ADR-077): 3.0768 nats, **−0.0138 vs `205`** (the same seed of the L5d-segmean comparator, 4.7σ), −0.0117 vs the comparator pair; **per-seed and provisional: inside H20's "supported" band with room to spare**, the `screen` gain (−0.0150) carries to 2.5 B tokens; the verdict waits for `208`

`python -m scripts.train.train --rung L5h-jb1 --id 207-l5h-jb1-small-s0 --tokens 2.5e+09 --micro-batch 4 --seed 0` · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens (16 × 4 × 2048 × 4) · config in `config.yaml` (`184`'s config at 2.5 B tokens: `attention.global_source: bridged`, `bridge_iteration: 1`), per-step log in `log.jsonl`. Code at the `queue_small_13` gate commit `d277bdc`. Run 2026-11-28 23:41 – 2026-11-29 20:29.

**Bears on:** **H20** (a global cache written from an early iteration costs little, so prefill
can stop early), by **ADR-077 §3**, which reads Δ(L5h pair − L5d-segmean pair `205`/`206` =
3.0885) on **pair means**: supported ≤ +0.0540, weakened > +0.0658; "beats L5d at two seeds"
< −0.0119, "no worse" between −0.0119 and 0.

**Per-seed and provisional.** No verdict is taken from one seed; `208` (seed 1) is running.

| | this seed | reference | Δ | in σ |
|---|---|---|---|---|
| vs `205` (L5d-segmean, seed 0) | 3.0768 | 3.0906 | **−0.0138** | 4.7 |
| vs the comparator pair `205`/`206` | 3.0768 | 3.0885 | −0.0117 | 3.9 |
| vs `132` (L5, seed 0) | 3.0768 | 3.0778 | −0.0010 | 0.3 |
| vs the L5 pair `132`/`133` | 3.0768 | 3.0748 | +0.0021 | 0.7 |

σ = 0.0030 (2σ 0.0059, 4σ 0.0119; twelve `small` pairs), σ multiples on the unrounded 0.00296.

Per-seed reading against ADR-077 §3's lines: Δ is 0.066 inside the "supported" line (+0.0540).
On the same seed it is below the comparator by more than 4σ; against the pair mean it is
−0.0117, 0.0002 short of the "beats" line. Which of "beats" and "no worse" the pair lands in
depends on `208`: the pair mean must be ≤ 3.0766, so `208` ≤ 3.0764 would give "beats"
(`206`, its same-seed comparator, is 3.0864).

Prefill: with $\mathcal{G}$ written at iteration 1, a prefill token needs 0.34× of L5d's
compute at 2 k context, by arithmetic (ADR-067 §5, as `184`); not measured here.

## Numbers

| | |
|---|---|
| params | 77.87 M total, 53.30 M non-embedding (+0.39 M vs `205`: $W_K^b$, $W_V^b$, norm) |
| tokens | 2.500 B in 4768 steps |
| final val loss (full held-out, 5606 windows) | **3.0768** nats |
| final train loss (last step, main head) | 3.0807 |
| router aux (last step) | 0.0080 |
| throughput (median step) | 33,702 tokens/s aggregate (1.00× `205`'s 33,650) |
| peak memory per GPU | 3.90 GiB |
| wall-clock (this session) | 20.80 h (`205`: 20.83 h) |
| seed | 0 |
| $r$ | fixed 8 |
| routing at the end | entropy 0.9998 of $\ln 8$, 8.00 effective experts, 0 dead |

**Curve** (976-window evals; last row full held-out).

| step | `132` (L5) | `205` (L5d-segmean) | `207` | `207` − `205` | `207` − `132` |
|---|---|---|---|---|---|
| 500 | 3.8561 | 3.8598 | 3.8476 | −0.0122 | −0.0085 |
| 1000 | 3.4914 | 3.5050 | 3.4870 | −0.0181 | −0.0044 |
| 1500 | 3.3481 | 3.3593 | 3.3398 | −0.0195 | −0.0083 |
| 2000 | 3.2627 | 3.2749 | 3.2589 | −0.0160 | −0.0038 |
| 2500 | 3.2008 | 3.2138 | 3.1973 | −0.0165 | −0.0035 |
| 3000 | 3.1541 | 3.1681 | 3.1524 | −0.0157 | −0.0017 |
| 3500 | 3.1187 | 3.1330 | 3.1177 | −0.0153 | −0.0010 |
| 4000 | 3.0940 | 3.1080 | 3.0928 | −0.0152 | −0.0012 |
| 4500 | 3.0782 | 3.0924 | 3.0778 | −0.0146 | −0.0004 |
| 4768 (full) | 3.0778 | 3.0906 | 3.0768 | −0.0138 | −0.0010 |

**Train loss** (main head, same seed and data order, step-matched means): `207` − `205` =
−0.0181 over steps 500–1000, −0.0178 over 1000–2000, −0.0154 over 2000–3000, −0.0142 over
3000–4000, −0.0138 over 4000–4768. Against L5 `132`: −0.011, −0.007, −0.003, −0.001, −0.000.

The lead over L5d peaks near step 1500 (−0.019) and settles to −0.014 by the end, still
narrowing by about 0.001 per 1000 steps. Against L5 the arm starts ahead and ends level.

## Run health

| | |
|---|---|
| wall-clock | 20.80 h; summed `step_s` 20.603 h + evals 0.176 h + checkpoints 0.010 h → **0.05 % unaccounted** |
| throughput | 33.7 k tok/s median, flat (first and last 300 steps agree to 0.2 %) |
| thermal | **0 of 476 records with `n_thermal` > 0**, max 73 °C, min clock 1905 MHz |

## Limits

One seed. The prefill saving is arithmetic, not a measurement. The copy and context evals
ADR-077 §3 asks for (per ADR-066 §2) run after `210` in the queue's probe stage
(`post_queue_small13/`) and are not in this write-up. The lead over L5d is slowly narrowing
at the end, so the number is for 2.5 B tokens.

## Interpretation

Seed 0 of the L5h $j_b$ = 1 pair ends at 3.0768 nats, 0.0138 below `205`, the same seed of
the L5d-segmean comparator (4.7σ), and 0.0117 below the comparator pair. The `screen` result
(−0.0150 vs `162`) therefore holds at 2.5 B tokens on this seed: writing the global cache
from the first iteration, which lets a prefill token stop at 0.34× of L5d's compute, does
not cost loss against L5d, it recovers L5d's whole deficit and ends level with L5 on the
same seed (−0.0010 vs `132`). Under ADR-077 §3 this seed sits far inside H20's "supported"
band (≤ +0.0540), but the rule reads pair means, so this is per-seed and provisional;
`208` decides the verdict and whether the pair "beats L5d" (< −0.0119) or is "no worse".
