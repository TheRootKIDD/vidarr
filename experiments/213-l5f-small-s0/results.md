# 213-l5f-small-s0 — L5f, attention residuals over iterations, at `small`, seed 0 (ADR-084): 3.0353 nats, **−0.0425 vs `132`** (the same seed of the L5 comparator, 14σ: beats L5) and −0.0395 vs the L5 pair, closing 21 % of the L5–L1 gap against the 25 % H25 names; **per-seed and provisional: short of H25's "supported" line (−0.0536), on the edge of the "weakened" line (−0.0418)**; the `screen` lead (−0.0180) more than doubled; the verdict waits for `214`

`python -m scripts.train.train --rung L5f --id 213-l5f-small-s0 --tokens 2.5e+09 --micro-batch 4 --seed 0` · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens (16 × 4 × 2048 × 4) · config in `config.yaml` (`198`'s config at 2.5 B tokens: the L5 preset with `middle.input_mix: attention_residual`), per-step log in `log.jsonl`. Code at the `queue_small_14` gate commit `722bbb2`. Run 2026-12-06 08:49 – 2026-12-07 00:59.

**Bears on:** **H25** (attention residuals over iterations close ≥ 25 % of the L5-vs-L1 gap at
matched FLOPs), by **ADR-084 §3**, which reads Δ(L5f pair − L5 pair `132`/`133` = 3.0748) on
**pair means**: the gap is 0.1909 (L5 pair − L1 pair `130`/`119` = 2.8839), 25 % of it is
0.0477; supported ≤ −0.0536, weakened > −0.0418, silent between; Δ < −0.0119 is recorded as
"beats L5 at `small`" whatever H25's verdict. Also **H6**, reported without a verdict.

**Per-seed and provisional.** No verdict is taken from one seed; `214` (seed 1) is running.

| | this seed | reference | Δ | in σ | share of the L5–L1 gap |
|---|---|---|---|---|---|
| vs `132` (L5, seed 0) | 3.0353 | 3.0778 | **−0.0425** | 14.4 | 21.6 % of `132` − `130` (0.1969) |
| vs the L5 pair `132`/`133` | 3.0353 | 3.0748 | −0.0395 | 13.4 | 20.7 % of 0.1909 |
| vs `130` (L1, seed 0; H6, no verdict) | 3.0353 | 2.8808 | +0.1544 | 52 | |
| vs the L1 pair `130`/`119` (H6, no verdict) | 3.0353 | 2.8839 | +0.1514 (+5.25 %) | 51 | |

σ = 0.0030 (2σ 0.0059, 4σ 0.0119; twelve `small` pairs), σ multiples on the unrounded 0.00296.

Per-seed reading against ADR-084 §3's lines:

- **Beats L5:** yes on this seed, by 0.0306 past the −0.0119 line.
- **H25:** against the L5 pair the seed is at −0.0395, 0.0023 on the "weakened" side of
  −0.0418; against its own seed's comparator it is at −0.0425, 0.0007 inside the silent band.
  Either way it is 0.011 or more short of "supported". The seed closes 21–22 % of the gap, not
  25 %.

For the pair:

| pair reading | needs the pair mean | i.e. `214` (`133`, its same-seed comparator, is 3.0717) |
|---|---|---|
| supported | ≤ 3.0212 | ≤ 3.0071 (0.0646 below `133`) |
| silent | 3.0212 – 3.0330 | 3.0071 – 3.0307 |
| weakened | > 3.0330 | > 3.0307 (less than 0.0410 below `133`) |
| beats L5 | < 3.0629 | < 3.0905 |

If `214` gains on `133` what this seed gained on `132` (−0.0425), it ends at 3.0292 and the
pair reads *silent*, 0.0007 from the "weakened" line. "Supported" needs seed 1 to gain half
as much again as seed 0.

## Numbers

| | |
|---|---|
| params | 77.53 M total, 52.96 M non-embedding (`132`: 77.48 M / 52.90 M; the mixes add 0.05 M) |
| tokens | 2.500 B in 4768 steps |
| final val loss (full held-out, 5606 windows) | **3.0353** nats |
| final train loss (last step, main head) | 3.0381 |
| router aux (last step) | 0.0074 |
| throughput (median step) | 43,471 tokens/s aggregate (0.883× `132`'s 49,232) |
| peak memory per GPU | 5.66 GiB (`132`: 3.86) |
| wall-clock (this session) | 16.17 h (`132`: 14.25 h) |
| seed | 0 |
| $r$ | fixed 8 |
| routing at the end | entropy 0.9998 of $\ln 8$, 8.00 effective experts, 0 dead |

**Curve** (976-window evals; last row full held-out).

| step | `130` (L1) | `132` (L5) | `213` | `213` − `132` | share of `132` − `130` closed |
|---|---|---|---|---|---|
| 500 | 3.8219 | 3.8561 | 3.8508 | −0.0053 | 15 % |
| 1000 | 3.3603 | 3.4914 | 3.4573 | −0.0341 | 26 % |
| 1500 | 3.1896 | 3.3481 | 3.3084 | −0.0397 | 25 % |
| 2000 | 3.0925 | 3.2627 | 3.2203 | −0.0424 | 25 % |
| 2500 | 3.0212 | 3.2008 | 3.1572 | −0.0436 | 24 % |
| 3000 | 2.9702 | 3.1541 | 3.1113 | −0.0428 | 23 % |
| 3500 | 2.9278 | 3.1187 | 3.0762 | −0.0425 | 22 % |
| 4000 | 2.8992 | 3.0940 | 3.0507 | −0.0433 | 22 % |
| 4500 | 2.8814 | 3.0782 | 3.0354 | −0.0428 | 22 % |
| 4768 (full) | 2.8808 | 3.0778 | 3.0353 | −0.0425 | 21.6 % |

**Train loss** (main head, same seed and data order, step-matched means): `213` − `132` =
−0.0248 over steps 500–1000, −0.0398 over 1000–2000, −0.0429 over 2000–3000, −0.0428 over
3000–4000, −0.0423 over 4000–4768.

**Does the lead grow with tokens?** It grew past the `screen` figure and then stopped. `198`
was −0.0180 below `110` at 1 B tokens and still widening. Here the arm is behind `132` at
step 300 (+0.040), ahead from step ≈ 500, at −0.034 by step 1000 and −0.042 by step 2000
(1.05 B tokens), and flat within ±0.001 of −0.043 from there to the end on both the evals and
the train loss. The absolute lead holds while the L5–L1 gap it is measured against keeps
widening (0.131 at step 1000, 0.197 at the end), so the share closed falls from 26 % at step
1000 to 21.6 % at the end. At equal token count this run's lead (−0.040 at step 1900) is
twice `198`'s; the two differ in learning-rate schedule (`198` had finished its decay at
1 B), so that is not a like-for-like comparison.

## Run health

| | |
|---|---|
| wall-clock | 16.17 h; summed `step_s` 15.968 h + evals 0.180 h + checkpoints 0.008 h → **0.06 % unaccounted** |
| throughput | 43.5 k tok/s median, flat (first and last 300 steps agree to 0.5 %) |
| thermal | **0 of 476 records with `n_thermal` > 0**, max 79 °C, min clock 1897 MHz |

## Limits

One seed. `probe_mix` (what each iteration's mix reads) runs on both checkpoints after `214`
and is not in this write-up. The arm costs 11.7 % of throughput and 1.80 GiB against `132`,
which was trained at an older commit and driver, so the cost is not a same-commit
measurement. FLOPs are matched by construction of the L5 preset (the mixes add 0.05 M
parameters); the extra memory is the stored iteration outputs. 2 k context only.

## Interpretation

Seed 0 of the L5f pair ends at 3.0353 nats, 0.0425 below `132`, the same seed of the L5
comparator (14σ), and 0.0395 below the L5 pair. Feeding each iteration a learned mix of the
embedding and the finished iterations therefore beats L5 at 2.5 B tokens on this seed by more
than three times the 4σ line, and the lead is more than twice what `198` showed at `screen`.
It is not enough for H25 on this seed: the arm closes 21–22 % of the L5–L1 gap against the
25 % the hypothesis names, which under ADR-084 §3 puts the seed 0.011 short of "supported"
(−0.0536) and within 0.002 of the "weakened" line (−0.0418), on one side or the other
depending on the reference. The rule reads pair means, so this is per-seed and provisional;
`214` decides. The lead is flat at −0.043 from step 2000 while L1 keeps pulling away from L5,
so the share closed falls over the run. If seed 1 repeats seed 0's gain the pair reads
*silent*, 0.0007 from "weakened"; "supported" needs `214` ≤ 3.0071. Against H6 the arm leaves
79 % of L5's gap to L1 open; H6's *weakened* stands. The cost is 11.7 % of throughput and
1.80 GiB per GPU.
