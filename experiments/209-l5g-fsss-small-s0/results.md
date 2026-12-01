# 209-l5g-fsss-small-s0 — L5g with the global schedule `[F,S,S,S] × 2`, $K_{sel}$ = 128, at `small`, seed 0 (ADR-078): 3.0899 nats, **−0.0008 vs `205`** (the same seed of the L5d-segmean comparator, 0.3σ), +0.0014 vs the comparator pair; **per-seed and provisional: far inside H21's "supported" band (≤ +0.0241)**, the `screen` cost (+0.003) did not grow with tokens on this seed; the verdict waits for `210`

`python -m scripts.train.train --rung L5g-fsss --id 209-l5g-fsss-small-s0 --tokens 2.5e+09 --micro-batch 4 --seed 0` · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens (16 × 4 × 2048 × 4) · config in `config.yaml` (`194`'s config at 2.5 B tokens: the L5d preset with `attention.schedule: [F,S,S,S,F,S,S,S]`, `k_sel: 128`, `segment_aux: mean`), per-step log in `log.jsonl`. Code at the `queue_small_13` gate commit `d277bdc`. Run 2026-11-30 17:18 – 2026-12-01 15:38.

**Bears on:** **H21** (most iterations can read a selected subset of the global cache at a
loss cost ≤ 1 %), by **ADR-078 §3**, which reads Δ(L5g pair − L5d-segmean pair `205`/`206` =
3.0885) on **pair means** with $T$ = 1 % $L_{ref}$(`small`) = 0.0300: supported ≤ +0.0241,
weakened > +0.0359, silent between.

**Per-seed and provisional.** No verdict is taken from one seed; `210` (seed 1) is running.

| | this seed | reference | Δ | in σ |
|---|---|---|---|---|
| vs `205` (L5d-segmean, seed 0) | 3.0899 | 3.0906 | **−0.0008** | 0.3 |
| vs the comparator pair `205`/`206` | 3.0899 | 3.0885 | +0.0014 | 0.5 |
| vs `132` (L5, seed 0) | 3.0899 | 3.0778 | +0.0121 | 4.1 |
| vs the L5 pair `132`/`133` | 3.0899 | 3.0748 | +0.0151 | 5.1 |

σ = 0.0030 (2σ 0.0059, 4σ 0.0119; twelve `small` pairs), σ multiples on the unrounded 0.00296.

Per-seed reading against ADR-078 §3's lines: Δ is 0.023 inside the "supported" line whichever
reference is used, and inside 2σ of the comparator, so on this seed the schedule matches L5d.
For the pair to read *supported* its mean must be ≤ 3.1126, i.e. `210` ≤ 3.1353 (`206`, its
same-seed comparator, is 3.0864).

Reads clause: with full reads at iterations 1 and 5 and the top 128 keys at the other six,
the global keys read are 0.31× of L5d's at position 2048, by ADR-070 §2's arithmetic. The
reference implementation masks and skips nothing, so no saving is measured here; the run is
slower than `205`, not faster (below).

## Numbers

| | |
|---|---|
| params | 77.48 M total, 52.91 M non-embedding (the same as `205`) |
| tokens | 2.500 B in 4768 steps |
| final val loss (full held-out, 5606 windows) | **3.0899** nats |
| final train loss (last step, main head) | 3.0926 |
| router aux (last step) | 0.0080 |
| throughput (median step) | 31,414 tokens/s aggregate (0.934× `205`'s 33,650) |
| peak memory per GPU | 3.94 GiB (`205`: 3.89) |
| wall-clock (this session) | 22.34 h (`205`: 20.83 h) |
| seed | 0 |
| $r$ | fixed 8 |
| routing at the end | entropy 0.9998 of $\ln 8$, 8.00 effective experts, 0 dead |

**Curve** (976-window evals; last row full held-out).

| step | `132` (L5) | `205` (L5d-segmean) | `209` | `209` − `205` | `209` − `132` |
|---|---|---|---|---|---|
| 500 | 3.8561 | 3.8598 | 3.8532 | −0.0066 | −0.0029 |
| 1000 | 3.4914 | 3.5050 | 3.4991 | −0.0060 | +0.0077 |
| 1500 | 3.3481 | 3.3593 | 3.3572 | −0.0021 | +0.0092 |
| 2000 | 3.2627 | 3.2749 | 3.2755 | +0.0006 | +0.0128 |
| 2500 | 3.2008 | 3.2138 | 3.2127 | −0.0011 | +0.0119 |
| 3000 | 3.1541 | 3.1681 | 3.1672 | −0.0008 | +0.0131 |
| 3500 | 3.1187 | 3.1330 | 3.1326 | −0.0004 | +0.0140 |
| 4000 | 3.0940 | 3.1080 | 3.1074 | −0.0006 | +0.0134 |
| 4500 | 3.0782 | 3.0924 | 3.0919 | −0.0005 | +0.0138 |
| 4768 (full) | 3.0778 | 3.0906 | 3.0899 | −0.0008 | +0.0121 |

**Train loss** (main head, same seed and data order, step-matched means): `209` − `205` =
−0.0051 over steps 500–1000, −0.0023 over 1000–2000, −0.0012 over 2000–3000, −0.0009 over
3000–4000, −0.0009 over 4000–4768. Against L5 `132`: +0.002, +0.008, +0.011, +0.012, +0.013.

**Does the `screen` cost grow with tokens?** No, on this seed. `194` was +0.0032 above `162`
at 1 B tokens, steady from step 500. Here the arm starts 0.006 ahead of `205`, the lead decays
by step 2000, and from there to the end the gap is flat at −0.001 on both the evals and the
train loss. Both numbers are inside 2σ of zero; the difference between them (0.004) is not
resolved at one seed each.

## Run health

| | |
|---|---|
| wall-clock | 22.34 h; summed `step_s` 22.114 h + evals 0.207 h + checkpoints 0.011 h → **0.04 % unaccounted** |
| throughput | 31.4 k tok/s median, flat (first and last 300 steps agree to 1.4 %) |
| thermal | **0 of 476 records with `n_thermal` > 0**, max 75 °C, min clock 1905 MHz |

## Limits

One seed. The reads saving is arithmetic: the reference implementation computes all scores
and masks, which is why the run is 6.6 % slower than `205`. The eval-time $K_{sel}$ sweep
{64, 128, 256}, `eval_context` by bucket and the copy probe that ADR-078 §3 asks for run
after `210` in the queue's probe stage (`post_queue_small13/`) and are not in this write-up.
2 k context only.

## Interpretation

Seed 0 of the L5g `[F,S,S,S] × 2` pair ends at 3.0899 nats, 0.0008 below `205`, the same seed
of the L5d-segmean comparator (0.3σ), and 0.0014 above the comparator pair (0.5σ). Reading the
whole global cache at two of eight iterations and the 128 highest-scoring keys at the other
six therefore costs nothing measurable against L5d at 2.5 B tokens on this seed, against an
allowance of $T$ = 0.0300; the +0.003 seen at `screen` did not grow, and from step 2000 the
gap to `205` is flat at −0.001. Under ADR-078 §3 this seed sits 0.023 inside H21's
"supported" line (≤ +0.0241), but the rule reads pair means, so this is per-seed and
provisional; `210` decides the verdict. The arm inherits L5d's deficit against L5 (+0.0121
vs `132`), as expected for a schedule built on L5d. The reads clause (0.31× at position 2048)
remains arithmetic.
