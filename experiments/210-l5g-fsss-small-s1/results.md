# 210-l5g-fsss-small-s1 — L5g with the global schedule `[F,S,S,S] × 2`, $K_{sel}$ = 128, at `small`, seed 1 (ADR-078): 3.0868 nats → **L5g pair `209`/`210` = 3.0883, −0.0002 vs the L5d-segmean pair `205`/`206` (0.1σ) → H21's loss clause *supported* at two seeds** (ADR-078 §3); the schedule costs nothing measurable at 2.5 B tokens, at any position bucket, and eval-time $K_{sel}$ = 64 costs +0.001

`python -m scripts.train.train --rung L5g-fsss --id 210-l5g-fsss-small-s1 --tokens 2.5e+09 --micro-batch 4 --seed 1` · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens (16 × 4 × 2048 × 4) · config in `config.yaml` (`194`'s config at 2.5 B tokens: the L5d preset with `attention.schedule: [F,S,S,S,F,S,S,S]`, `k_sel: 128`, `segment_aux: mean`), per-step log in `log.jsonl`. Code at the `queue_small_13` gate commit `d277bdc`. Run 2026-12-01 15:38 – 2026-12-02 14:00; the queue's probes ran 14:00 – 15:07 on single GPUs with the rig otherwise idle.

**Bears on:** **H21** (full global attention at every fourth iteration, the others reading the
last full iteration's top-$K_{sel}$ keys, matches full global attention within 1 % loss), by
**ADR-078 §3** on pair means against the L5d-segmean pair `205`/`206`, σ = 0.0030,
$L_{ref}$(`small`) = 2.9958. Also carries the ADR-066 §2 evals owed for `205`–`208` (H20).

## Verdict (ADR-078 §3, pair means)

| | seed 0 | seed 1 | pair mean |
|---|---|---|---|
| L5g `[F,S,S,S] × 2` `209` / `210` | 3.0899 | 3.0868 | **3.0883** |
| L5d-segmean `205` / `206` (comparator) | 3.0906 | 3.0864 | 3.0885 |
| L5h $j_b$ = 1 `207` / `208` | 3.0768 | 3.0741 | 3.0755 |
| L5 `132` / `133` | 3.0778 | 3.0717 | 3.0748 |

| rule | measured | reading |
|---|---|---|
| loss clause, $T$ = 1 % $L_{ref}$ = 0.0300: *supported* if Δ ≤ $T$ − 2σ = +0.0241; *weakened* if Δ > +0.0359 | **Δ = −0.0002** (−0.01 %, 0.1σ) | **supported** (0.024 inside the line; the pair matches L5d) |
| does the `screen` cost (+0.0032) grow with tokens? | pair gap flat within ±0.0005 from step 2500 | no; it is not there at 2.5 B |
| eval-time $K_{sel}$ sweep {64, 128, 256}, both seeds | 64: +0.0008 / +0.0009; 256: +0.0000 / −0.0002 | 128 is enough; halving it at eval costs 0.001 |
| `eval_context` by bucket | pair Δ −0.0012 / +0.0002 / +0.0001 over 0–512 / 512–1 k / 1–2 k | no position where the schedule costs |
| copy probe | control − copy −0.731 / −0.744 (comparator −0.741 / −0.752) | no arm copies; the schedule changes nothing |
| reads clause: ADR-070 §2's arithmetic | 0.31× of L5d's global key reads at position 2048 | arithmetic, not measured (the reference masks) |

Per seed: `209` − `205` = −0.0008 (0.3σ), `210` − `206` = +0.0004 (0.1σ). The two L5g seeds
differ by 0.0031, the comparator's by 0.0043.

Against L5: pair − L5 pair = +0.0136 (4.6σ), the comparator's own +0.0138: the arm inherits
L5d's cost against L5 and adds nothing to it. Against the L5h pair: +0.0128.

σ multiples use the unrounded 0.00296.

## What follows (ADR-078 §4, "supported")

The schedule becomes an input to S6 (`sim/`'s attention counters already take it). Whether it
enters the ladder default is a further ADR, and so is a `small` run of the schedule on L5h
(the two results are both on L5d and have not been combined). Both are the user's call (I48);
nothing is queued and no default changes with this write-up. `195`/`196`'s schedules get no
`small` pair from ADR-078.

## Numbers

| | |
|---|---|
| params | 77.48 M total, 52.91 M non-embedding (the same as `206`) |
| tokens | 2.500 B in 4768 steps |
| final val loss (full held-out, 5606 windows) | **3.0868** nats |
| final train loss (last step, main head) | 3.0723 |
| router aux (last step) | 0.0081 |
| throughput (median step) | 31,380 tokens/s aggregate (0.932× `206`'s 33,659) |
| peak memory per GPU | 3.94 GiB (`206`: 3.89) |
| wall-clock (this session) | 22.37 h (`206`: 20.84 h) |
| seed | 1 |
| $r$ | fixed 8 |
| routing at the end | entropy 0.9997 of $\ln 8$, 8.00 effective experts, 0 dead |

**Curve** (976-window evals; last row full held-out). "pair" is the mean of
`209` − `205` and `210` − `206`.

| step | `133` (L5) | `206` (L5d-segmean) | `210` | `210` − `206` | `210` − `133` | pair Δ |
|---|---|---|---|---|---|---|
| 500 | 3.8977 | 3.8880 | 3.8817 | −0.0063 | −0.0160 | −0.0064 |
| 1000 | 3.4923 | 3.5034 | 3.5034 | +0.0001 | +0.0112 | −0.0030 |
| 1500 | 3.3462 | 3.3595 | 3.3609 | +0.0015 | +0.0148 | −0.0003 |
| 2000 | 3.2565 | 3.2727 | 3.2760 | +0.0033 | +0.0196 | +0.0020 |
| 2500 | 3.1948 | 3.2116 | 3.2118 | +0.0002 | +0.0170 | −0.0004 |
| 3000 | 3.1485 | 3.1647 | 3.1666 | +0.0019 | +0.0181 | +0.0005 |
| 3500 | 3.1136 | 3.1299 | 3.1309 | +0.0010 | +0.0172 | +0.0003 |
| 4000 | 3.0884 | 3.1044 | 3.1055 | +0.0011 | +0.0171 | +0.0003 |
| 4500 | 3.0720 | 3.0884 | 3.0897 | +0.0013 | +0.0177 | +0.0004 |
| 4768 (full) | 3.0717 | 3.0864 | 3.0868 | +0.0004 | +0.0151 | −0.0002 |

**Train loss** (main head, same seed and data order, step-matched means): `210` − `206` =
−0.0041 over steps 500–1000, −0.0004 over 1000–2000, +0.0000 over 2000–3000, +0.0002 over
3000–4000, +0.0002 over 4000–4768.

The arm starts 0.006 ahead of L5d on both seeds, the lead is gone by step 1500, and from
step 2500 the pair gap stays within ±0.0005 of zero. `194`'s +0.0032 at `screen` (1.1σ, one
seed) is not reproduced at either seed here.

## Probes (`post_queue_small13/`, GPU, run by the queue after this run)

**Eval-time $K_{sel}$** (`probe_ksel.json`, 512 windows; trained at 128).

| $K_{sel}$ at eval | `209` | `210` | global keys per token at the last position |
|---|---|---|---|
| 64 | 3.0708 (+0.0008) | 3.0695 (+0.0009) | 3456 |
| 128 | 3.0701 | 3.0686 | 3840 |
| 256 | 3.0701 (+0.0000) | 3.0684 (−0.0002) | 4608 |

As at `screen` (≤ +0.002): the selection is not starved at 128, and 64 costs 0.001 without
retraining. The trained value stays 128 (ADR-078, "not chosen").

**Loss by position** (`eval_ctx2048.json`, full held-out, context 2048).

| | all | 0–512 | 512–1 k | 1–2 k |
|---|---|---|---|---|
| `205` L5d-segmean | 3.0905 | 3.1620 | 3.0677 | 3.0662 |
| `206` L5d-segmean | 3.0863 | 3.1568 | 3.0636 | 3.0623 |
| `207` L5h $j_b$ = 1 | 3.0767 | 3.1533 | 3.0537 | 3.0499 |
| `208` L5h $j_b$ = 1 | 3.0740 | 3.1499 | 3.0518 | 3.0472 |
| `209` L5g | 3.0897 | 3.1599 | 3.0677 | 3.0657 |
| `210` L5g | 3.0866 | 3.1564 | 3.0641 | 3.0630 |
| **L5g pair − comparator pair** | −0.0002 | −0.0012 | +0.0002 | +0.0001 |
| **L5h pair − comparator pair** | −0.0130 | −0.0078 | −0.0130 | −0.0157 |

L5g matches L5d in every bucket; at `screen` `194` paid its +0.003 beyond position 512, and
that is gone. L5h's gain over L5d (H20, `207`/`208`) grows with position, −0.008 inside the
first 512 tokens to −0.016 over 1–2 k: it is largest where the global range holds most keys,
as at `screen`.

**Copy probe** (`probe_copy.json`, 512 windows, source 256–320 repeated at 1792–1856).

| | copy loss | control loss | control − copy |
|---|---|---|---|
| `205` | 3.7410 | 2.9999 | −0.741 |
| `206` | 3.7453 | 2.9936 | −0.752 |
| `207` | 3.7101 | 2.9858 | −0.724 |
| `208` | 3.6994 | 2.9802 | −0.719 |
| `209` | 3.7336 | 3.0023 | −0.731 |
| `210` | 3.7426 | 2.9982 | −0.744 |

No arm copies a span from 1.5 k tokens back: the repeated span is 0.72–0.75 nats harder than
the control in all six, as in every L5d-family arm at `screen`. Reported without a threshold
(ADR-066 §2). L5h's copy loss is 0.03–0.05 lower than the comparator's, about twice its
overall gain, but its gap is still negative.

These complete the ADR-066 §2 evals that `207`/`208`'s write-ups owed (ADR-077 §3); they do
not change H20's reading.

## Run health

| | |
|---|---|
| wall-clock | 22.37 h; summed `step_s` 22.139 h + evals 0.206 h + checkpoints 0.011 h → **0.04 % unaccounted** |
| throughput | 31.4 k tok/s median, flat (first and last 300 steps agree to 0.2 %) |
| thermal | **0 of 476 records with `n_thermal` > 0**, max 75 °C, min clock 1905 MHz |

## Limits

Two seeds, 2 k context, one schedule and one $K_{sel}$ trained. The reads saving (0.31× at
position 2048, towards 0.25× with context) is arithmetic: the reference implementation scores
every key and masks, so the arm ran 6.8 % *slower* than L5d, and a measured saving needs an
implementation that skips (not in ADR-078). At 2 k the global range is at most ≈ 1.9 k keys,
so $K_{sel}$ = 128 is a twelfth of it or more; at 8 k it would be a sixtieth, which this pair
does not test. The schedule was trained on L5d, not on L5h.

## Interpretation

Seed 1 ends at 3.0868 nats and the L5g `[F,S,S,S] × 2` pair at 3.0883, 0.0002 below the
L5d-segmean pair trained at the same commit and budget (0.1σ). Under ADR-078 §3 that is 0.024
inside the line for H21's loss clause (Δ ≤ +0.0241 against $T$ = 0.0300), so **H21's loss
clause is supported at two seeds**: reading the whole global cache at iterations 1 and 5 and
only the 128 highest-scoring keys at the other six costs nothing measurable against reading
all of it at every iteration, at 2.5 B tokens and 2 k context. Both seeds are within 0.3σ of
their comparator seed, the gap is flat from step 2500, no position bucket shows a cost, and
the small `screen` cost (+0.0032) did not grow, it disappeared. Halving $K_{sel}$ at eval
time costs a further 0.001. The reads half of H21 (0.31× at position 2048) stays arithmetic
until an implementation skips the unread keys, which is S6's input now (ADR-078 §4); whether
the schedule becomes a ladder default, alone or on L5h, is for a further ADR.
