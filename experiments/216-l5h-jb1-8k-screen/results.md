# 216-l5h-jb1-8k-screen — L5h with the bridged global cache ($j_b$ = 1) trained at context 8192: 3.3248 nats, **−0.0301 vs L5d-segmean-8k `215` (−0.90 %, 10.2σ) → H20's loss clause *supported* at 8 k at one seed, and the arm beats L5d** (ADR-086 §3); the lead is twice the one at 2 k (−0.0150 at `screen`, −0.0130 at `small`). Beside it: −0.0111 vs L5-8k `158` (3.7σ, under the 4σ line: not read). H21 at 8 k: silent until `217`

`python -m scripts.train.train --rung L5h-jb1 --id 216-l5h-jb1-8k-screen --tokens 1e9 --micro-batch 1 --seed 0 --set context=8192 experts.d_ff=896` · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens (16 × 1 × 8192 × 4) · config in `config.yaml` (`215`'s config with the global cache built from iteration 1 through its own bridge projections), per-step log in `log.jsonl`. Code at the `queue_screen_28` gate commit `2f5c214` (the same as `215`). Run 2026-12-08 19:30 – 2026-12-09 21:32.

**Bears on:** **H20** ($\mathcal{G}$ built from an early iteration costs ≤ 2 % loss vs
$\mathcal{G}$ from the final vector at 2 k–8 k context), its 8 k end, by **ADR-086 §3** against
`215`: **loss clause supported at one seed**. **H21** at 8 k: **silent** until `217`, for
which this run is the comparator. The prefill clause of H20 (iterations per prompt token drop
by ≈ $r/j_b$) is a systems claim and is **silent** here. One seed, σ = 0.0030 (ADR-066 §1);
at one seed a difference is read only past 4σ = 0.0119.

## Verdict (ADR-086 §3, one seed)

| rule | measured | reading |
|---|---|---|
| H20 at 8 k: `216` − `215`; *supported* at one seed if ≤ +0.0726 (T = 0.0667 + 2σ), *weakened* if greater | **−0.0301** (−0.90 %, 10.2σ) | **supported**, 0.1027 inside the line |
| beats L5d at 8 k: `216` − `215` < −4σ = −0.0119 | −0.0301 | **yes**, by 0.0182 past the line |
| reported beside it: `216` − `158` (L5-8k) | −0.0111 (−0.33 %, 3.7σ) | under 4σ at one seed: **not read**; the arm is no worse than L5-8k, and whether it is better is not established |
| reported beside it: `216` − `159` (L5d, aux summed) | −0.0363 (−1.08 %, 12.3σ) | carries I33's aux difference as well; the clean comparison is the first row |
| H21 at 8 k: `217` − `216` | pending | *weakened* if > +0.0393, i.e. `217` > 3.3641 |

σ multiples use the unrounded 0.00296; unrounded finals: `216` 3.324808, `215` 3.354865, `158`
3.335892, `159` 3.361082.

**Against 2 k.** The same arm against its L5d-segmean comparator: −0.0150 at `screen`
(`184` − `162`), −0.0130 on pair means at `small` (`207`/`208` − `205`/`206`), and −0.0301
here. The lead at 8 k is about twice the lead at 2 k. At 2 k the arm ended level with L5
(+0.0007 on pair means); at 8 k it ends 0.0111 below L5-8k, which one seed does not resolve.

## What follows (ADR-086 §4)

H20's condition is met. ADR-086 §4 acts on H20 and H21 together, so nothing follows until
`217` ends: if H21 is also met, the schedule on L5h is the candidate for S6 and for an 8 k
`small`-budget confirmation, each by its own ADR. No default changes; ADR-085 already makes
the bridged cache the L5d family's default at 2 k.

## Numbers

| | |
|---|---|
| params | 77.87 M total, 53.30 M non-embedding (`215`: 77.48 M / 52.91 M; the bridge projections add 0.39 M) |
| tokens | 1.000 B in 1907 steps |
| **final val loss** (full held-out, 1401 windows of 8192) | **3.3248** nats |
| final train loss (last step): main / total | 3.2801 / 3.2881 (router aux 0.0081) |
| throughput (median step) | 10,720 tokens/s aggregate (`step_s` median 48.91 s); `215`: 10,731, so 0.999× |
| peak memory per GPU | 3.98 GiB (`215`: 3.97; as rig `056`) |
| wall-clock (this session) | **26.02 h** (`215`: 26.00 h; rig `056` projected 25.5 h); 2.0 h over a node-day, allowed by ADR-086 §5 |
| seed | 0 |
| $r$ | fixed 8 |
| routing at the last step | `load_max` 0.135 / `load_min` 0.120, entropy 0.9997 of $\ln 8$, 7.99 effective experts, 0 dead |

**Curve** (244-window evals; last row full held-out):

| step | `158` (L5-8k) | `215` (L5d-segmean) | `216` | `216` − `215` | `216` − `158` |
|---|---|---|---|---|---|
| 100 | 5.6180 | 5.5417 | 5.5379 | −0.0038 | −0.0801 |
| 300 | 4.4137 | 4.3802 | 4.3559 | −0.0243 | −0.0578 |
| 500 | 3.9160 | 3.9269 | 3.8792 | −0.0477 | −0.0368 |
| 700 | 3.6798 | 3.6937 | 3.6589 | −0.0348 | −0.0209 |
| 1000 | 3.5082 | 3.5273 | 3.4941 | −0.0332 | −0.0141 |
| 1300 | 3.4153 | 3.4344 | 3.4023 | −0.0321 | −0.0130 |
| 1500 | 3.3745 | 3.3945 | 3.3622 | −0.0323 | −0.0123 |
| 1700 | 3.3473 | 3.3686 | 3.3367 | −0.0319 | −0.0106 |
| 1900 | 3.3315 | 3.3531 | 3.3211 | −0.0320 | −0.0104 |
| 1907 (full) | 3.3359 | 3.3549 | 3.3248 | −0.0301 | −0.0111 |

**Train loss** (main head, same seed and data order, step-matched means): `216` − `215` =
−0.0276 over steps 1–500, −0.0345 over 500–1000, −0.0311 over 1000–1500, −0.0301 over
1500–1907; `216` − `158` = −0.0697, −0.0215, −0.0137, −0.0111 over the same stretches.

The lead over `215` opens by step 300, peaks at −0.048 at step 500 and is −0.032 ± 0.001
from step 1000 to the end. Against L5-8k the early lead (which L5d also has, from the global
cache) shrinks through the run and settles near −0.011 from step 1700.

## Run health

| | |
|---|---|
| wall-clock | 26.023 h; summed `step_s` 25.902 h + evals 0.104 h + checkpoints 0.013 h → **0.02 % unaccounted** |
| throughput | 10.72 k tok/s median, flat (first and last 300 steps agree to 0.25 %); 0.1 % below `215` at the same commit and driver, so the bridged cache costs nothing measurable at 8 k, as rig `056` showed |
| thermal | **0 of 190 records with `n_thermal` > 0**, max 68 °C, min clock 1912 MHz |

## Limits

One seed at `screen`. The verdict is on the loss clause only; the prefill saving
(≈ $r/j_b$ = 8× fewer iterations per prompt token) is not measured by a training run. The
reading against L5-8k is 3.7σ and is not a result. The position split (`eval_context` 8192
by bucket) and the copy probe ran after `217` (2026-12-11) and are written up in
`217-l5h-jb1-fsss-8k-screen/results.md` §Evals: the lead over `215` is in every bucket,
−0.014 in the first 512 tokens and −0.027 to −0.032 after; no arm passes the copy probe.

## Interpretation

L5h with the global cache built from the first iteration's state ends at 3.3248 nats at 8 k,
0.0301 below `215`, the same model with the cache built from the final vector (−0.90 %,
10.2σ). H20 allows the early cache a cost of up to 2 %; at 8 k it has no cost and a gain, so
**H20's loss clause is supported at its 8 k end at one seed**, and by ADR-086 §3's second
line the arm beats L5d at 8 k. The lead is about twice what the same change gave at 2 k
(−0.0150 at `screen`, −0.0130 at `small`), opens within 300 steps and holds at −0.032 from
step 1000. The run also ends 0.0111 below L5-8k (`158`), where L5d-segmean ends 0.0190
above it, but that is 3.7σ on one seed and is not read. Throughput and memory equal `215`'s.
`217`, the same arm with the `[F,S,S,S] × 2` schedule and $K_{sel}$ = 128, started at 21:32
on Dec 9 and reads H21 at 8 k against this run (weakened if `217` > 3.3641); ADR-086 §4
acts once both are in.
