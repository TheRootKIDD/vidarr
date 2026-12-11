# 215-l5d-segmean-8k-screen — L5d with the router aux averaged over segments (ADR-038), trained at context 8192: 3.3549 nats; the comparator for `216`/`217` (ADR-086). Beside it: −0.0062 vs `159` (the same arm with the aux summed; 2.1σ, under the 4σ line, so no question is recorded) and +0.0190 vs L5-8k `158` (+0.57 %, 6.4σ, inside H15a's 2 % allowance). H20 and H21 at 8 k: silent until `216` and `217`

`python -m scripts.train.train --rung L5d --id 215-l5d-segmean-8k-screen --tokens 1e9 --micro-batch 1 --seed 0 --set context=8192 experts.d_ff=896` · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens (16 × 1 × 8192 × 4) · config in `config.yaml` (`159`'s config with `router.segment_aux: mean`), per-step log in `log.jsonl`. Code at the `queue_screen_28` gate commit `2f5c214`. Run 2026-12-07 17:30 – 2026-12-08 19:30.

**Bears on:** **H20** and **H21** at 8 k, as the comparator ADR-086 §1 asked for: **silent on
both** until `216` (bridged cache) and `217` (bridged cache with the `[F,S,S,S] × 2` schedule)
end. Reported beside them by ADR-086 §3: **I33**'s size at 8 k (`215` − `159`) and **H15a**'s
8 k cost against a clean comparator (`215` − `158`). One seed, σ = 0.0030 (ADR-066 §1); at one
seed a difference is read only past 4σ = 0.0119.

## Readings (ADR-086 §3, "reported beside them")

| | measured | reading |
|---|---|---|
| I33 at 8 k: `215` − `159` (aux averaged over 16 segments against summed) | **−0.0062** (−0.18 %, 2.1σ) | under 4σ: **no question is recorded and no old verdict is rewritten**; the sign is the one `159` expected (a 16× balancing weight costs the main loss a little) |
| H15a at 8 k with the clean comparator: `215` − `158` | **+0.0190** (+0.57 %, 6.4σ) | inside T = 0.0667; past 4σ, so readable at one seed: **H15a's 8 k end stays supported** (`159` read +0.0252, +0.76 %) |
| H20 at 8 k: `216` − `215` | pending | *supported* at one seed if ≤ +0.0726, i.e. `216` ≤ 3.4275; "beats L5d" if < −0.0119, i.e. `216` < 3.3430 |
| H21 at 8 k: `217` − `216` | pending | *weakened* if > +0.0393 |

σ multiples use the unrounded 0.00296; unrounded finals: `215` 3.354865, `159` 3.361082, `158`
3.335892.

## Numbers

| | |
|---|---|
| params | 77.48 M total, 52.91 M non-embedding (as `159`) |
| tokens | 1.000 B in 1907 steps |
| **final val loss** (full held-out, 1401 windows of 8192) | **3.3549** nats |
| final train loss (last step): main / total | 3.3109 / 3.3187 (router aux **0.0079**; `159`: 0.1280, `158`: 0.0077) |
| throughput (median step) | 10,731 tokens/s aggregate (`step_s` median 48.86 s, p90/median 1.005); `159`: 10,992 |
| peak memory per GPU | 3.97 GiB (as `159` and rig `056`) |
| wall-clock (this session) | **26.00 h** (`159`: 25.38 h; rig `056` projected 25.4 h); 2.0 h over a node-day, allowed by ADR-086 §5 |
| seed | 0 |
| $r$ | fixed 8 |
| routing at the last step | `load_max` 0.138 / `load_min` 0.116, entropy 0.9993 of $\ln 8$, 7.99 effective experts, 0 dead |

**Curve** (244-window evals; last row full held-out):

| step | `158` (L5-8k) | `159` (L5d, aux summed) | `215` | `215` − `159` | `215` − `158` |
|---|---|---|---|---|---|
| 500 | 3.9160 | 3.9716 | 3.9269 | −0.0447 | +0.0109 |
| 1000 | 3.5082 | 3.5392 | 3.5273 | −0.0119 | +0.0191 |
| 1500 | 3.3745 | 3.4018 | 3.3945 | −0.0074 | +0.0200 |
| 1900 | 3.3315 | 3.3587 | 3.3531 | −0.0056 | +0.0216 |
| 1907 (full) | 3.3359 | 3.3611 | 3.3549 | −0.0062 | +0.0190 |

**Train loss** (main head, same seed and data order, step-matched means): `215` − `159` =
−0.0241 over steps 500–1000, −0.0091 over 1000–1500, −0.0069 over 1500–1907; `215` − `158` =
+0.0130, +0.0173, +0.0190 over the same stretches.

Averaging the aux helps early (−0.045 at step 500) and the lead shrinks to −0.006 by the end,
where it has been within ±0.001 since step 1300. Against L5-8k the cost settles at about
+0.02 from step 900.

## Run health

| | |
|---|---|
| wall-clock | 25.997 h; summed `step_s` 25.877 h + evals 0.104 h + checkpoints 0.013 h → **0.01 % unaccounted** |
| throughput | 10.73 k tok/s median, flat (first and last 300 steps agree to 0.15 %); 2.4 % below `159`, which ran at an older commit and driver, so the difference is not a same-commit measurement |
| thermal | **0 of 190 records with `n_thermal` > 0**, max 69 °C, min clock 1912 MHz |

## Limits

One seed at `screen`. The I33 reading (−0.0062) is 2.1σ: its sign is as expected but its size
is not established, and it compares runs seven weeks and one driver apart. The position
split (`eval_context` by bucket) and the copy probe ran after `217` (2026-12-11) and are
written up in `217-l5h-jb1-fsss-8k-screen/results.md` §Evals (`eval_ctx8192.json` and
`probe_copy.json` here hold the numbers).

## Interpretation

L5d trained at 8 k with the router auxiliary loss averaged over its 16 segments ends at
3.3549 nats. That is 0.0062 below `159`, the same arm with the aux summed: the 16× balancing
weight that I33 flagged cost about 0.2 % at 8 k, in the direction `159` expected, but at 2.1σ
on one seed it is under the 4σ line, so by ADR-086 §3 no question is recorded and no L5d
verdict changes. Against L5-8k (`158`) the clean comparator costs +0.0190 (+0.57 %, 6.4σ),
well inside H15a's 2 % allowance, so H15a's 8 k end stays supported with a slightly smaller
cost than `159` showed (+0.76 %). The run's purpose is to be the comparator: H20's 8 k end is
read from `216` − `215` and H21 at 8 k from `217` − `216`, and both are silent until those
runs end (about 21:30 Dec 9 and 01:45 Dec 11).
