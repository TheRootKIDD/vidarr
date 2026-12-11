# 217-l5h-jb1-fsss-8k-screen — L5h ($j_b$ = 1) with the `[F,S,S,S] × 2` global-attention schedule, $K_{sel}$ = 128, trained at context 8192: 3.3278 nats, **+0.0030 vs L5h-8k `216` (+0.09 %, 1.0σ) against the +0.0393 line → H21's loss clause *met* at 8 k at one seed, on the bridged cache, with $K_{sel}$ not scaled** (ADR-086 §3). −0.0271 vs L5d-segmean-8k `215` (9.1σ); −0.0081 vs L5-8k `158` (2.7σ, not read). With `216`, both of ADR-086 §4's conditions are met: the next step is the user's (I52)

`python -m scripts.train.train --rung L5h-jb1 --id 217-l5h-jb1-fsss-8k-screen --tokens 1e9 --micro-batch 1 --seed 0 --set context=8192 experts.d_ff=896 attention.schedule=[F,S,S,S,F,S,S,S] attention.k_sel=128` · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens (16 × 1 × 8192 × 4) · config in `config.yaml` (`216`'s config with the schedule), per-step log in `log.jsonl`. Code at the `queue_screen_28` gate commit `2f5c214` (the same as `215` and `216`). Run 2026-12-09 21:32 – 2026-12-11 01:34.

**Bears on:** **H21** (full global attention at every 4th iteration, the others attending to
the last full iteration's top-$K_{sel}$ keys, matches full attention at every iteration within
1 % loss), at 8 k and on L5h, by **ADR-086 §3** against `216`: **loss clause supported at one
seed**. The reads clause of H21 (global reads per token drop ≈ $m$×) is **silent**: the
reference implementation scores every key and masks, so no saving is measured. **H20** at
8 k: unchanged by this run (supported at one seed, `216`). One seed, σ = 0.0030 (ADR-066 §1).

## Verdict (ADR-086 §3, one seed)

| rule | measured | reading |
|---|---|---|
| H21 at 8 k on L5h: `217` − `216` against T = 1 % = 0.0334; *weakened* if > T + 2σ = +0.0393, otherwise met at one seed | **+0.0030** (+0.09 %, 1.0σ) | **met**, 0.0363 inside the line; the difference itself is within noise |
| reported beside it: `217` − `215` (L5d-segmean-8k) | −0.0271 (−0.81 %, 9.1σ) | the schedule keeps nine tenths of the bridged cache's lead over L5d (`216`: −0.0301) |
| reported beside it: `217` − `158` (L5-8k) | −0.0081 (−0.24 %, 2.7σ) | under 4σ at one seed: **not read** |
| H20 at 8 k: `216` − `215` (from `216`) | −0.0301 (10.2σ) | supported at one seed, beats L5d-8k |

σ multiples use the unrounded 0.00296; unrounded finals: `217` 3.327804, `216` 3.324808, `215`
3.354865, `158` 3.335892.

**Against 2 k.** On L5d at `small` the same schedule read −0.0002 on pair means
(`209`/`210` − `205`/`206`). At 8 k, where $K_{sel}$ = 128 is a sixtieth of the global range
rather than a twelfth, it reads +0.0030 on one seed. Not scaling $K_{sel}$ with the context
costs nothing that one seed can resolve.

## What follows (ADR-086 §4, "both met")

H20's and H21's conditions are both met at 8 k. By ADR-086 §4 the schedule on L5h is now the
candidate global-attention configuration for S6 and for an 8 k `small`-budget confirmation,
each by its own ADR. Neither is written here and nothing is queued: the confirmation is put
to the user as **I52**. No ladder default changes. The L5g-on-L5d arm at 8 k that ADR-086
held back "only if `217` weakens" is not needed.

## Numbers

| | |
|---|---|
| params | 77.87 M total, 53.30 M non-embedding (as `216`; the schedule adds none) |
| tokens | 1.000 B in 1907 steps |
| **final val loss** (full held-out, 1401 windows of 8192) | **3.3278** nats |
| final train loss (last step): main / total | 3.2856 / 3.2938 (router aux 0.0081) |
| throughput (median step) | 9,970 tokens/s aggregate (`step_s` median 52.58 s); `216`: 10,720, so **0.930×** (rig `056`: 0.923×) |
| peak memory per GPU | 4.21 GiB (`216`: 3.98; as rig `056`) |
| wall-clock (this session) | **28.03 h** (`216`: 26.02 h; rig `056` projected 27.5 h); 4.0 h over a node-day, allowed by ADR-086 §5 |
| seed | 0 |
| $r$ | fixed 8 |
| routing at the last step | `load_max` 0.130 / `load_min` 0.117, entropy 0.9997 of $\ln 8$, 8.00 effective experts, 0 dead |

**Curve** (244-window evals; last row full held-out):

| step | `158` (L5-8k) | `215` (L5d-segmean) | `216` (L5h) | `217` | `217` − `216` | `217` − `215` |
|---|---|---|---|---|---|---|
| 100 | 5.6180 | 5.5417 | 5.5379 | 5.5569 | +0.0190 | +0.0152 |
| 300 | 4.4137 | 4.3802 | 4.3559 | 4.3477 | −0.0082 | −0.0325 |
| 500 | 3.9160 | 3.9269 | 3.8792 | 3.8805 | +0.0013 | −0.0464 |
| 700 | 3.6798 | 3.6937 | 3.6589 | 3.6606 | +0.0017 | −0.0331 |
| 1000 | 3.5082 | 3.5273 | 3.4941 | 3.4963 | +0.0022 | −0.0310 |
| 1300 | 3.4153 | 3.4344 | 3.4023 | 3.4054 | +0.0031 | −0.0290 |
| 1500 | 3.3745 | 3.3945 | 3.3622 | 3.3659 | +0.0037 | −0.0286 |
| 1700 | 3.3473 | 3.3686 | 3.3367 | 3.3399 | +0.0032 | −0.0287 |
| 1900 | 3.3315 | 3.3531 | 3.3211 | 3.3248 | +0.0037 | −0.0283 |
| 1907 (full) | 3.3359 | 3.3549 | 3.3248 | 3.3278 | +0.0030 | −0.0271 |

**Train loss** (main head, same seed and data order, step-matched means): `217` − `216` =
+0.0012 over steps 1–500, +0.0018 over 500–1000, +0.0032 over 1000–1500, +0.0034 over
1500–1907; `217` − `215` = −0.0264, −0.0327, −0.0279, −0.0268 over the same stretches.

The schedule's cost against `216` is +0.001 to +0.002 through the first half and +0.003 to
+0.004 from step 1300. It grows slowly with training and stays about a tenth of the line.

## Run health

| | |
|---|---|
| wall-clock | 28.030 h; summed `step_s` 27.852 h + evals 0.160 h + checkpoints 0.014 h → **0.01 % unaccounted** |
| throughput | 9.97 k tok/s median, flat (first and last 300 steps agree to 0.1 %); 7.0 % below `216` at the same commit, the cost of scoring every key and masking |
| thermal | **0 of 190 records with `n_thermal` > 0**, max 71 °C, min clock 1905 MHz |

## Evals (ADR-086 §3; `post_queue28/`, GPU, run by the queue 01:34–02:55 on Dec 11 with the rig otherwise idle)

**Loss by position** (`eval_ctx8192.json` in each run; full held-out, 1401 windows of 8192).
`158` and `159` are their own `eval_ctx8192.json`, from their write-ups.

| | all | 0–512 | 512–1 k | 1–2 k | 2–4 k | 4–8 k |
|---|---|---|---|---|---|---|
| `158` L5-8k | 3.3358 | 3.4827 | 3.3370 | 3.3272 | 3.3264 | 3.3240 |
| `159` L5d-8k | 3.3610 | 3.4657 | 3.3573 | 3.3538 | 3.3549 | 3.3531 |
| `215` L5d-segmean | 3.3548 | 3.4614 | 3.3515 | 3.3473 | 3.3492 | 3.3465 |
| `216` L5h | 3.3247 | 3.4472 | 3.3246 | 3.3156 | 3.3170 | 3.3155 |
| `217` L5h + schedule | 3.3277 | 3.4414 | 3.3240 | 3.3187 | 3.3216 | 3.3192 |
| `216` − `215` (H20) | −0.0301 | −0.0142 | −0.0269 | −0.0317 | −0.0322 | −0.0310 |
| `217` − `216` (H21) | +0.0030 | −0.0058 | −0.0007 | +0.0031 | +0.0046 | +0.0037 |
| `216` − `158` (not read) | −0.0111 | −0.0355 | −0.0123 | −0.0116 | −0.0094 | −0.0085 |
| `215` − `158` | +0.0190 | −0.0213 | +0.0146 | +0.0200 | +0.0228 | +0.0224 |

- **H20:** the bridged cache's lead over `215` is in every bucket and is largest past
  position 1 k (−0.031 to −0.032), where most of the context is global; it is half that in
  the first 512 tokens, which the local window covers.
- **H21:** the schedule's cost is +0.003 to +0.005 past position 1 k and nothing before it
  (−0.006 in the first 512 tokens). It does not grow from the 2–4 k bucket to the 4–8 k
  bucket, so 128 selected keys are not starved as the cache grows to 8 k entries.
- **Against L5-8k:** `216` is below `158` in every bucket, by −0.035 in the first 512 tokens
  and −0.009 to −0.012 after; the lead shrinks with position. One seed each; ADR-086 does not
  read this.

**Eval-time $K_{sel}$** (`probe_ksel.json`, 512 windows; trained at 128).

| $K_{sel}$ at eval | `217` | global keys per token at the last position |
|---|---|---|
| 64 | 3.3118 (+0.0009) | 15,744 |
| 128 | 3.3109 | 16,128 |
| 256 | 3.3113 (+0.0004) | 16,896 |
| 512 | 3.3126 (+0.0018) | 18,432 |

Flat within 0.002, as at 2 k (`209`/`210`: ≤ +0.001): 64 keys cost 0.001 without retraining,
and more keys than trained do not help (512: +0.002). The selection is not starved at 128 of
up to 8 k. The trained value stays 128.

**Copy probe** (`probe_copy.json`; 512 windows, positions 256–319 repeated at 1792–1855, loss
on copied tokens 2–64).

| | copy | control | control − copy |
|---|---|---|---|
| `215` | 3.9124 | 3.3339 | −0.579 |
| `216` | 3.8462 | 3.2985 | −0.548 |
| `217` | 3.8646 | 3.3002 | −0.564 |

No arm copies: the repeated span is 0.55–0.58 nats harder than the original text in all
three, as at 2 k (`205`–`210`: −0.72 to −0.75). Neither the bridge nor the schedule changes
that; the cache is not used for exact recall. No threshold applies (ADR-066 §2).

## Limits

One seed at `screen`; "met at one seed" is ADR-066 §1's reading, not a two-seed verdict. The
schedule is tested only on the bridged cache at 8 k, so its effect on L5d at 8 k is not
separated (ADR-086 left that arm out unless this run weakened). The reads saving (0.26× of
the full schedule's at the last segment) is arithmetic, and in this implementation the
schedule costs 7 % of throughput and 0.23 GiB. The evals (added 2026-12-11) are one seed
each, the $K_{sel}$ sweep and copy probe on the first 512 windows.

## Interpretation

L5h trained at 8 k with full global attention only at iterations 1 and 5, and the other six
iterations restricted to the last full iteration's top 128 keys, ends at 3.3278 nats: 0.0030
above `216`, the same model with full attention at every iteration (+0.09 %, 1.0σ). H21
allows 1 %, so **its loss clause is met at 8 k at one seed**, on the bridged cache, and
without scaling $K_{sel}$ with the context, which was the point of the test: 128 keys out of
up to 8 k serve as well as 128 out of 2 k did. The arm keeps a 0.0271 lead over
L5d-segmean-8k (9.1σ). Its cost against `216` grows slowly through training to about +0.003,
a tenth of the allowance. With `216`, both conditions of ADR-086 §4 hold, so the schedule on
L5h becomes the candidate configuration for S6 and for an 8 k confirmation at the `small`
budget; that is a decision for the user (I52) and nothing is queued. The reads saving is
not measured here, and the masking implementation runs 7 % slower than `216`.
