# 214-l5f-small-s1 — L5f, attention residuals over iterations, at `small`, seed 1 (ADR-084): 3.0329 nats → **L5f pair `213`/`214` = 3.0341, −0.0407 vs the L5 pair `132`/`133` (13.7σ): beats L5 at `small`, and closes 21.3 % of the L5–L1 gap against the 25 % H25 names → H25 *weakened* at two seeds** (ADR-084 §3; 0.0011 past the −0.0418 line); the lead is flat from step 2000; a combined arm goes to the user (I51)

`python -m scripts.train.train --rung L5f --id 214-l5f-small-s1 --tokens 2.5e+09 --micro-batch 4 --seed 1` · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens (16 × 4 × 2048 × 4) · config in `config.yaml` (`198`'s config at 2.5 B tokens: the L5 preset with `middle.input_mix: attention_residual`), per-step log in `log.jsonl`. Code at the `queue_small_14` gate commit `722bbb2` (the same as `213`). Run 2026-12-07 00:59 – 17:08; `probe_mix` ran 17:08 on single GPUs with the rig otherwise idle.

**Bears on:** **H25** (attention residuals over iterations close ≥ 25 % of the L5-vs-L1 gap at
matched FLOPs), by **ADR-084 §3** on pair means against the L5 pair `132`/`133`, σ = 0.0030.
Also **H6**, reported without a verdict.

## Verdict (ADR-084 §3, pair means)

| | seed 0 | seed 1 | pair mean |
|---|---|---|---|
| L5f `213` / `214` | 3.0353 | 3.0329 | **3.0341** |
| L5 `132` / `133` (comparator) | 3.0778 | 3.0717 | 3.0748 |
| L1 `130` / `119` | 2.8808 | 2.8869 | 2.8839 |

| rule | measured | reading |
|---|---|---|
| H25, 25 % of the 0.1909 gap = 0.0477: *supported* if Δ ≤ −0.0536; *weakened* if Δ > −0.0418 | **Δ = −0.0407** (−1.32 %, 13.7σ) = **21.3 % of the gap** | **weakened** (0.0011, or 0.4σ, past the line; 0.0129 short of "supported") |
| beats L5 at `small`: Δ < −4σ = −0.0119 | −0.0407 | **yes**, by 0.0288 past the line |
| does the lead grow with tokens? (`screen`: −0.0180, 14.1 %, still growing) | pair Δ −0.036 at step 1000, −0.041 at 2000, within ±0.001 of −0.041 to the end | it grew past `screen`'s and stopped at step ≈ 2000 |
| H6, no verdict: pair − L1 pair | +0.1502 (+5.21 %, 51σ) | H6's *weakened* stands; the arm leaves 79 % of L5's gap open |

Per seed: `213` − `132` = −0.0425 (14.4σ), `214` − `133` = −0.0389 (13.1σ). The two L5f seeds
differ by 0.0024; the comparator's by 0.0061.

**How close to the line.** The pair is 0.0011 on the "weakened" side of −0.0418, less than half
a σ. The rule was fixed before the runs and is applied as written: two seeds close 21 % of
the gap, not 25 %, and the band around 25 % (± 2σ) does not reach them. Seed 0 alone sat in the
silent band against its own comparator seed; seed 1's smaller gain moved the pair across.

σ multiples use the unrounded 0.00296; the unrounded pair means are 3.034062 and 3.074755.

## What follows (ADR-084 §4, "beats L5 without meeting H25")

L5f is a candidate component for a combined arm with L5c or L5e, the other two arms that beat
L5 at `small`, by its own ADR. That is the user's call: opened as **I51**. Nothing is queued,
and the ladder default does not change.

## Numbers

| | |
|---|---|
| params | 77.53 M total, 52.96 M non-embedding (`133`: 77.48 M / 52.90 M) |
| tokens | 2.500 B in 4768 steps |
| final val loss (full held-out, 5606 windows) | **3.0329** nats |
| final train loss (last step, main head) | 3.0168 |
| router aux (last step) | 0.0076 |
| throughput (median step) | 43,483 tokens/s aggregate (0.884× `133`'s 49,172) |
| peak memory per GPU | 5.66 GiB (`133`: 3.86) |
| wall-clock (this session) | 16.14 h (`133`: 14.26 h) |
| seed | 1 |
| $r$ | fixed 8 |
| routing at the end | entropy 0.9999 of $\ln 8$, 8.00 effective experts, 0 dead |

**Curve** (976-window evals; last row full held-out). "pair" is the mean of
`213` − `132` and `214` − `133`.

| step | `133` (L5) | `214` | `214` − `133` | pair Δ |
|---|---|---|---|---|
| 500 | 3.8977 | 3.8399 | −0.0578 | −0.0315 |
| 1000 | 3.4923 | 3.4549 | −0.0374 | −0.0357 |
| 1500 | 3.3462 | 3.3065 | −0.0397 | −0.0397 |
| 2000 | 3.2565 | 3.2167 | −0.0398 | −0.0411 |
| 2500 | 3.1948 | 3.1537 | −0.0411 | −0.0424 |
| 3000 | 3.1485 | 3.1087 | −0.0398 | −0.0413 |
| 3500 | 3.1136 | 3.0743 | −0.0393 | −0.0409 |
| 4000 | 3.0884 | 3.0486 | −0.0398 | −0.0415 |
| 4500 | 3.0720 | 3.0323 | −0.0397 | −0.0412 |
| 4768 (full) | 3.0717 | 3.0329 | −0.0389 | −0.0407 |

**Train loss** (main head, same seed and data order, step-matched means): `214` − `133` =
−0.0430 over steps 500–1000, −0.0368 over 1000–2000, −0.0380 over 2000–3000, −0.0387 over
3000–4000, −0.0386 over 4000–4768.

The pair's lead is −0.041 from step 2000 to the end, within ±0.001. Over the same stretch the
L5–L1 gap it is measured against keeps widening, so the share closed falls through the run
(seed 0: 26 % at step 1000, 21.6 % at the end).

## Mix weights per iteration (`probe_mix.json` in each run; 256 held-out windows, step 4768)

Mean weight over tokens. Sources: $v_0$ = the middle block's input, $u_i$ = iteration $i$'s
update. `213` / `214`; `198` (`screen`, step 1907) in the last column for the weight on the
update just before.

| reads | $v_0$ | the update just before | the one before that | older updates, each | `198`: just before |
|---|---|---|---|---|---|
| iteration 2 | 0.166 / 0.196 | 0.834 / 0.805 | | | 0.826 |
| iteration 3 | 0.121 / 0.126 | 0.719 / 0.734 | 0.160 / 0.140 | | 0.730 |
| iteration 4 | 0.067 / 0.077 | 0.777 / 0.765 | 0.108 / 0.116 | 0.05 / 0.04 | 0.704 |
| iteration 5 | 0.059 / 0.058 | 0.764 / 0.761 | 0.111 / 0.118 | 0.02–0.04 | 0.690 |
| iteration 6 | 0.048 / 0.051 | 0.754 / 0.748 | 0.102 / 0.107 | 0.02–0.05 | 0.656 |
| iteration 7 | 0.044 / 0.046 | 0.723 / 0.730 | 0.110 / 0.100 | 0.02–0.04 | 0.664 |
| iteration 8 | 0.060 / 0.055 | 0.699 / 0.690 | 0.091 / 0.089 | 0.02–0.04 | 0.545 |
| final blocks | 0.070 / 0.070 | 0.344 / 0.368 ($u_8$) | 0.151 / 0.136 ($u_7$) | 0.05–0.11 | 0.209 |

Both seeds learn the same structure, to within 0.03 on every weight: each iteration reads
mostly the update just before it (0.69–0.83), about a tenth from the one before that, and
4–20 % from the block's input. With 2.5× the tokens the chain is sharper than at `screen`: the
weight on the previous update is 0.70–0.78 at iterations 4–8 against 0.55–0.70 in `198`, and
the final blocks put 0.34–0.37 on the last update against 0.21. The mix moves towards the
plain residual chain as training goes on, which fits a lead that stops growing.

## Run health

| | |
|---|---|
| wall-clock | 16.14 h; summed `step_s` 15.938 h + evals 0.180 h + checkpoints 0.008 h → **0.06 % unaccounted** |
| throughput | 43.5 k tok/s median, flat (first and last 300 steps agree to 0.1 %) |
| thermal | **0 of 476 records with `n_thermal` > 0**, max 79 °C, min clock 1897 MHz |

## Limits

Two seeds, 2 k context, one form of the mix (ADR-072: one learned query per mix). The verdict
sits 0.4σ from its line, so a third seed could move the pair into the silent band; it could
not plausibly reach "supported" (0.0129 away). The arm costs 11.6 % of throughput and
1.80 GiB against `133`, which was trained at an older commit and driver, so the cost is not a
same-commit measurement. The reference implementation keeps every iteration's update for the
mix, which is where the memory goes.

## Interpretation

Seed 1 ends at 3.0329 nats and the L5f pair at 3.0341, 0.0407 below the L5 pair (13.7σ, −1.32 %).
Replacing L5's residual sum over iterations with a learned per-token mix of the block's input
and the earlier updates therefore **beats L5 at `small` on both seeds**, by more than three
times the 4σ line, and by more than twice the lead `198` showed at `screen`. It does not do
what H25 claims: the pair closes 21.3 % of the 0.1909 gap between L5 and the layered L1 pair,
against 25 %, and under ADR-084 §3 that is 0.0011 past the "weakened" line, so **H25 is
weakened at two seeds**, narrowly. The lead reaches −0.041 by step 2000 and holds flat, while
L1 keeps pulling away from L5, so the share closed shrinks with tokens; the mix probe agrees,
showing weights that have moved towards a plain chain since `screen`. H6's *weakened* stands
with 79 % of the gap open. By ADR-084 §4 the arm is now a candidate component for a combined
arm with L5c or L5e, which is put to the user as I51. The cost is 11.6 % of throughput and
1.80 GiB per GPU.
