# 218-l8e-small-s0 — L8e, the hashed 2/3-gram engram table in host RAM on L5, at `small`, seed 0 (ADR-087): 2.9889 nats, **−0.0889 vs `132` (30σ) — per-seed and provisional; H24's verdict waits for `219`**; the lead shrinks from −0.100 at step 1000 to −0.089; step 1.155× L5's with the rank-partitioned updater (update 10.8 %, scatter 1.9 % of the step)

`python -m scripts.train.train --rung L8e --id 218-l8e-small-s0 --tokens 2.5e+09 --micro-batch 4 --seed 0` · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens (16 × 4 × 2048 × 4) · config in `config.yaml` (`197`'s config at 2.5 B tokens: the L5 preset with `engram.enabled: true`, `rows: 2097152`, `ngrams: [2, 3]`, `placement: host`), per-step log in `log.jsonl`. Code at the `queue_small_15` gate commit `9b85aa8` (the rank-partitioned host updater of ADR-087 §1, merged as `2f5c214`; rig `055` passed the step-time gate). Run 2026-12-11 02:59 – 19:28.

**Bears on:** **H24**, first clause ("lowers held-out loss vs L5 by more than 4σ at matched
active FLOPs; table parameters reported, not matched"), by **ADR-087 §5** on pair means against
the L5 pair `132`/`133`, σ = 0.0030. This is the first seed: **per-seed and provisional, no
verdict.** Systems side: P16 placement data (step-time shares, host RAM).

## Reading so far (ADR-087 §5; the verdict is on the pair)

| rule | measured (seed 0 only) | reading |
|---|---|---|
| Δ = L8e pair − L5 pair (3.0748): *supported* if ≤ −0.0178; *weakened* if > −0.0059 | `218` − `132` = **−0.0889** (−2.89 %, 30.0σ) | provisional; the pair is *supported* if `219` ≤ 3.1251 and *weakened* only if `219` > 3.1489 (`133`: 3.0717) |
| share of the L5–L1 gap closed (0.1909 on pair means; 60 % at `screen`) | seed 0: 0.0889 of 0.1969 (`132` − `130`) = **45 %** | reported with the pair |
| does the lead keep shrinking with tokens? | −0.182 at step 100, −0.100 at 1000, −0.092 at 3000, −0.089 at the end | yes, slowly: about 0.002 per 500 steps over the second half |
| wiki-lead with covered splits, pair compare | runs after `219` | — |

σ multiples use the unrounded 0.00296; unrounded finals are 2.988873 (`218`) and 3.077789 (`132`).

## Numbers

| | |
|---|---|
| model params | 78.07 M total, 53.49 M non-embedding (`132`: 77.48 M / 52.90 M; the 0.59 M is $W_e$) |
| **engram table params (host, not in the count above)** | **1.61 B** (2²¹ × 768), ≈ 20× the model; not matched |
| tokens | 2.500 B in 4768 steps |
| final val loss (full held-out, 5606 windows) | **2.9889** nats (`132` 3.0778, L1 `130` 2.8808) |
| final train loss (last step, main head) | 2.9896 |
| router aux (last step) | 0.0080 |
| throughput (median step) | 42,638 tokens/s aggregate, **0.866× `132`'s** 49,232 |
| peak memory per GPU | 4.62 GiB (`132`: 3.86) |
| peak host RAM (used, sampled each minute, 988 samples) | **39,935 MiB** (39.0 GiB); median 38,510 MiB; shared (the table, its optimiser state, the exchange buffers) peak 23,733 MiB; least available 217.6 GiB |
| wall-clock (this session) | 16.48 h (`132`: 14.25 h) |
| seed | 0 |
| $r$ | fixed 8 |
| routing at the end | entropy 0.9998 of $\ln 8$, 8.00 effective experts, 0 dead |

**Curve** (976-window evals; last row full held-out).

| step | `132` (L5) | `218` | `218` − `132` | L1 `130` |
|---|---|---|---|---|
| 100 | 5.6986 | 5.5164 | −0.1822 | 6.1921 |
| 300 | 4.3518 | 4.2083 | −0.1435 | 4.4620 |
| 500 | 3.8561 | 3.7558 | −0.1003 | 3.8219 |
| 1000 | 3.4914 | 3.3919 | −0.0995 | 3.3603 |
| 1500 | 3.3481 | 3.2502 | −0.0979 | 3.1896 |
| 2000 | 3.2627 | 3.1669 | −0.0958 | 3.0925 |
| 2500 | 3.2008 | 3.1075 | −0.0934 | 3.0212 |
| 3000 | 3.1541 | 3.0624 | −0.0917 | 2.9702 |
| 3500 | 3.1187 | 3.0286 | −0.0901 | 2.9278 |
| 4000 | 3.0940 | 3.0046 | −0.0894 | 2.8992 |
| 4500 | 3.0782 | 2.9897 | −0.0885 | 2.8814 |
| 4768 (full) | 3.0778 | 2.9889 | −0.0889 | 2.8808 |

**Train loss** (main head, same seed and data order, step-matched means): `218` − `132` =
−0.149 over steps 100–500, −0.105 over 500–1000, −0.100 over 1000–2000, −0.098 over
2000–3000, −0.096 over 3000–4000, −0.094 over 4000–4768.

The lead falls fast to step 500 and then by about 0.002 per 500 steps; it has not stopped at
the end. At 1 B tokens it is −0.096 here against −0.077 at the end of `197`; the two runs have
different learning-rate schedules, so that is not a like-for-like point.

## Host table: cost per step (ADR-087 §5)

Medians over all 4768 steps; shares are sums over the run. `197` is the same arm with the
one-process updater.

| | `218` | share of the step | `197` |
|---|---|---|---|
| step | 12.30 s (`132`: 10.65 s → **1.155×**; rig `055`: 1.153×) | | 17.15 s (1.59×) |
| lazy sparse Adam on the host, four ranks (`engram_update_s`) | 1.32 s (1.16–1.49) | **10.8 %** | 4.08 s, 23.8 % |
| gradient scatter (`engram_scatter_s`) | 0.24 s (0.20–0.45) | **1.9 %** | 0.92 s, 5.4 % |
| remainder of the overhead (gather, copies, $W_e$) | ≈ 0.08 s | < 1 % | ≈ 1.35 s |
| rows touched per step | 547,680 (539,602–555,380), 26.1 % of the table | | 547,774 |

The step ratio over a full run matches rig `055`'s six-step measurement. `132` ran at an older
commit and driver, so the ratio and the remainder are not same-commit numbers; rig `055`'s
are (L5 10.88 s, L8e 12.54 s). Host RAM: "used" stays between 38.5 and 39.9 GiB for the whole
run and never shows `197`'s excursions to 55–60 GiB (0 of 988 samples above 45 GiB), which
fits the removal of the per-step 2 GB save and load.

## Run health

| | |
|---|---|
| wall-clock | 16.476 h; summed `step_s` 16.282 h + evals 0.160 h + checkpoints 0.024 h → **0.06 % unaccounted** |
| throughput | 42.6 k tok/s median, flat (first and last 300 steps agree to 0.2 %) |
| thermal | **0 of 476 records with `n_thermal` > 0**, max 77 °C, min clock 1897 MHz |

## Limits

One seed of a pair; ADR-087 §5 takes no verdict from it. The comparison is at matched tokens
and active FLOPs, not parameters: the table adds 1.61 B, and no parameter-matched control
exists (ADR-065). The lead is still shrinking at 2.5 B tokens, so its size at `medium` is not
known. The pair verdict, the wiki-lead eval and the pair compare are in `219-l8e-small-s1/results.md` (added 2026-12-12: pair 2.9901, −0.0846, H24's first clause supported). Gather time has no timer of
its own.

## Interpretation

Seed 0 of the L8e pair ends at 2.9889 nats, 0.0889 below its L5 comparator seed `132` (30σ,
−2.89 %). That is larger than `197`'s −0.0772 at `screen`, and it closes 45 % of this seed's
L5–L1 gap, down from 60 % at `screen` because L1 gains more from the extra tokens. The lead
keeps shrinking, from −0.100 at step 1000 to −0.089 at the end, at about 0.002 per 500 steps.
The reading is per-seed and provisional: H24's first clause is decided on the pair, and `219`
would have to end above 3.1251, 0.053 worse than its own comparator `133`, for the pair to
miss "supported". On the systems side the rank-partitioned updater holds over a full run:
the step is 1.155× L5's (rig `055`: 1.153×, gate 1.25×), the update is 10.8 % of the step and
the scatter 1.9 %, against 23.8 % and 5.4 % in `197`, and host RAM stays flat at 39 GiB used
with 23.2 GiB shared. The table's 1.61 B parameters are not matched.
