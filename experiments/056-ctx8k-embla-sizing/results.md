# 056-ctx8k-embla-sizing — rig for ADR-086 §2: the three 8 k arms fit (3.97 / 3.98 / 4.21 GiB per GPU against 10) and run at 11.5 k / 11.5 k / 10.6 k tokens/s → gate passed; `215`/`216`/`217` projected at ≈ 25.4 / 25.5 / 27.5 h, ≈ 78 h in all

Three optimiser steps of each arm at context 8192, run by `queue_screen_28` on 2026-12-07
17:17–17:30 with the GPUs otherwise idle. 4 × RTX 3060, DDP, micro-batch 1 × accumulation 16,
batch 524,288 tokens, seed 0, code at the gate commit `2f5c214`; arms in `config.yaml`,
per-arm logs in the sub-directories. Wall-clock 12.6 min in all.

**Bears on:** **H20** and **H21** at 8 k, as the sizing ADR-086 §2 asked for before `215`,
`216` and `217`. **No verdict; both silent**: three steps carry no loss information. The gate
(≤ 10 GiB per GPU for every arm) **passed**.

## Numbers

| arm (run) | params | peak per GPU | step 1 / 2 / 3 | tokens/s at step 3 | vs `l5d` |
|---|---|---|---|---|---|
| `l5d` (`215`, L5d-segmean) | 77.48 M | **3.97 GiB** | 47.9 / 46.0 / 45.4 s | 11,541 | 1.000× |
| `l5h-jb1` (`216`, bridged cache, $j_b$ = 1) | 77.87 M | **3.98 GiB** | 48.4 / 47.0 / 45.6 s | 11,508 | 0.997× |
| `l5h-jb1-fsss` (`217`, `[F,S,S,S] × 2`, $K_{sel}$ = 128) | 77.87 M | **4.21 GiB** | 52.1 / 51.3 / 49.3 s | 10,626 | 0.921× |

- **Memory:** all three are under half the 10 GiB line. The bridge adds 0.01 GiB and the
  schedule 0.23 GiB. `159` (L5d at 8 k, ADR-037) peaked at
  3.97 GiB, the same as `l5d` here.
- **Throughput:** the bridged cache costs nothing measurable (0.3 %). The schedule costs 7.9 %,
  because the reference implementation scores every key and masks; at 2 k it cost 6.8 %
  (`209`/`210`). No saving in reads is measured here.
- **Three steps are still warming up:** each arm's step time is still falling at step 3. The
  ratios between arms are more reliable than the absolute rates.

## Projected wall-clock (1 B tokens, 1907 steps)

| run | from step 3's rate | from `159`'s measured run (25.38 h, 11.07 k tok/s) × this rig's ratio | used |
|---|---|---|---|
| `215` | 24.1 h | 25.4 h | **≈ 25.4 h** |
| `216` | 24.1 h | 25.5 h | **≈ 25.5 h** |
| `217` | 26.1 h | 27.5 h | **≈ 27.5 h** |

The second column is used: `159` is the same model and context as `l5d` over a full run, with
its evals and checkpoints, and `215` ran at 10.7 k tok/s over its first 30 steps (warm-up
included), closer to `159`'s 11.07 k than to step 3's 11.5 k. Sum ≈ **78.4 h**, as ADR-086 §5
estimated (≈ 78 h), plus the evals. `215` started at 17:30 on Dec 7, so the three runs end
about 19:00 Dec 8, 20:30 Dec 9 and 00:00 Dec 11. Each is 1.4–3.5 h over `06`'s one-node-day
line, which ADR-086 §5 allows for these three runs.

## Interpretation

All three 8 k arms fit with more than half the per-GPU budget free, so the gate passes and
`215`, `216` and `217` run as ADR-086 queued them. Building the global cache from the first
iteration's state changes neither memory nor step time at 8 k; the `[F,S,S,S] × 2` schedule
costs 0.23 GiB and 8 % of throughput in this masking implementation, a little more than at
2 k, so its reads saving (0.26× at the last segment, by arithmetic) remains unmeasured. The
three runs are projected at about 78 h together, matching ADR-086's estimate. Nothing here
bears on the loss; H20 and H21 at 8 k are read from the runs. One seed, three steps per arm.
