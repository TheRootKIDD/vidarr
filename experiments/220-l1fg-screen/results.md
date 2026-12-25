# 220-l1fg-screen — L1-fg (fine-grained layered MoE) at `screen`

`python -m scripts.train.train --rung L1-fg --id 220-l1fg-screen --tokens 1e9 --micro-batch 1 --seed 0` (queue `queue_screen_30`, gate commit `72d3360`) · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens (64 accumulation steps × 1 × 2048 × 4) · lr 6e-4 · config in `config.yaml`, per-step log in `log.jsonl`.

**Bears on:** H6 (ADR-094 §1: the fine-grained layered baseline H6 is to be re-read against). **Silent at `screen`** (one seed): L1-fg is +0.0123 against coarse L1 (`106`), 2.9 $\sigma_\Delta$, and does not beat it, so ADR-094 §1's `small` pair is **not** triggered. Also silent on H4 (closed at `screen`, ADR-048), whose direction ($g$ = 1 stays) it does not contradict.

## What was run

L1-fg as built (ADR-094, branch `audit-fixes`): twelve layers, 1 shared expert (ungated, on every token) plus 31 routed experts of width 256, top-7, so the active FF width is 8 × 256 = 2048, as L1's 2 × 1024. Router and balance as L1: bias controller (`aux_free`, rate 0.001) with aux loss 0.001.

| | `106` L1 (coarse) | **`220` L1-fg** |
|---|---|---|
| experts | 8 routed, top-2, width 1024 | 1 shared + 31 routed, top-7, width 256 |
| parameters | 271,153,920 | 271,189,248 |
| GFLOP/token as built (ADR-093) | 0.5734 | 0.5736 |
| micro-batch | 2 | 1 (2 peaks at 10.63 GiB, over `06`'s line) |
| code / driver | pre-audit / 615 | `72d3360` / 620.85.02 |

## Numbers

| | |
|---|---|
| tokens | 1.000 B in 1907 steps |
| final val loss (full held-out, 5606 windows) | **3.2171** nats |
| final val loss, clean subset (ADR-095; 10,509,927 targets) | 3.2110 nats |
| final train loss (last step, main head) | 3.1854 |
| throughput | median 19,777 tokens/s aggregate (min 18,365); `106`: 50,200 |
| step | 26.4 s (`106`: 10.46 s), 2.5× |
| peak memory per GPU | 8.45 GiB |
| wall-clock | 14.16 h = 14.03 h of steps + 0.11 h evals + 0.02 h checkpoints (0.0 % unaccounted) |
| `n_thermal` | 0 in all 190 samples (`n_throttled` 4.0 throughout: the power cap, `06 §7`) |
| seed | 0 |

Routing at the end: load per expert 0.026–0.037 (uniform is 1/31 = 0.032), route entropy 0.9999 of maximum, no dead experts after step 110 (2–3 dead in steps 101–110, none later).

## Against its comparators

Read by ADR-066 §1 as amended by ADR-090: one seed against one seed, $\sigma_\Delta$ = $\sqrt2 \cdot$ 0.0030 = 0.0042; $|\Delta| \le 4\sigma_\Delta$ (0.0168) is silent.

| | val loss | $\Delta$ = `220` − it | in $\sigma_\Delta$ | reading |
|---|---|---|---|---|
| `106` L1 (coarse MoE) | 3.2048 | **+0.0123** (+0.38 %) | +2.9 | silent; does not beat L1 |
| `100` L0 (dense, $L_{ref}$) | 3.3358 | −0.1187 (−3.56 %) | −28 | beats dense |
| `110` L5 (design point) | 3.3328 | −0.1157 | −27 | — |

The clean-subset number has no comparator yet: `106` predates ADR-095. It is owed from a single-GPU re-score of `106` after the queue, beside I61's re-score of `220`. **Added 2026-12-25 (rig `060`):** `106`'s clean loss is 3.1988, so L1-fg − L1 on the clean set is +0.0122 (2.9 $\sigma_\Delta$), as on the full set; the single-GPU re-score of `220` matches its recorded eval to 2e-6 (I61 closed).

Midway evals (976 windows) track `106` within noise: step 1200 3.3400 vs 3.3354.

## Interpretation

At `screen`, splitting L1's experts four ways with a shared expert, at matched parameters and FLOPs as built, does not help: L1-fg ends 0.0123 behind the coarse L1, 2.9 $\sigma_\Delta$, inside the silent band and pointing against the fine-grained form. So ADR-094 §1's condition for a `small` pair (beats L1 by > 4 $\sigma_\Delta$) is not met, and H6 keeps L1 as its comparator. The audit's guess that "a real fine-grained layered baseline would likely widen the 1.67 % gap" is not borne out at this scale and seed: at `screen` the coarse L1 is at least as strong a baseline as L1-fg, so H6's comparison was not flattered by using it. Two limits: one seed, and lr 6e-4, which ADR-094 §2 is checking for L1 (`223`/`224`) but not for L1-fg; with 31 small experts a different lr optimum is plausible, and the router saw only ~1907 updates. The cost, in units: the reference implementation loops over 31 experts, so a step takes 2.5× L1's (26.4 s vs 10.46 s, partly micro-batch 1 instead of 2) for the same 0.574 GFLOP/token, and the run took 14.2 h against `106`'s 5.6 h. H6 is re-read once `221`–`226` are in.
