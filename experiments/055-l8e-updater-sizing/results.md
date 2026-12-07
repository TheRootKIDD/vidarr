# 055-l8e-updater-sizing — rig for ADR-087 §2: with the host update partitioned across the four DDP ranks, L8e's step is **1.153× L5's against the 1.25× gate → gate passed** (rig `052`: 1.603×); update 4.05 s → 1.32 s, scatter 0.92 s → 0.20 s; 4.62 GiB per GPU; the `small` pair `218`/`219` may run

Two 6-step DDP smokes (3.2 M tokens each) of the L5 and L8e presets, run by `queue_screen_28` on
2026-12-07 17:12–17:17 with the GPUs otherwise idle. 4 × RTX 3060, DDP, micro-batch 4, batch
524,288 tokens, seed 0, code at the merge and gate commit `2f5c214` (branch `l8e-updater`:
`scripts/train/engram_host.py` and one unit test); commands in `config.yaml`, per-arm logs in
the sub-directories. Wall-clock 4.5 min in all (most of it the two final full held-out evals).

**Bears on:** **H24** (a hashed 2/3-gram table read once per token lowers held-out loss vs L5
by more than 4σ at matched active FLOPs) and **P16** (the table lives in host memory), as the
gate ADR-071 §4 set and ADR-087 §2 repeats. **No verdict on either; both silent**: six steps
carry no loss information. The gate (L8e's median step ≤ 1.25× L5's, ≤ 10 GiB per GPU)
**passed**.

## Numbers

Median over steps 2–6 (`step_s` from `log.jsonl`); step 1 carries warm-up. Rig `052` is the
same method at commit `d5ac422`, with the one-process updater.

| | L5 | L8e | ratio / Δ | rig `052` L8e |
|---|---|---|---|---|
| step time | 10.88 s | **12.54 s** | **1.153×** (+1.66 s); gate 1.25× = 13.60 s, 1.06 s to spare | 17.42 s (1.603×) |
| throughput | 48.2 k tok/s | 41.8 k tok/s | 0.868× | 30.1 k tok/s |
| peak memory per GPU | 3.86 GiB | 4.62 GiB | +0.76 GiB; gate 10 GiB: passed | 4.62 GiB |
| params on GPU | 77.48 M | 78.07 M | +0.59 M ($W_e$); the 2²¹ × 768 table (1.61 B) is in host RAM | the same |
| table rows touched per step | — | 547 k of 2,097,152 (26 %) | | 547 k |
| held-out loss after 6 steps | 8.4160 | 8.4281 | not a result; both equal rig `052`'s to four decimals | 8.4281 |

**Where the 1.66 s go** (L8e's logged per-step timers, medians of steps 2–6):

| | rig `055` | rig `052` | change | share of L8e's step now |
|---|---|---|---|---|
| `engram_update_s`: lazy sparse Adam on the touched rows | 1.32 s (four ranks, each its own rows) | 4.05 s (one process) | 0.33× | 10.6 % |
| `engram_scatter_s`: row gradients into the exchange buffers | 0.20 s | 0.92 s | 0.22× | 1.6 % |
| update + scatter | 1.53 s | 4.97 s | 0.31× | 12.2 % |
| remainder: gathers on each rank, host → GPU copies, the injection ($W_e$) | 0.13 s | 1.58 s | 0.08× | 1.0 % |
| total overhead on L5's step | 1.66 s | 6.55 s | 0.25× | 13.2 % |

L5's own step is unchanged between the rigs (10.88 s against 10.87 s), so the two are
comparable. The update fell by 3.0× on four ranks rather than 4×. The remainder fell from
1.58 s to 0.13 s, which is the per-step `torch.save` / `torch.load` of about 2 GB that ADR-087
§1 removed. The held-out loss after six steps is identical to rig `052`'s (8.4281), as the
bit-equality unit test requires.

**Not measured:** the gather has no timer of its own (it is inside the remainder), and peak
host RAM is not logged here; `queue_small_15` samples it once a minute beside `218`/`219`
(ADR-087 §3). `n_thermal` is logged every tenth record and was not sampled in six steps; the
cards were idle and cool, and the two arms ran minutes apart.

## What it means for `218`/`219`

`queue_small_15` runs the pair (`post_queue28/l8e_gate` reads PASS). At 12.54 s a step,
4768 steps take **16.6 h per seed**, 33.2 h for the pair plus about 30 min of evals, against
ADR-087 §8's bound of 18 h per seed at the gate's limit, and 23.1 h per seed at rig `052`'s
rate. I46 stays closed.

## Interpretation

Partitioning the engram table's sparse Adam update across the four DDP ranks, each applying it
to the rows it owns, cut the update from 4.05 s to 1.32 s a step and, with the exchange
buffers replacing a 2 GB save and load, the whole overhead on L5's step from 6.55 s to 1.66 s.
L8e's step is now 1.153× L5's where ADR-071 §4 allows 1.25×, and memory is unchanged at
4.62 GiB per GPU, so the gate that stopped `197` in rig `052` passes without a waiver and the
`small` pair runs. Nothing here bears on whether the table helps the loss; H24 and P16 are
silent in this rig. The remaining 13 % is almost all update and scatter on this host (12
cores, DDR4 at 71 GB/s), a cost of the host placement and not of the read, which ADR-071 puts
at 1.2 MFLOP per token. One seed, six steps.
