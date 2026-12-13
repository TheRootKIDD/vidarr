# 09 — Findings so far (2026-12-03)

Written for Annemette; replaces the 2026-09-13 version, which covered `screen` only. Verdicts follow ADR-013 and each run's as-built ADR. Full write-ups are in `experiments/<id>/results.md`, decisions in `docs/04`, the per-hypothesis record in `docs/03 §1`.

**In one paragraph.** 93 finished training runs and 53 rig measurements in. The note's central model claim, one repeated layer holding all experts in place of a stack (P6), does not hold at our scale: at matched parameters and FLOPs the recurrent model trails the layered MoE by 1.67 % at two seeds. Around that result, the parallel block form (P2) is free, final-vector global attention (P7 v2, P15) costs under half a percent, and three cheap changes to the recurrence work (an early source for the global cache, selective global reads, untied per-iteration attention). The learned or adaptive mechanisms mostly do not: learned depth, multi-token heads trained from scratch, a learned product-key memory. The simulator reproduces this rig's expert-parallel decode within 9–14 %; its second calibration point is inconclusive, so no datacentre-scale result is quotable yet.

## 1. What we are testing, and how

The project takes the 19 points of Bjarke Hammersholt Roune's note "The big-DC MoE LLM design" as hypotheses H1–H19 and switches the model's features on one at a time (the *ablation ladder*, `docs/03 §2`). H20–H26 were added on 2026-11-18 from the Embla 1 follow-ups (`docs/03 §2.1`). Every run is trained and scored the same way, so two adjacent rungs differ only in the feature.

**Training recipe, identical for every run**

| | |
|---|---|
| corpus | FineWeb-Edu `sample/10BT` (ODC-By), tokenised once with the Mistral-7B 32 k tokenizer (ADR-014) |
| held-out set | the first 10 000 documents of shard 000, never trained on; 5606 windows of 2048 tokens |
| sizes | `screen` 1.0 B tokens, one seed · `small` 2.5 B tokens, two seeds · `medium` 7 B tokens, one seed |
| batch | 524 288 tokens per step, context 2048 (8192 for the 8 k runs) |
| optimiser | AdamW, β = (0.9, 0.95), weight decay 0.1, grad-clip 1.0; lr 6e-4, 2 % warm-up, cosine to 6e-5 |
| numerics | bf16 autocast; per-iteration activation checkpointing on the recurrent rungs |
| hardware | 4 × RTX 3060 12 GB, DDP with gradient accumulation, NCCL bounced through host memory |
| matched FLOPs | every rung costs ≈ 0.6 GFLOP per training token, as the 12-layer dense baseline; widths are solved by `costmodel/` (ADR-025) |

**Evaluation.** Held-out cross-entropy in nats per token at the end of training, against the matched baseline. The seed spread pooled over twelve `small` pairs is σ = 0.0030 nats; "matches" is within 2σ (0.0059), a difference counts beyond 4σ (0.0119). A `screen` result is a direction; a `small` pair is a verdict. The dense reference is $L_{ref}$ = 3.3358 at `screen` and 2.9958 at `small`.

## 2. Verdicts by hypothesis

| H | Claim (short) | Status | Evidence |
|---|---|---|---|
| H2 | parallel attention + FF costs ≤ 1 % | **supported** (quality clause, two seeds) | L2 pair 2.8851 vs L1 pair 2.8839; the 1.7 % gain seen at `screen` is gone at 2.5 B. Latency clause waits on the simulator |
| H3 | FP4 weights cost ≤ 2σ | **weakened at `screen`** on every arm; **weakened at `small` on L5**, no verdict on L0 | post-training +0.034 / +0.040, late QAT +0.014 / +0.017, QAT from step 0 +0.015 / +0.026 (L0 / L5). At `small` (rig `057`, 96 QAT fine-tune steps from the finished checkpoints against a bf16 control, two seeds): +0.019 on L5 (over the +0.0178 line) and +0.018 on L0 (0.0002 under it, so no verdict; I54); the gap is flat from 96 to 192 steps. The 2:4 half is not run |
| H4 | unit-sized experts ($g$ = 1) within 1 % of fine sub-experts | closed at `screen`: silent, leaning supports | splitting each expert in four is 4.8σ *worse* (`172`) |
| H6 | one shared block matches a stack at matched params and FLOPs | **weakened** (two seeds) | L5-pm pair 2.9321, +1.67 % vs the L1 pair; the `screen` lead was a 1 B-token effect (crossing at ≈ 0.58 B) |
| H7 | learned depth saves ≥ 30 % FLOPs at ≤ 1 % loss | closed **silent** at `screen` | no learned-depth arm (four runs) beats a fixed depth of the same mean; fixed $r$ = 4 already costs only +0.72 % |
| H8 | two-layer experts at ≤ 2σ | **weakened** (two seeds) | L7b pair +0.58 % vs the L5 pair; the fabric-bytes half waits on the simulator |
| H12 | two streams | not run (optional; the author suggests leaving it out) | |
| H13 | multi-token heads from scratch reach 70 / 55 / 45 % acceptance without main-loss cost | **weakened**, closed | three variants; best acceptance 41.7 / 23.9 / 15.7 %, main head +2.06 % (L3b pair) |
| H15a | final-vector-only global attention costs ≤ 2 % | **supported** | +0.48 % at 2 k (two seeds); +0.76 % at a trained 8 k (one seed) |
| H15b | indexed global cache | not run (L9) | |
| H17 | knowledge memory lowers loss on knowledge-heavy text | **supported at `small`**, silent at `medium`; arm stopped | retrieval of frozen sentences (L8b-pv) pair −0.0017 vs L5 overall, −0.054 on covered first sentences; at `medium` +0.0026 overall. The learned product-key memory never learned its lookup |
| H20 | global cache written from an early iteration costs ≤ 2 % | **supported** (loss clause, two seeds, 2 k) | L5h pair −0.0130 vs final-vector (4.4σ better). 8 k run queued; prefill saving 0.34× is arithmetic |
| H21 | most iterations can read a selected subset of the global cache at ≤ 1 % | **supported** (loss clause, two seeds, 2 k) | L5g pair −0.0002. 8 k run queued; reads 0.31× is arithmetic |
| H22 | no positional encoding on the global range | **weakened at `screen`**, closed | +0.0152 (5.1σ) |
| H23 | ReLU² global attention gives ≥ 90 % exact zeros | **not supported at `screen`**, closed | 53.7 % zeros |
| H24 | a hashed n-gram table (engram) beats L5 by > 4σ | **supported at `small`** (two seeds) | pair 2.9901, −0.0846 vs L5 (28.6σ), 44 % of the L5–L1 gap, with 1.61 B table parameters (not matched); lead still shrinking with tokens (`screen`: −0.0772). Step 1.15× L5's with the table in host RAM |
| H25 | attention over iterations closes ≥ 25 % of the L5–L1 gap | **weakened at `small`** (two seeds, narrowly) | L5f beats L5 by 0.0407 (13.7σ) but closes 21.3 % of the gap; the lead is flat from 1 B tokens. `screen`: −0.0180, 14 % |
| H26 | EQB router balancing | clause 3 supported at `small` (two seeds, 128 experts); clauses 1 and 2 read at `screen` only | per-step EQB is 0.25 % better than the bias controller with no aux loss (2.5σ, short of the "beats" line) and splits the pool by depth; accepted as the default for arms with 128 or more experts only (ADR-089); 8-expert arms keep the bias controller |
| H1, H5, H9–H11, H14, H16, H18 | systems claims | not yet testable | wait on the simulator's calibration (§5) |

## 3. Results at `small` (2.5 B tokens, pair means)

| Rung | What it is | Pair | Held-out | Against |
|---|---|---|---|---|
| L0 | 12 dense blocks | `116`/`117` | **2.9958** | $L_{ref}$ |
| L1 | layered MoE, 8 experts per layer, top-2 | `130`/`119` | 2.8839 | −3.74 % vs L0 |
| L2 | L1 in parallel form | `120`/`121` | 2.8851 | +0.04 % vs L1 |
| L3 / L3b | L2 + three multi-token heads / with a curriculum | `122`/`131`, `156`/`157` | 2.9682 / 2.9447 | +2.88 % / +2.06 % vs L2 |
| L5 | 2 dense blocks, one MoE block × 8 iterations, 2 dense blocks | `132`/`133` | 3.0748 | +2.64 % vs L0 |
| L5-ne128 | L5 with 128 experts, top-4 | `138`/`142` | 2.9587 | +2.60 % vs L1 (68 % of its params) |
| L5-pm | L5 at L1's parameters and FLOPs (204 experts) | `160`/`161` | 2.9321 | **+1.67 % vs L1** |
| L5c | L5 with attention weights untied per iteration | `149`/`150` | 3.0225 | −1.70 % vs L5 |
| L5e | L5 with a second, slower weight set | `154`/`155` | 3.0454 | −0.96 % vs L5 |
| L7b | L5 with two-layer experts | `143`/`144` | 3.0926 | +0.58 % vs L5 |
| L5d | L5 + global attention over final vectors only | `134`/`135`, `205`/`206` | 3.0896 / 3.0885 | +0.48 % vs L5 |
| L5h | L5d with the global cache written at iteration 1 | `207`/`208` | 3.0755 | −0.0130 vs L5d, +0.0007 vs L5 |
| L5g | L5d reading the full cache at 2 of 8 iterations | `209`/`210` | 3.0883 | −0.0002 vs L5d |
| L8b | L5 + sentence retrieval every 16 tokens | `176`/`177` | 3.0870 | +0.0122 vs L5 |
| L8b-pv | L8b with its maps computed once per boundary (wider experts) | `178`/`179` | 3.0730 | −0.0017 vs L5 |

At `medium` (7 B tokens, $d$ = 1024, $r$ = 16, one seed): L5 2.7250 (`180`), L8b-pv 2.7276 (`181`).

## 4. `screen`-only results worth knowing

- **Depth.** Fixed $r$ = 2 / 4 / 6 / 8 on L5d gives 3.3820 / 3.3601 / 3.3492 / 3.3443; the curve is flat past 8. Four learned-depth runs all land on or above it, and masked adaptive depth costs 21 % wall-clock at equal depth.
- **What untying buys.** A parameter-matched control shows about half of L5c's gain is the untied attention itself. L5e's gain is its second weight set, not its extra compute (an $r$ = 9 control gains nothing).
- **Where L5h's gain comes from.** Untied projections on the final vector gain nothing; the early source does. Bridge iteration 1 and 2 are equal, 4 is worse.
- **Selective reads.** Dropping the second full read costs ≈ 0.006; local-only iterations 5–8 cost nothing measurable.
- **Routing.** The aux-loss-free bias controller balances every configuration without retuning. With 128 or more experts the shared router partitions experts by depth; with 8 it does not.
- **Memory.** The product-key memory fails because one sentence per cell caps a perfect query at 17–23 % retrieval. At `medium` the model reads an unknowable fact almost as much as at `small`; what shrinks is the related-content gain.
- **FP4.** Late QAT (the last 2 % of steps) recovers 59 % of the rounding cost on both L0 and L5 and is as good as or better than QAT from step 0.

## 5. Systems side

`sim/` milestone 1 (fixed-depth decode) is built. Calibration point (a), the rig's own expert-parallel decode of the trained L5, passes at every load once per-job software overheads are measured scenario inputs (throughput 1.09–1.14×, iteration p50 0.88–0.96×; `038`). Point (b), SGLang's published DeepSeek-V3 decode, is 1.09× at the stated inputs but flips with two unpublished ones (NIC speed, residual routing imbalance; I39). Until (b) is settled no S-result is quoted, so H1, H5, H9–H11, H14 and H16 have no evidence either way.

## 6. What the results say about the note

- **P2, parallel attention and FF:** free in quality. The latency half is the simulator's.
- **P6, one repeated layer:** the claim as written is weakened. The recurrent model beats dense (L5-ne128 by 1.24 %) but trails a layered MoE of the same parameters and FLOPs by 1.67 %, and the gap grows with tokens. Untying attention across iterations recovers part of it, which points at weight sharing in attention as part of the cost.
- **P7, variable depth:** nothing gained from learning the depth here; a shallower fixed depth is the cheap trade.
- **P7 v2 / P15, final-vector global attention:** holds at 2 k and at a trained 8 k. Two refinements improve on it: writing the cache from the first iteration (which also permits early-exit prefill) and reading all of it only every fourth iteration.
- **P8, two-layer experts:** a small, resolved cost (+0.58 %).
- **P13, multi-token prediction from the start:** fails in every variant tried.
- **P17, knowledge retrieval:** works as retrieval of frozen text at `small`; the gain is small and fades at `medium`. A large hashed n-gram table in host memory (P16's placement) is the largest single gain measured, at one seed.
- **P3, FP4:** costs about 0.015 nats at `screen` however it is trained.
- **P4, uniform expert width:** splitting experts finer inside the recurrent block loses.

## 7. What the rig taught us

Thermal throttling invalidated the first throughput table (I21–I23); after the cooling rebuild all four cards hold full clock indefinitely, and every run accounts for its wall-clock to within 0.1 %. DDP over host-bounced NCCL is not bit-reproducible, which is why verdicts wait for two seeds. CPU-side probes cost a running DDP job 3–12 %, so probes run on idle GPUs.

## 8. Next (2026-12-13)

Nothing is running; every queued run is written up. Since the last update: the three 8 k runs (`215` 3.3549, the comparator; `216`, the bridged cache, 3.3248, 0.90 % below it, so H20's loss clause holds at 8 k at one seed; `217`, the same arm with full global attention at two of eight iterations, 3.3278, 0.09 % above `216`, so H21's loss clause holds at 8 k too); the L8e pair (`218`/`219`: 2.9901, 2.75 % below the L5 pair, H24's first clause supported at two seeds, with 1.61 B unmatched table parameters and a lead that is still shrinking); and the FP4 fine-tune of the finished `small` checkpoints (rig `057`: +0.0191 on L5, weakened; +0.0176 on L0, no verdict). Three decisions are with the user (I52, I53, I54). After that the open choices are the simulator's second calibration point, the remaining ladder rungs (L9, L10a, L11, L4), and the findings brainstorm before any further `medium` run (I28, I49, I51). `docs/10` is the handoff.
