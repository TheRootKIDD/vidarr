# 09 — Findings so far (2026-12-23)

Written for Annemette; replaces the 2026-09-13 version, which covered `screen` only. Verdicts follow ADR-013 and each run's as-built ADR, as amended by the audit of 2026-12-23 (ADR-090–097, rig `059`). Full write-ups are in `experiments/<id>/results.md`, decisions in `docs/04`, the per-hypothesis record in `docs/03 §1`.

**In one paragraph.** 121 finished training runs and 59 rig measurements in. **Caveat first (ADR-094 §2, triggered 2026-12-24):** every between-architecture figure below at `small`, `medium` and 8 k was trained at one lr, 6e-4. The `screen` lr check and its bracket (`221`–`231`, one seed each) put each arm's best lr well above it: dense 2.4e-3, layered MoE 1.2e-3, L5 2.4e-3 (4.8e-3 within noise of it). At each arm's best lr, at `screen`, the layered MoE beats dense by 1.42 % (3.93 % at 6e-4), L5 beats dense by 0.64 % (level at 6e-4) and trails the layered MoE by 0.79 % (4.0 % at 6e-4). So the untuned lr overstated the MoE's lead by two thirds and made up most of L5's deficit to it. The `small` re-reads at each arm's best lr (ADR-099, two seeds each, 2026-12-27 to 31) then showed that `screen` had misread them again. At `small` the layered MoE beats dense by 2.42 % (3.74 % at 6e-4), and **the note's design point, one repeated block holding all experts (L5, 8 experts), is 1.46 % *worse* than a plain dense transformer (2.64 % at 6e-4), while costing 5.9 % more FLOPs per token as built**; it trails the layered MoE by 3.98 % (6.62 %). The untuned lr made up 37 % of the MoE's lead over dense and 46 % of L5's deficit to it, but it did not change who is ahead. These three gaps are now the `small` record. Every other between-architecture figure below (the other arms at `small`, `medium`, 8 k) is still at lr 6e-4 and is not quoted as a gap. At 6e-4 every 8-expert recurrent variant was worse than dense, and the best single addition (a 1.61 B-parameter hashed n-gram table in host RAM) only ties it. The recurrent model beats dense only with many more experts (128 experts, +1.24 %, at 2.2× dense's non-embedding parameters), and that win is the MoE's: a layered MoE beats dense by 3.74 %. At matched parameters and FLOPs, at 6e-4, the recurrent model trails the layered MoE by 1.67 % at two seeds (P6 weakened, now suspended), though the layered baseline is coarse (8 experts, top-2) and no lr was tuned. The fine-grained layered baseline was no better than L1 at `screen`. At L5's best lr the matched-parameter recurrent arm (L5-pm) leads the layered MoE by 2.5 % at `screen` (one seed, `238`), but `screen` overstated its standing by about 2 % at 6e-4, so its `small` pair (`queue_small_17`, running) decides P6. Around that result, the parallel block form (P2) is free, final-vector global attention (P7 v2, P15) costs under half a percent at 2 k, and an early source for the global cache and untied per-iteration attention improve the recurrence; selective global reads cost nothing measurable but, as built, save no compute. The learned or adaptive mechanisms mostly do not work: learned depth, multi-token heads trained from scratch, a learned product-key memory. The simulator composes this rig's separately timed parts into its expert-parallel decode within 9–14 %, which is a composition check, not a calibration (ADR-097), so no datacentre-scale result is quotable yet.

## 1. What we are testing, and how

The project takes the 19 points of Bjarke Hammersholt Roune's note "The big-DC MoE LLM design" as hypotheses H1–H19 and switches the model's features on one at a time (the *ablation ladder*, `docs/03 §2`). H20–H26 were added on 2026-11-18 from the Embla 1 follow-ups (`docs/03 §2.1`). Every run is trained and scored the same way, so two adjacent rungs differ only in the feature.

**Training recipe, identical for every run**

| | |
|---|---|
| corpus | FineWeb-Edu `sample/10BT` (ODC-By), tokenised once with the Mistral-7B 32 k tokenizer (ADR-014) |
| held-out set | the first 10 000 documents of shard 000, excluded from training by position; 5606 windows of 2048 tokens. 811 of them (8.46 % of tokens) are exact copies of training documents (FineWeb de-duplicates within a dump only); masked out, no verdict moves (rig `059`), and from the next run on a clean score is reported beside the full one (ADR-095) |
| sizes | `screen` 1.0 B tokens, one seed · `small` 2.5 B tokens, two seeds · `medium` 7 B tokens, one seed |
| batch | 524 288 tokens per step, context 2048 (8192 for the 8 k runs) |
| optimiser | AdamW, β = (0.9, 0.95), weight decay 0.1, grad-clip 1.0; lr 6e-4, 2 % warm-up, cosine to 6e-5, the same for every arm and never tuned through `219`; ADR-094's `screen` check (`221`–`226`) found every arm best above 6e-4 (ADR-094 §2 triggered), and ADR-098's bracket (`227`–`231`) set each arm's best: dense 2.4e-3, layered MoE 1.2e-3, L5 2.4e-3 (4.8e-3 a near-tie) |
| numerics | bf16 autocast; per-iteration activation checkpointing on the recurrent rungs |
| hardware | 4 × RTX 3060 12 GB, DDP with gradient accumulation, NCCL bounced through host memory |
| matched FLOPs | widths are solved by `costmodel/` to ≈ 0.6 GFLOP per training token (ADR-025). **As built they are not equal** (ADR-093): dense L0 costs 0.566 and layered L1 0.573; the recurrent arms 0.600–0.603 (+5.9 % over L0, +4.6–4.8 % over L1), L5e 0.647; L5d/L5h's skeleton attends within its 512-token segment, so they cost 0.574 at 2 k, and at 8 k L5 costs 17.4 % more than them; retrieval (L8b) adds ≈ 0.44 GFLOP forward outside the count. §3 lists each arm's figure |

**Evaluation.** Held-out cross-entropy in nats per token at the end of training, against the matched baseline. The seed spread of one run, from twelve `small` pairs, is σ = 0.0030 nats (±20 %); it was never measured at `screen` or 8 k. A difference is read against $\sigma_\Delta = \sigma\sqrt{1/n_a + 1/n_b}$ (ADR-090): 0.0030 for a pair against a pair, 0.0042 for one seed against one. "Matches" is within 2 $\sigma_\Delta$, a difference counts beyond 4 $\sigma_\Delta$ (0.0119 pair against pair, 0.0168 at one seed); a single seed never supports a "costs at most" clause, and a reading within 0.5 $\sigma_\Delta$ of a line is *indeterminate*. A `screen` result is a direction; a `small` pair is a verdict. The dense reference is $L_{ref}$ = 3.3358 at `screen` and 2.9958 at `small`.

## 2. Verdicts by hypothesis

| H | Claim (short) | Status | Evidence |
|---|---|---|---|
| H2 | parallel attention + FF costs ≤ 1 % | **supported** (quality clause, two seeds) | L2 pair 2.8851 vs L1 pair 2.8839; the 1.7 % gain seen at `screen` is gone at 2.5 B. Latency clause waits on the simulator |
| H3 | FP4 weights cost ≤ 2σ | **weakened at `screen`** on every arm and **at `small` on L0 and L5** | post-training +0.034 / +0.040, late QAT +0.014 / +0.017, QAT from step 0 +0.015 / +0.026 (L0 / L5). At `small` (rig `057`, 96 QAT fine-tune steps from the finished checkpoints against a bf16 control, two seeds): +0.0176 on L0 and +0.0191 on L5, both over ADR-013's 0.0119 line (ADR-091 withdrew a later +0.0178 line); the gap is flat from 96 to 192 steps. Stated for E2M1 in groups of 64 with a bf16 scale, coarser than MXFP4 or NVFP4, at 77–100 M parameters. The 2:4 half is not run |
| H4 | unit-sized experts ($g$ = 1) within 1 % of fine sub-experts | closed at `screen`: silent, leaning supports | splitting each expert in four is +0.0145, 3.4 $\sigma_\Delta$ *worse* (`172`, one seed) |
| H6 | one shared block matches a stack at matched params and FLOPs | **weakened at lr 6e-4 (two seeds); suspended by ADR-094 §2**, against a coarse layered MoE at one untuned lr | L5-pm pair 2.9321, +1.67 % vs the L1 pair, at +4.8 % FLOPs as built in L5-pm's favour; the `screen` lead was a 1 B-token effect (crossing at ≈ 0.58 B). L5-pm is fine-grained (204 experts, top-4), L1 coarse (8, top-2), so granularity and sharing move together; a fine-grained layered baseline L1-fg and an lr check run next (ADR-094); **suspended (ADR-094 §2, 2026-12-25):** L1-fg did not beat L1 at `screen` (`220`, +0.0123, silent), and at lr 1.2e-3 L5 closes 47 % of its `screen` gap to L1, so the 6e-4 reading is not quoted until re-read at each arm's best lr; at the bracketed best lrs (`screen`) L5 trails L1 by 0.79 % (4.0 % at 6e-4), and L5's best lr differs from L1's, so an L5-pm re-read at `small` is owed: `238` at `screen` leads L1 by 2.5 % (one seed), and the `small` pair runs in `queue_small_17` |
| H7 | learned depth saves ≥ 30 % FLOPs at ≤ 1 % loss | closed **silent** at `screen` | no learned-depth arm (four runs) beats a fixed depth of the same mean; fixed $r$ = 4 already costs only +0.72 % |
| H8 | two-layer experts at ≤ 2σ | **weakened** (two seeds) | L7b pair +0.58 % vs the L5 pair; the fabric-bytes half waits on the simulator |
| H12 | two streams | not run (optional; the author suggests leaving it out) | |
| H13 | multi-token heads from scratch reach 70 / 55 / 45 % acceptance without main-loss cost | **weakened**, closed | three variants; best acceptance 41.7 / 23.9 / 15.7 %, main head +2.06 % (L3b pair) |
| H15a | final-vector-only global attention costs ≤ 2 % | **supported at 2 k** (two seeds); silent at 8 k (one seed) | +0.48 % at 2 k; +0.57 % at a trained 8 k against the clean comparator `215` (+0.76 % against `159`, which summed the router aux). L5d also confines the skeleton to its segment, so it changes two things |
| H15b | indexed global cache | not run (L9) | |
| H17 | knowledge memory lowers loss on knowledge-heavy text | **silent** at `small` and `medium` (ADR-092); arm stopped | the pre-registered ARC test was never run; the substitute (Wikipedia leads) passed by 0.0028, inside L5's own seed spread on that split (0.013), and the leads *not* in the table improved more (−0.038) than the knowledge clause (−0.015). Retrieval of frozen sentences (L8b-pv): pair −0.0017 vs L5 overall; −0.054 on covered first sentences, i.e. the model reads the sentence it is handed; at `medium` +0.0026. Retrieval costs ≈ 0.44 GFLOP/token outside the budget. The learned product-key memory never learned its lookup |
| H20 | global cache written from an early iteration costs ≤ 2 % | **supported** (loss clause, two seeds, 2 k); beats its comparator at 8 k (one seed) | L5h pair −0.0130 vs final-vector (4.4σ better). At 8 k `216` − `215` = −0.0301 (7.2 $\sigma_\Delta$). Prefill saving 0.34× is arithmetic |
| H21 | most iterations can read a selected subset of the global cache at ≤ 1 % | **supported** (loss clause, two seeds, 2 k); silent at 8 k (one seed) | L5g pair −0.0002 (non-inferior, not better). At 8 k `217` − `216` = +0.0030 (0.7 $\sigma_\Delta$). The reads saving (0.31×) is arithmetic and not realised as built: sparse iterations mask the cache rather than skip it, and `217` took 28.0 h against `216`'s 26.0 h |
| H22 | no positional encoding on the global range | **silent at `screen`** (ADR-090), closed | +0.0152, 3.6 $\sigma_\Delta$ at one seed (first read as 5.1σ, weakened); the closure stands as a scheduling decision |
| H23 | ReLU² global attention gives ≥ 90 % exact zeros | **not supported at `screen`**, closed | 53.7 % zeros |
| H24 | a hashed n-gram table (engram) beats L5 by > 4σ | **supported at `small`** (two seeds) | pair 2.9901, −0.0846 vs L5 (28.6σ; −0.0840 / −0.0820 on the de-duplicated held-out set), 44 % of the L5–L1 gap, with 1.61 B table parameters (not matched); against dense L0 only a tie (−0.0057, 1.9σ; −0.0032 with near-copies out); lead still shrinking with tokens (`screen`: −0.0772). Step 1.15× L5's with the table in host RAM |
| H25 | attention over iterations closes ≥ 25 % of the L5–L1 gap | **at the line, indeterminate** (two seeds; ADR-090) | L5f beats L5 by 0.0407 (13.7σ) and closes 21.3 % of the gap, 0.0011 (0.37 $\sigma_\Delta$) short of the line; the lead is flat from 1 B tokens. `screen`: −0.0180, 14 % |
| H26 | EQB router balancing | clause 3 supported at `small` (two seeds, 128 experts), with a confound; clause 1 supported, clauses 2 and 3 silent at `screen` | per-step EQB *without* the aux loss is 0.25 % better than the bias controller *with* an aux loss of 0.001 (2.5σ, short of the "beats" line), so the two changes are measured together (ADR-097); it splits the pool by depth; accepted as the default for arms with 128 or more experts only (ADR-089); 8-expert arms keep the bias controller |
| H1, H5, H9–H11, H14, H16, H18 | systems claims | not yet testable | wait on the simulator's calibration (§5) |

## 3. Results at `small` (2.5 B tokens, pair means)

| Rung | What it is | Pair | Held-out | Against | GFLOP/token as built |
|---|---|---|---|---|---|
| L0 | 12 dense blocks | `116`/`117` | **2.9958** | $L_{ref}$ | 0.566 |
| L1 | layered MoE, 8 experts per layer, top-2 | `130`/`119` | 2.8839 | −3.74 % vs L0 | 0.573 |
| L2 | L1 in parallel form | `120`/`121` | 2.8851 | +0.04 % vs L1 | 0.573 |
| L3 / L3b | L2 + three multi-token heads / with a curriculum | `122`/`131`, `156`/`157` | 2.9682 / 2.9447 | +2.88 % / +2.06 % vs L2 | 0.577 |
| L5 | 2 dense blocks, one MoE block × 8 iterations, 2 dense blocks | `132`/`133` | 3.0748 | +2.64 % vs L0 | 0.600 |
| L5-ne128 | L5 with 128 experts, top-4 | `138`/`142` | 2.9587 | +2.60 % vs L1 (68 % of its params) | 0.601 |
| L5-pm | L5 at L1's parameters and FLOPs (204 experts) | `160`/`161` | 2.9321 | **+1.67 % vs L1** | 0.601 |
| L5f | L5 with a learned mix over finished iterations (attention residuals) | `213`/`214` | 3.0341 | −1.32 % vs L5 | 0.600 |
| L8e | L5 + a 1.61 B-parameter hashed 2/3-gram table in host RAM | `218`/`219` | 2.9901 | −2.75 % vs L5, −0.19 % vs L0 | 0.603 |
| L5c | L5 with attention weights untied per iteration | `149`/`150` | 3.0225 | −1.70 % vs L5 | 0.600 |
| L5e | L5 with a second, slower weight set | `154`/`155` | 3.0454 | −0.96 % vs L5 | 0.647 |
| L7b | L5 with two-layer experts | `143`/`144` | 3.0926 | +0.58 % vs L5 | 0.600 |
| L5d | L5 + global attention over final vectors only | `134`/`135`, `205`/`206` | 3.0896 / 3.0885 | +0.48 % vs L5 | 0.574 |
| L5h | L5d with the global cache written at iteration 1 | `207`/`208` | 3.0755 | −0.0130 vs L5d, +0.0007 vs L5 | 0.574 |
| L5g | L5d reading the full cache at 2 of 8 iterations | `209`/`210` | 3.0883 | −0.0002 vs L5d | 0.541 on paper, 0.579 computed (sparse reads mask, not skip) |
| L8b | L5 + sentence retrieval every 16 tokens | `176`/`177` | 3.0870 | +0.0122 vs L5 | 0.594 + 0.443 retrieval outside the count |
| L8b-pv | L8b with its maps computed once per boundary (wider experts) | `178`/`179` | 3.0730 | −0.0017 vs L5 | 0.593 + 0.443 retrieval outside the count |

At `medium` (7 B tokens, $d$ = 1024, $r$ = 16, one seed): L5 2.7250 (`180`), L8b-pv 2.7276 (`181`).

## 4. `screen`-only results worth knowing

- **Depth.** Fixed $r$ = 2 / 4 / 6 / 8 on L5d gives 3.3820 / 3.3601 / 3.3492 / 3.3443. Past 8 only L5 was measured: $r$ = 12 (`115`, +29 % FLOPs, not matched) is +0.0042 against $r$ = 8 (`110`), no gain. Four learned-depth runs all land on or above it, and masked adaptive depth costs 21 % wall-clock at equal depth.
- **What untying buys.** A parameter-matched control shows about half of L5c's gain is the untied attention itself. L5e's gain is its second weight set, not its extra compute (an $r$ = 9 control gains nothing).
- **Where L5h's gain comes from.** Untied projections on the final vector gain nothing; the early source does. Bridge iteration 1 and 2 are equal, 4 is worse.
- **Selective reads.** Dropping the second full read costs ≈ 0.006; local-only iterations 5–8 cost nothing measurable.
- **Routing.** The bias controller (which runs beside an aux loss of 0.001, so it is not aux-loss-free here) balances every configuration without retuning. With 128 or more experts the shared router partitions experts by depth; with 8 it does not.
- **Memory.** The product-key memory fails because one sentence per cell caps a perfect query at 17–23 % retrieval. At `medium` the model reads an unknowable fact almost as much as at `small`; what shrinks is the related-content gain.
- **FP4.** Late QAT (the last 2 % of steps) recovers 59 % of the rounding cost on both L0 and L5 and is as good as or better than QAT from step 0.

## 5. Systems side

`sim/` milestone 1 (fixed-depth decode) is built. Point (a), the rig's own expert-parallel decode of the trained L5, matches at every load once per-job software overheads are measured scenario inputs (throughput 1.09–1.14×, iteration p50 0.88–0.96×; `038`). Those overheads were timed on the same harness, checkpoint and load range that they repaired, and without them the simulator is 2.5–10× off, so (a) is a *composition check*, not a calibration (ADR-097): a held-out configuration (e.g. `138` or `180`), predicted before it is measured, is owed. Point (b), SGLang's published DeepSeek-V3 decode, is 1.09× at the stated inputs but flips with two unpublished ones (NIC speed, residual routing imbalance; I39). Until both are settled no S-result is quoted, so H1, H5, H9–H11, H14 and H16 have no evidence either way.

## 6. What the results say about the note

- **P2, parallel attention and FF:** free in quality. The latency half is the simulator's.
- **P6, one repeated layer:** the claim as written is weakened. At the note's design point (8 experts) the recurrent model is 2.64 % *worse* than dense at 5.9 % more FLOPs. With 128 experts it beats dense by 1.24 %, at 2.2× dense's non-embedding parameters, which is the MoE's gain (layered MoE: −3.74 %), not the recurrence's. At the same parameters and FLOPs it trails a layered MoE by 1.67 %, and the gap grows with tokens. Untying attention across iterations recovers part of it, which points at weight sharing in attention as part of the cost. The layered comparator is coarse and the lr was untuned; ADR-094's lr check has since suspended this reading (ADR-094 §2); at each arm's bracketed best lr at `screen`, L5 beats dense by 0.64 % and trails the layered MoE by 0.79 % At `small`, at each arm's best lr (ADR-099), L5 is 1.46 % worse than dense and 3.98 % behind the layered MoE; the matched-parameter pair runs in `queue_small_17`.
- **P7, variable depth:** nothing gained from learning the depth here; a shallower fixed depth is the cheap trade.
- **P7 v2 / P15, final-vector global attention:** holds at 2 k (two seeds); at a trained 8 k the cost stays inside the allowance at one seed. Writing the cache from the first iteration improves on it (and permits early-exit prefill). Reading all of it only every fourth iteration costs nothing measurable, but as built it saves no compute.
- **P8, two-layer experts:** a small, resolved cost (+0.58 %).
- **P13, multi-token prediction from the start:** fails in every variant tried.
- **P17, knowledge retrieval:** silent. Retrieval of frozen text helps the sentence it retrieves, not knowledge-heavy text beyond a control, and nothing remains at `medium`. A large hashed n-gram table in host memory (P16's placement) is the largest single gain over L5 measured (two seeds), and it only ties dense.
- **P3, FP4:** costs 0.034–0.040 nats after training and 0.014–0.026 with QAT at `screen`, and 0.018–0.019 after a QAT fine-tune at `small`; over the 2σ allowance every way it was trained (E2M1, groups of 64).
- **P4, uniform expert width:** splitting experts finer inside the recurrent block loses.

## 7. What the rig taught us

Thermal throttling invalidated the first throughput table (I21–I23); after the cooling rebuild all four cards hold full clock indefinitely, and every run accounts for its wall-clock to within 0.2 %. DDP over host-bounced NCCL is not bit-reproducible, which is why verdicts wait for two seeds. A seed fixes the data stream, shared across arms, so comparisons are paired. CPU-side probes cost a running DDP job 3–12 %, so probes run on idle GPUs.

## 8. Next (2026-12-23)

Running: `queue_small_17` (since 2026-12-31: the L5-pm pair at L5's best lr, the P6 re-read). Since the last update: the three 8 k runs (`215`–`217`; H20's cache beats its comparator at 8 k, H21's schedule is silent there), the L8e pair (`218`/`219`, H24's first clause supported), the FP4 fine-tune (rig `057`, H3 weakened on both bases), and an audit of the whole record at the user's request (rig `059`, ADR-090–097). The audit found no leak and no arithmetic error. It re-graded H17, H22, H15a at 8 k and H21 at 8 k to silent, H25 to indeterminate and L0's FP4 reading to weakened, corrected the FLOPs matching and the summaries' framing, and found the held-out overlap with training (no verdict moves). Since then (2026-12-23 to 26), ADR-094's runs: L1-fg is silent against L1 at `screen` (`220`), and the lr check (`221`–`226`) triggered ADR-094 §2; ADR-098's bracket (`227`–`231`) then found each arm's best lr (see the caveat at the top). Then (ADR-099, 2026-12-27 to 31) the `small` pairs at each arm's best lr (`232`–`237`) and L5-pm at `screen` (`238`); see the caveat at the top. Open with the user: I52, I53, I55. After that: the simulator's held-out calibration point, the remaining ladder rungs (L9, L10a, L11, L4), and the findings brainstorm before any further `medium` run (I28, I49, I51). `docs/10` is the handoff.
