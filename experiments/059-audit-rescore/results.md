# 059-audit-rescore — audit probes on the finished checkpoints: every arm causal; L8b retrieval batch-dependent (3 % of boundaries, 1e-5 nats); **8.46 % of held-out tokens are exact duplicates of training documents**, and no verdict moves when they are removed

No training. Run on 2026-12-23 with the GPUs otherwise idle, code at `fce4215`. The scripts are in `scripts/` here; the commands and arms are in `config.yaml`. Wall-clock: about 6 min for the causal probes on four GPUs, 37 min for the de-duplicated re-score (16 runs on four GPUs), and about 5 min of CPU for the duplicate scan.

**Bears on:** no hypothesis directly (*silent on all*). It checks three instruments under every Tier-A verdict: the models' causality, the evaluation's batch independence, and the train/held-out split. ADR-090 to ADR-096 and I56 to I60 in `docs/04` are what follows. They come from the same audit, most of which was a reading of the record rather than a measurement.

## 1. Causality and batch independence

Hidden states of held-out window 0 are compared with the same window after every token from position $p$ on is replaced by a random id. Four cut points are used, including a segment boundary and an off-boundary position. Inference is fp32 in eval mode, with seed 0 of each arm.

| run | T | max \|Δh\| before the cut | same input twice | alone vs batched |
|---|---|---|---|---|
| `116` L0 | 2048 | 0 | 0 | 1.6e-4 |
| `130` L1 | 2048 | 3.4e-5 | 0 | 6.9e-5 |
| `132` L5 | 2048 | 2.5e-5 | 0 | 2.3e-5 |
| `160` L5-pm | 2048 | 2.7e-5 | 0 | 3.8e-5 |
| `205` L5d-segmean | 2048 | 1.0e-5 | 0 | 3.4e-5 |
| `207` L5h | 2048 | 7.6e-6 | 0 | 3.1e-5 |
| `209` L5g | 2048 | 9.5e-6 | 0 | 3.1e-5 |
| `211` EQB per step, $N_e$ 128 | 2048 | 3.8e-5 | 0 | 5.3e-5 |
| `213` L5f | 2048 | 5.7e-6 | 0 | 7.6e-6 |
| `218` L8e | 2048 | 3.1e-5 | 0 | 4.6e-5 |
| `217` L5h `[F,S,S,S]×2`, 8 k | 8192 | 4.5e-6 | 0 | 5.1e-3 |
| **`178` L8b-pv** | 2048 | **0.30** (first changed position 816; nothing changes with the cut at 519) | 0 | **0.30** |

The hidden states are of order 1–3 in mean absolute value. Eleven arms are causal and batch-independent to fp32 kernel noise. The audit's code reading (a separate perturbation test on randomly initialised models of 23 presets, with the zero-initialised branches set non-zero) found no leak either.

**`178` is not a look-ahead.**
- `boundary_queries` (`model/memory.py:103-126`) takes only tokens before each boundary.
- The dependence comes from the encoder. `BgeTeacher.encode_texts` (`scripts/train/teacher.py:103-115`) pads every boundary query in the forward pass to the longest one and runs BGE under fp16 autocast. A different padding length gives slightly different query vectors, and that flips near-ties in `exact_topk`. Changing tokens after the cut, or adding a second window to the batch, changes the padding.
- Measured on 64 held-out windows (`l8b_batch_flip.json`): **249 of 8192 boundaries (3.0 %)** get different neighbours in batches of 8 than one window at a time. The held-out loss moves by **−1.0e-5 nats**.
- So L8b's numbers depend on the eval batch at the fifth decimal. That breaks bit-reproducibility and no reported figure.

## 2. Held-out documents that are also training documents

`val.bin` is the first 10 000 documents of shard 000. They are excluded from training by position (`scripts/data/tokenize_fineweb.py:166-174`). FineWeb de-duplicates within each crawl dump, not across dumps, so copies elsewhere in `sample/10BT` stay in the training shards.

| | documents | tokens | share of held-out tokens |
|---|---|---|---|
| exact full-document copy in the training shards | 811 | 971,161 | **8.46 %** |
| first 64 tokens equal a training document's first 64 | 1132 | 1,576,519 | 13.73 % (includes the 811) |

The indices are in `dup_docs.json`. Training draws windows uniformly with replacement over about 11.0 B tokens, so a run touches a given duplicate with probability ≈ 1 − exp(−tokens / 11.0 B): ≈ 9 % at `screen`, 20 % at `small` and 47 % at `medium`. The pipeline audit estimated these figures; they were not measured here.

### Re-score with the duplicates masked out (full held-out set, 5606 × 2048, bf16)

| run | reported | all (re-score) | without exact dups | without first-64 matches | exact dups only | dups − clean |
|---|---|---|---|---|---|---|
| `116` L0 s0 | 2.9971 | 2.9971 | 2.9909 | 2.9983 | 3.0635 | +0.0726 |
| `117` L0 s1 | 2.9945 | 2.9945 | 2.9884 | 2.9956 | 3.0599 | +0.0715 |
| `130` L1 s0 | 2.8808 | 2.8808 | 2.8752 | 2.8835 | 2.9416 | +0.0664 |
| `119` L1 s1 | 2.8869 | 2.8869 | 2.8811 | 2.8892 | 2.9492 | +0.0681 |
| `132` L5 s0 | 3.0778 | 3.0778 | 3.0716 | 3.0787 | 3.1443 | +0.0727 |
| `133` L5 s1 | 3.0717 | 3.0717 | 3.0657 | 3.0728 | 3.1373 | +0.0716 |
| `160` L5-pm s0 | 2.9349 | 2.9349 | 2.9292 | 2.9374 | 2.9963 | +0.0670 |
| `161` L5-pm s1 | 2.9292 | 2.9292 | 2.9236 | 2.9315 | 2.9905 | +0.0669 |
| `138` L5-ne128 s0 | 2.9588 | 2.9588 | 2.9528 | 2.9606 | 3.0234 | +0.0705 |
| `142` L5-ne128 s1 | 2.9586 | 2.9587 | 2.9528 | 2.9604 | 3.0222 | +0.0694 |
| `213` L5f s0 | 3.0353 | 3.0353 | 3.0290 | 3.0362 | 3.1029 | +0.0739 |
| `214` L5f s1 | 3.0329 | 3.0329 | 3.0267 | 3.0339 | 3.0997 | +0.0730 |
| `218` L8e s0 | 2.9889 | 2.9889 | 2.9835 | 2.9927 | 3.0473 | +0.0639 |
| `219` L8e s1 | 2.9914 | 2.9914 | 2.9859 | 2.9949 | 3.0507 | +0.0648 |
| `180` L5 `medium` | 2.7250 | 2.7250 | 2.7193 | 2.7289 | 2.7868 | +0.0675 |
| `181` L8b-pv `medium` | 2.7276 | 2.7276 | 2.7220 | 2.7313 | 2.7882 | +0.0662 |

The re-score reproduces every reported `final.val_loss` within 1e-4 (most within 1e-5), so the harness is the trainer's.

### The verdict-bearing differences (pair means)

| comparison | all | without exact dups | without first-64 matches |
|---|---|---|---|
| L8e − L5 (H24) | −0.0846 | −0.0840 | −0.0820 |
| L5-pm − L1 (H6) | +0.0482 (+1.67 %) | +0.0482 (+1.68 %) | +0.0481 |
| L5-ne128 − L1 | +0.0749 | +0.0746 | +0.0742 |
| L5f − L5 (H25) | −0.0407; 21.3 % of the L5–L1 gap | −0.0408; 21.4 % | −0.0407 |
| L5 − L0 | +0.0790 | +0.0790 | +0.0788 |
| L1 − L0 | −0.1119 | −0.1115 | −0.1106 |
| **L8e − L0** | **−0.0057** | −0.0050 | **−0.0032** |
| `181` − `180` (`medium`, H17) | +0.0026 | +0.0027 | +0.0025 |

## Interpretation

The trained models are causal, and their held-out numbers do not depend on the eval batch beyond the fifth decimal. Removing the duplicated documents moves no verdict-bearing difference by more than 0.0026 nats, and no verdict changes. So the overlap is a defect of the split, not of any result read so far.

**The duplicates are harder, not memorised.** Every arm scores them 0.064–0.074 nats *worse* than the clean documents, which points to the kind of text that gets copied across crawls rather than to recall.

**L8e is the exception in degree.**
- It has the smallest dups − clean gap of the 16 runs (+0.064, against +0.072 for L0 and L5).
- Its margin over dense L0 shrinks from −0.0057 to −0.0032 once near-copies are removed. That is 1.1σ by ADR-090's noise model; the pair-mean difference has SD σ.
- So an eighth (exact copies) to two-fifths (near-copies too) of the little L8e gains over dense comes from text the training stream repeats. That fits a hashed n-gram table, which can store literal continuations.
- Its −0.0846 against L5 (H24) moves by 0.0026 at most.

**Consequences, proposed in `docs/04`:**
- From the next run on, the clean subset (the 811 documents masked) is scored beside the full number (ADR-095). The full number stays the record, for comparability with `100`–`219`.
- L8b's encoder batching is listed in ADR-096 with the other latent defects.
- None of this changes a verdict. The audit's re-gradings (ADR-090 to ADR-093) come from the noise model, the thresholds and the FLOPs accounting, not from these measurements.
