# 206-l5d-segmean-small-s1 — L5d with `segment_aux: mean` at `small`, seed 1 (ADR-077 §1): 3.0864 nats → **the comparator pair `205`/`206` = 3.0885**, **−0.0010 vs the old pair `134`/`135`** (0.4σ): I33's confound is not measurable at `small`; +0.0138 vs the L5 pair (+0.45 %), as the old pair's +0.0148; no hypothesis verdict changes

`python -m scripts.train.train --rung L5d --id 206-l5d-segmean-small-s1 --tokens 2.5e+09 --micro-batch 4 --seed 1` · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens (16 × 4 × 2048 × 4) · config in `config.yaml` (`162`'s config at 2.5 B tokens), per-step log in `log.jsonl`. Code at the `queue_small_13` gate commit `d277bdc`. Run 2026-11-28 02:51 – 23:41.

**Bears on:** no hypothesis by itself. With `205` it completes the comparator pair of
**ADR-077 §1**, which the L5h pair `207`/`208` (H20, ADR-077 §3) and the L5g pair `209`/`210`
(H21, ADR-078 §3) are read against, and it gives **I33's size at `small`** (ADR-038: the
router's auxiliary loss averaged over segments in place of summed). **H15a: silent** — the old
pair's *supported* is not rewritten (ADR-077 §1), and the new pair's cost against L5 is the
same within noise.

## The pair

| | seed 0 | seed 1 | pair mean |
|---|---|---|---|
| L5d-segmean `205` / `206` | 3.0906 | 3.0864 | **3.0885** |
| L5d, summed aux `134` / `135` | 3.0896 | 3.0896 | 3.0896 |
| L5 `132` / `133` | 3.0778 | 3.0717 | 3.0748 |

| | Δ | in σ |
|---|---|---|
| `206` − `135` (same seed, summed aux) | −0.0032 | 1.1 |
| `205` − `134` (same seed, summed aux) | +0.0011 | 0.4 |
| **pair − `134`/`135` — I33's size at `small`** | **−0.0010** | 0.4 |
| `206` − `133` (L5, same seed) | +0.0147 | 5.0 |
| pair − L5 pair `132`/`133` | +0.0138 (+0.45 %) | 4.6 |

σ = 0.0030 (2σ 0.0059, 4σ 0.0119; twelve `small` pairs), σ multiples on the unrounded 0.00296.
The two seeds of the new pair differ by 0.0043 (the old pair's by 0.0000, the L5 pair's by
0.0061); a difference of two seeds has a standard deviation of σ√2 = 0.0042.

At `screen` the same change was −0.0034 (`162` − `111`, 1.1σ). At `small` it is +0.0011 and
−0.0032 on the two seeds and −0.0010 on pair means: inside 2σ everywhere.

**From here on, 3.0885 is the comparator** for L5d-family `small` pairs: ADR-077 §3 reads
Δ(`207`/`208` − 3.0885) (H20: supported ≤ +0.0540, weakened > +0.0658; "beats L5d" < −0.0119),
ADR-078 §3 reads Δ(`209`/`210` − 3.0885) (H21: supported ≤ +0.0241, weakened > +0.0359).

## Numbers

| | |
|---|---|
| params | 77.48 M total, 52.90 M non-embedding (as `135`) |
| tokens | 2.500 B in 4768 steps |
| final val loss (full held-out, 5606 windows) | **3.0864** nats |
| final train loss (last step, main head) | 3.0719 |
| throughput (median step) | 33,659 tokens/s aggregate |
| peak memory per GPU | 3.89 GiB |
| wall-clock (this session) | 20.84 h (`135`: 20.71 h) |
| seed | 1 |
| $r$ | fixed 8 |
| routing at the end | entropy 0.9998 of $\ln 8$, 8.00 effective experts, 0 dead |

**Curve** (976-window evals; last row full held-out).

| step | `133` (L5) | `135` (L5d, summed) | `206` | `206` − `135` |
|---|---|---|---|---|
| 500 | 3.8977 | 3.9013 | 3.8880 | −0.0133 |
| 1000 | 3.4923 | 3.5031 | 3.5034 | +0.0003 |
| 1500 | 3.3462 | 3.3601 | 3.3595 | −0.0006 |
| 2000 | 3.2565 | 3.2734 | 3.2727 | −0.0007 |
| 2500 | 3.1948 | 3.2120 | 3.2116 | −0.0004 |
| 3000 | 3.1485 | 3.1671 | 3.1647 | −0.0024 |
| 3500 | 3.1136 | 3.1319 | 3.1299 | −0.0020 |
| 4000 | 3.0884 | 3.1069 | 3.1044 | −0.0025 |
| 4500 | 3.0720 | 3.0910 | 3.0884 | −0.0026 |
| 4768 (full) | 3.0717 | 3.0896 | 3.0864 | −0.0032 |

**Train loss** (main head, same seed and data order, step-matched means): `206` − `135` =
+0.0001 over steps 1000–2000, −0.0016 over 2000–3000, −0.0026 over 3000–4000, −0.0030 over
4000–4768. Against L5 `133`: +0.015 to +0.016 from step 1000 on.

## Run health

| | |
|---|---|
| wall-clock | 20.84 h; summed `step_s` 20.646 h + evals 0.175 h + checkpoints 0.010 h → **0.05 % unaccounted** |
| throughput | 33.7 k tok/s median, flat (first and last 300 steps agree to 0.02 %) |
| thermal | **0 of 476 records with `n_thermal` > 0**, max 73 °C, min clock 1905 MHz |

## Limits

Two seeds. The 0.0010 between the pairs is a sixth of what two seeds can resolve (2σ), so
"not measurable" means |I33's effect| is below about 0.006 at `small`, not that it is zero;
the per-seed differences have opposite signs. The 8 k-context side of I33 (a 16× sum) is not
touched by this pair.

## Interpretation

Seed 1 of the L5d-segmean comparator ends at 3.0864 nats, 0.0032 below `135`, and the pair
`205`/`206` at 3.0885, 0.0010 below the pair `134`/`135` that was trained with the router's
auxiliary loss summed over segments. That is 0.4σ, with per-seed differences of +0.0011 and
−0.0032, so I33's confound is not measurable at `small`, as it was not at `screen` (−0.0034,
1.1σ), and no L5d verdict read against the old pair moves. Against the L5 pair the
segment-recurrent form costs +0.0138 (+0.45 %) where the old pair cost +0.0148 (+0.48 %):
H15a's *supported* at two seeds stands unchanged and is not re-read here. This run takes no
band of ADR-013 by itself; its use is as the comparator, 3.0885, for the L5h pair
`207`/`208` (running) and the L5g pair `209`/`210`.
