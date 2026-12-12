# 219-l8e-small-s1 — L8e, the hashed 2/3-gram engram table in host RAM on L5, at `small`, seed 1 (ADR-087): 2.9914 nats → **L8e pair `218`/`219` = 2.9901, −0.0846 vs the L5 pair `132`/`133` (28.6σ) → H24's first clause *supported* at two seeds** (ADR-087 §5; line −0.0178); 44 % of the L5–L1 gap; the lead shrinks slowly and has not stopped; step 1.15× L5's; ADR-065's second test goes to the user (I53)

`python -m scripts.train.train --rung L8e --id 219-l8e-small-s1 --tokens 2.5e+09 --micro-batch 4 --seed 1` · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens (16 × 4 × 2048 × 4) · config in `config.yaml` (`197`'s config at 2.5 B tokens: the L5 preset with `engram.enabled: true`, `rows: 2097152`, `ngrams: [2, 3]`, `placement: host`), per-step log in `log.jsonl`. Code at the `queue_small_15` gate commit `9b85aa8` (the same as `218`). Run 2026-12-11 19:28 – 2026-12-12 11:55; the wiki-lead evals and the pair compare ran 11:55–11:57 on single GPUs with the rig otherwise idle.

**Bears on:** **H24**, first clause ("lowers held-out loss vs L5 by more than 4σ at matched
active FLOPs; table parameters reported, not matched"), by **ADR-087 §5** on pair means against
the L5 pair `132`/`133`, σ = 0.0030. Systems side: P16 placement data. H17: no verdict is read
from this arm (see the wiki-lead section). H6 is reported without a verdict.

## Verdict (ADR-087 §5, pair means)

| | seed 0 | seed 1 | pair mean |
|---|---|---|---|
| L8e `218` / `219` | 2.9889 | 2.9914 | **2.9901** |
| L5 `132` / `133` (comparator) | 3.0778 | 3.0717 | 3.0748 |
| L1 `130` / `119` | 2.8808 | 2.8869 | 2.8839 |

| rule | measured | reading |
|---|---|---|
| H24 first clause, Δ = L8e pair − L5 pair: *supported* if ≤ −0.0178; *weakened* if > −0.0059 | **Δ = −0.0846** (−2.75 %, 28.6σ) | **supported**, 0.0668 past the line |
| share of the L5–L1 gap closed (0.1909 on pair means; 60 % at `screen`) | 0.0846 of 0.1909 = **44.3 %** | reported |
| does the lead keep shrinking with tokens? (`screen`: −0.171 at step 100 → −0.077 at 1 B) | pair Δ −0.096 at step 1000, −0.091 at 2000, −0.088 at 3000, −0.085 at the end | yes: about 0.002 per 500 steps over the second half, not stopped |
| H6, no verdict: pair − L1 pair | +0.1062 (+3.68 %, 36σ) | H6's *weakened* stands; the arm leaves 56 % of L5's gap open |

Per seed: `218` − `132` = −0.0889 (30.0σ), `219` − `133` = −0.0804 (27.1σ). The two L8e seeds
differ by 0.0025; the comparator's by 0.0061.

σ multiples use the unrounded 0.00296; the unrounded pair means are 2.990121 and 3.074755.

## What follows (ADR-087 §6)

"Supported" makes ADR-065's second test (L8e with L8b-pv against `178`/`179`) the next step
by its own ADR. ADR-075 has since stopped L8b-family training runs, so that is the user's
call: opened as **I53**. Nothing is queued, and the ladder default does not change.

## Numbers

| | |
|---|---|
| model params | 78.07 M total, 53.49 M non-embedding (`133`: 77.48 M / 52.90 M; the 0.59 M is $W_e$) |
| **engram table params (host, not in the count above)** | **1.61 B** (2²¹ × 768), ≈ 20× the model; not matched |
| tokens | 2.500 B in 4768 steps |
| final val loss (full held-out, 5606 windows) | **2.9914** nats (`133` 3.0717, L1 `119` 2.8869) |
| final train loss (last step, main head) | 2.9675 |
| router aux (last step) | 0.0079 |
| throughput (median step) | 42,696 tokens/s aggregate, **0.868× `133`'s** 49,172 |
| peak memory per GPU | 4.62 GiB (`133`: 3.86) |
| peak host RAM (used, sampled each minute, 987 samples) | **39,932 MiB** (39.0 GiB); median 38,509 MiB; shared peak 23,734 MiB; least available 217.6 GiB (`218`: 39,935 / 38,510 / 23,733 MiB) |
| wall-clock (this session) | 16.45 h (`133`: 14.26 h) |
| seed | 1 |
| $r$ | fixed 8 |
| routing at the end | entropy 0.9999 of $\ln 8$, 8.00 effective experts, 0 dead |

**Curve** (976-window evals; last row full held-out). "pair" is the mean of
`218` − `132` and `219` − `133`.

| step | `133` (L5) | `219` | `219` − `133` | pair Δ |
|---|---|---|---|---|
| 100 | 5.6983 | 5.5190 | −0.1793 | −0.1808 |
| 300 | 4.3645 | 4.2112 | −0.1533 | −0.1484 |
| 500 | 3.8977 | 3.8191 | −0.0786 | −0.0894 |
| 1000 | 3.4923 | 3.3995 | −0.0928 | −0.0961 |
| 1500 | 3.3462 | 3.2567 | −0.0895 | −0.0937 |
| 2000 | 3.2565 | 3.1705 | −0.0859 | −0.0909 |
| 2500 | 3.1948 | 3.1089 | −0.0859 | −0.0896 |
| 3000 | 3.1485 | 3.0646 | −0.0839 | −0.0878 |
| 3500 | 3.1136 | 3.0307 | −0.0829 | −0.0865 |
| 4000 | 3.0884 | 3.0073 | −0.0811 | −0.0852 |
| 4500 | 3.0720 | 2.9918 | −0.0802 | −0.0843 |
| 4768 (full) | 3.0717 | 2.9914 | −0.0804 | −0.0846 |

**Train loss** (main head, same seed and data order, step-matched means): `219` − `133` =
−0.154 over steps 100–500, −0.094 over 500–1000, −0.090 over 1000–2000, −0.088 over
2000–3000, −0.086 over 3000–4000, −0.085 over 4000–4768.

From step 1000 the pair's lead falls by about 0.002 per 500 steps and is still falling at the
end. Extrapolating that rate is not a measurement; at `medium` (7 B tokens) the lead is not
known.

## Host table: cost per step (ADR-087 §5)

Medians over all 4768 steps; shares are sums over the run.

| | `219` | share of the step | `218` | `197` (one-process updater) |
|---|---|---|---|---|
| step | 12.28 s (`133`: 10.66 s → **1.152×**) | | 12.30 s (1.155×) | 17.15 s (1.59×) |
| lazy sparse Adam on the host, four ranks (`engram_update_s`) | 1.32 s (1.14–1.48) | **10.8 %** | 1.32 s, 10.8 % | 4.08 s, 23.8 % |
| gradient scatter (`engram_scatter_s`) | 0.25 s (0.20–0.46) | **1.9 %** | 0.24 s, 1.9 % | 0.92 s, 5.4 % |
| rows touched per step | 547,638 (538,052–554,679), 26.1 % of the table | | 547,680 | 547,774 |

Both seeds give the same cost to within 0.2 %, and both match rig `055` (1.153×). `132`/`133`
ran at an older commit and driver, so the ratio is not a same-commit number; rig `055`'s is.
Host RAM is flat at 38.5–39.9 GiB used in both runs, with 23.2 GiB shared.

## Wiki-lead eval (ADR-087 §5; `wiki_lead.json` in each run, `wiki_lead_compare_pair.json` here; the comparators' re-scores are in `post_queue_small15/wiki_lead_covered_13{2,3}.json`)

4,000 articles, 256 tokens each; pair means; floor = 4 × max(0.0030, bootstrap SE).

| split | L5 pair | L8e pair | Δ | floor | |
|---|---|---|---|---|---|
| in-table first sentence | 2.8095 | 2.6488 | −0.1607 | 0.0140 | beats |
| in-table first sentence, covered tokens | 2.8940 | 2.7460 | −0.1479 | 0.0163 | beats |
| in-table rest of lead | 3.1317 | 3.0325 | −0.0992 | 0.0128 | beats |
| out-of-table lead (control) | 2.9654 | 2.8363 | −0.1291 | 0.0120 | beats |
| held-out (full) | 3.0748 | 2.9901 | −0.0846 | | |

Per seed, covered first sentence: `218` 2.7387, `219` 2.7533 against `132` 2.8950, `133`
2.8929. The gain is on every split including the control, as with `197`: it is general, not
knowledge of the L8 retrieval pools ("in-table" only names the ADR-053 pools; L8e has no
retrieval table). It is larger on Wikipedia leads (−0.10 to −0.16) than on FineWeb held-out
(−0.085). Covered first sentence − control = −0.019, at the floor of that difference. The
compare tool prints `verdict_h17: supports`; that is H17's rule applied mechanically to an arm
that beats every split, and **no H17 verdict is taken from it**. H17's result stays ADR-075's.

## Run health

| | |
|---|---|
| wall-clock | 16.453 h; summed `step_s` 16.259 h + evals 0.160 h + checkpoints 0.025 h → **0.06 % unaccounted** |
| throughput | 42.7 k tok/s median, flat (first and last 300 steps agree to 0.4 %) |
| thermal | **1 of 476 records with `n_thermal` > 0** (step 30: one card for one sample, 69 °C, clock 1897 MHz, no drop in tokens/s); max 75 °C, min clock 1897 MHz. Not sustained; the throughput number stands |

## Limits

Two seeds, 2 k context. The comparison is at matched tokens and active FLOPs, not parameters:
the table adds 1.61 B, 26 % of its rows are written every step, and no parameter-matched
control exists (the product-key memory closed with L8, ADR-057/065). The lead is still
shrinking at 2.5 B tokens. H24's second clause (adds to L8b-pv's gain) has no run. The
throughput ratio is against comparators from an older commit and driver. Gather time has no
timer of its own.

## Interpretation

Seed 1 ends at 2.9914 nats and the L8e pair at 2.9901, 0.0846 below the L5 pair (28.6σ,
−2.75 %). A hashed 2/3-gram table read once per token therefore lowers L5's held-out loss by
far more than the 4σ H24 names, on both seeds, and **H24's first clause is supported at two
seeds** under ADR-087 §5. Among the arms that keep L5's eight experts it is the largest gain
at `small` (L5c −1.70 %, L5f −1.32 %, L5e −0.96 %). It closes 44 % of the gap between L5 and
the layered L1, down from 60 % at `screen`, and the lead is still shrinking by about 0.002
per 500 steps at the end, so how much of it survives a `medium` budget is open; H6's
*weakened* stands. The gain is general: it appears on Wikipedia leads inside and outside the
retrieval pools and is larger there than on FineWeb. On the systems side the host placement
with the rank-partitioned updater costs 15 % of step time on both seeds (update 10.8 %,
scatter 1.9 %), holds 23.2 GiB of shared host memory flat, and adds 0.76 GiB per GPU. The
table's 1.61 B parameters are not matched by any control. ADR-065's second test, L8e with
L8b-pv, is now the user's decision (I53), since ADR-075 stopped that family's runs.
