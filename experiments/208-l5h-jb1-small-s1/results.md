# 208-l5h-jb1-small-s1 — L5h, $\mathcal{G}$ bridged from iteration $j_b$ = 1, at `small`, seed 1 (ADR-077): 3.0741 nats → **L5h pair `207`/`208` = 3.0755, −0.0130 vs the L5d-segmean pair `205`/`206` (4.4σ) → H20's loss clause *supported* at two seeds, and the pair "beats L5d at two seeds"** (ADR-077 §3); it ends level with the L5 pair (+0.0007)

`python -m scripts.train.train --rung L5h-jb1 --id 208-l5h-jb1-small-s1 --tokens 2.5e+09 --micro-batch 4 --seed 1` · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens (16 × 4 × 2048 × 4) · config in `config.yaml` (`184`'s config at 2.5 B tokens: `attention.global_source: bridged`, `bridge_iteration: 1`), per-step log in `log.jsonl`. Code at the `queue_small_13` gate commit `d277bdc`. Run 2026-11-29 20:29 – 2026-11-30 17:18.

**Bears on:** **H20** (a global cache written from an early iteration costs ≤ 2 % loss against
one written from the final vector, so prefill can stop early), by **ADR-077 §3** on pair means
against the L5d-segmean pair `205`/`206`, σ = 0.0030, $L_{ref}$(`small`) = 2.9958.

## Verdict (ADR-077 §3, pair means)

| | seed 0 | seed 1 | pair mean |
|---|---|---|---|
| L5h $j_b$ = 1 `207` / `208` | 3.0768 | 3.0741 | **3.0755** |
| L5d-segmean `205` / `206` (comparator) | 3.0906 | 3.0864 | 3.0885 |
| L5 `132` / `133` | 3.0778 | 3.0717 | 3.0748 |

| rule | measured | reading |
|---|---|---|
| loss clause, $T$ = 2 % $L_{ref}$ = 0.0599: *supported* if Δ ≤ $T$ − 2σ = +0.0540; *weakened* if Δ > +0.0658 | **Δ = −0.0130** (−0.42 %) | **supported** |
| improvement: Δ < −4σ = −0.0119 is "beats L5d at two seeds"; −0.0119 ≤ Δ < 0 is "no worse" | −0.0130 = 4.4σ | **beats L5d at two seeds** (by 0.0011 past the line) |
| prefill clause: ADR-067 §3's arithmetic | 0.34× of L5d's prefill compute at 2 k | arithmetic, not measured (TTFT is S5's) |
| evals per ADR-066 §2 on all four runs | run by the queue's probe stage after `210` | owed; reported with the L5g pair |

Per seed: `207` − `205` = −0.0138 (4.7σ), `208` − `206` = −0.0123 (4.1σ); both seeds are
past 4σ on their own. The two L5h seeds differ by 0.0027.

Against L5: pair − L5 pair = **+0.0007** (0.2σ); `208` − `133` = +0.0024. L5d's cost
against L5 at `small` (+0.0138 with the new comparator) is recovered within noise.

Against `screen`: `184` − `162` was −0.0150. At `small` the gap is −0.0130; it has shrunk by
0.002, not vanished, so ADR-077 §3's "1 B-token effect" note does not apply.

σ multiples use the unrounded 0.00296.

## What follows (ADR-077 §4, "supported")

ADR-062 (bridged $\mathcal{G}$ as the L5d-family default) is to be put to the user with
$j_b$ = 1 as measured; its text says $r/2$, and the `screen` sweep found 1 and 2 equal and 4
worse. H20's 8 k end (runs trained at 8 k, ≈ 24 h each) needs a further ADR. Both are the
user's call (I47); nothing is queued and no default changes with this write-up.

## Numbers

| | |
|---|---|
| params | 77.87 M total, 53.30 M non-embedding (+0.39 M vs `206`: $W_K^b$, $W_V^b$, norm) |
| tokens | 2.500 B in 4768 steps |
| final val loss (full held-out, 5606 windows) | **3.0741** nats |
| final train loss (last step, main head) | 3.0591 |
| router aux (last step) | 0.0080 |
| throughput (median step) | 33,686 tokens/s aggregate (1.00× `206`'s 33,659) |
| peak memory per GPU | 3.90 GiB |
| wall-clock (this session) | 20.80 h (`206`: 20.84 h) |
| seed | 1 |
| $r$ | fixed 8 |
| routing at the end | entropy 0.9998 of $\ln 8$, 8.00 effective experts, 0 dead |

**Curve** (976-window evals; last row full held-out). "pair" is the mean of
`207` − `205` and `208` − `206`.

| step | `133` (L5) | `206` (L5d-segmean) | `208` | `208` − `206` | `208` − `133` | pair Δ |
|---|---|---|---|---|---|---|
| 500 | 3.8977 | 3.8880 | 3.8475 | −0.0405 | −0.0502 | −0.0263 |
| 1000 | 3.4923 | 3.5034 | 3.4832 | −0.0201 | −0.0091 | −0.0191 |
| 1500 | 3.3462 | 3.3595 | 3.3411 | −0.0184 | −0.0051 | −0.0190 |
| 2000 | 3.2565 | 3.2727 | 3.2574 | −0.0153 | +0.0010 | −0.0157 |
| 2500 | 3.1948 | 3.2116 | 3.1965 | −0.0151 | +0.0017 | −0.0158 |
| 3000 | 3.1485 | 3.1647 | 3.1513 | −0.0134 | +0.0028 | −0.0146 |
| 3500 | 3.1136 | 3.1299 | 3.1162 | −0.0137 | +0.0026 | −0.0145 |
| 4000 | 3.0884 | 3.1044 | 3.0912 | −0.0132 | +0.0028 | −0.0142 |
| 4500 | 3.0720 | 3.0884 | 3.0752 | −0.0132 | +0.0032 | −0.0139 |
| 4768 (full) | 3.0717 | 3.0864 | 3.0741 | −0.0123 | +0.0024 | −0.0130 |

**Train loss** (main head, same seed and data order, step-matched means): `208` − `206` =
−0.0179 over steps 1000–2000, −0.0147 over 2000–3000, −0.0133 over 3000–4000, −0.0128 over
4000–4768. Against L5 `133`: −0.003, +0.002, +0.003, +0.003.

The pair's lead over L5d narrows from −0.019 at 1.0 B tokens to −0.013 at 2.5 B, by about
0.001 per 0.5 B tokens over the last 1 B.

## Run health

| | |
|---|---|
| wall-clock | 20.80 h; summed `step_s` 20.608 h + evals 0.176 h + checkpoints 0.010 h → **0.05 % unaccounted** |
| throughput | 33.7 k tok/s median, flat (first and last 300 steps agree to 0.04 %) |
| thermal | **0 of 476 records with `n_thermal` > 0**, max 73 °C, min clock 1905 MHz |

## Limits

Two seeds, 2 k context. The "beats" reading clears its line by 0.0011, a third of σ, and the
lead is still narrowing slowly, so at a larger budget it may read "no worse"; the loss
clause itself has 0.067 of room. The prefill saving (0.34×) is arithmetic: no prefill path
that exits at $j_b$ has been run or timed. H20 as written also covers 8 k context, which
this pair does not test. The copy and position-bucket evals of ADR-066 §2 are owed by the
queue's probe stage (`post_queue_small13/`, after `210`).

## Interpretation

Seed 1 ends at 3.0741 nats and the L5h $j_b$ = 1 pair at 3.0755, 0.0130 below the
L5d-segmean pair trained at the same commit and budget. Under ADR-077 §3 that is 0.067
inside the line for H20's loss clause (Δ ≤ +0.0540), so **H20's loss clause is supported at
two seeds**, and it is past −4σ, so the pair is recorded as **beating L5d at two seeds**;
each seed is past 4σ against its own comparator seed. Writing the global cache from the
first iteration's vector, through its own projections, therefore does not cost loss against
writing it from the final vector at 2 k context: it removes L5d's deficit against L5
(+0.0138) and lands level with the L5 pair (+0.0007), at L5d's throughput and memory and
with 0.39 M more parameters. `187` at `screen` attributed the gain to the early source, not
the untied projections. The gain is a little smaller than at `screen` (−0.0150) and still
narrowing by about 0.001 per 0.5 B tokens. The prefill half of H20 stays arithmetic
(0.34× at 2 k) until S5, and the 8 k end is untested. By ADR-077 §4 the default change
(ADR-062, with $j_b$ = 1) now goes to the user.
