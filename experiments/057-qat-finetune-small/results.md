# 057-qat-finetune-small — rig for ADR-088: FP4 QAT fine-tune of the finished `small` checkpoints against a bf16 control. Δ96 = **+0.0191 on L5** (`132`/`133`, 6.5σ; over the +0.0178 line → **H3's FP4 clause weakened at `small` on L5**) and **+0.0176 on L0** (`116`/`117`, 5.9σ; 0.0002 under the line → **no verdict on L0**, the from-scratch pair is put to the user, I54); the gap is flat from 96 steps on both bases

Eight fine-tune arms of 192 further steps (100.7 M tokens, 4 % of a `small` run) from the final
checkpoints of `132`/`133` (L5) and `116`/`117` (L0): a bf16 control and an FP4 fake-quant arm
(E2M1, groups of 64, STE, on from the first step) per checkpoint. Constant floor learning rate
6 × 10⁻⁵, the base run's data stream and seed continued (seeds 0 and 1 per base). 4 × RTX 3060,
DDP, micro-batch 4, batch 524,288 tokens. Run by `queue_screen_29` on 2026-12-12 12:00–16:50
with the GPUs otherwise idle, code at the merge and gate commit `de07a01`; arms in
`config.yaml`, per-arm logs in the sub-directories, the queue's table in `report.json`.
Wall-clock 4.83 h in all.

**Bears on:** **H3**, FP4 clause (FP4 weights cost ≤ 2σ), by **ADR-088 §4** on pair means per
base at 96 further steps, σ = 0.0030. **Weakened at `small` on L5; no verdict on L0** (middle
band). The 2:4 clause is not touched. The arm is appended QAT, not ADR-073's replaced last
2 %; the control carries the difference.

## Verdict (ADR-088 §4)

Δ96 = quantised − control at 96 further steps. *Supported* if ≤ +0.0059, *weakened* if
> +0.0178, between → no verdict.

| base | seed 0 | seed 1 | pair mean | reading |
|---|---|---|---|---|
| L5 (`132` / `133`) | +0.0189 | +0.0193 | **+0.0191** (6.5σ) | **weakened**, 0.0013 over the line |
| L0 (`116` / `117`) | +0.0174 | +0.0178 | **+0.0176** (5.9σ) | **between**: 0.0002 under the +0.0178 line, 0.0117 over the "supported" line → no verdict from this rig |

- **L5:** the FP4 clause closes at `small` with this reading (ADR-088 §4); no pair is run.
- **L0:** the pair mean is +0.017594 against a line of +0.0178 (+0.01776 from the unrounded σ),
  so it is under the line by less than 0.1σ. The rule was fixed before the rig and is applied
  as written: a from-scratch late-QAT `small` pair on L0 is the user's call, by its own ADR
  (**I54**). Nothing is queued.
- **L5 − L0** at 96 steps: +0.0015 (0.5σ). The two bases sit on either side of the line and do
  not differ measurably.

σ multiples use the unrounded 0.00296.

## Reproduction checks (ADR-088 §3: control at step 0 vs the base run's final eval, to 10⁻⁴)

| base | base final | control at step 0 | diff | |
|---|---|---|---|---|
| `132-l5-small-s0` | 3.077789 | 3.077799 | +0.000010 | PASS |
| `133-l5-small-s1` | 3.071722 | 3.071716 | −0.000006 | PASS |
| `116-l0-small-s0` | 2.997069 | 2.997069 | 0.000000 | PASS |
| `117-l0-small-s1` | 2.994486 | 2.994486 | 0.000000 | PASS |

All four checkpoints load as the same function, including the two L0 ones from September.

## Curves (full held-out, 5606 windows; quantised arms scored quantised)

| further steps | 0 | 48 | 96 | 144 | 192 |
|---|---|---|---|---|---|
| `132-control` | 3.0778 | 3.0768 | 3.0764 | 3.0755 | 3.0750 |
| `132-quant` | 3.1241 | 3.0973 | 3.0953 | 3.0952 | 3.0946 |
| `133-control` | 3.0717 | 3.0711 | 3.0704 | 3.0693 | 3.0689 |
| `133-quant` | 3.1150 | 3.0916 | 3.0897 | 3.0888 | 3.0880 |
| `116-control` | 2.9971 | 2.9963 | 2.9953 | 2.9946 | 2.9939 |
| `116-quant` | 3.0372 | 3.0148 | 3.0127 | 3.0119 | 3.0113 |
| `117-control` | 2.9945 | 2.9940 | 2.9928 | 2.9922 | 2.9917 |
| `117-quant` | 3.0353 | 3.0129 | 3.0106 | 3.0095 | 3.0088 |

**Quantised − control**, per checkpoint and on pair means:

| further steps | 0 | 48 | **96** | 144 | 192 |
|---|---|---|---|---|---|
| `132` | +0.0463 | +0.0205 | +0.0189 | +0.0198 | +0.0196 |
| `133` | +0.0433 | +0.0205 | +0.0193 | +0.0194 | +0.0191 |
| **L5 pair** | +0.0448 | +0.0205 | **+0.0191** | +0.0196 | +0.0194 |
| `116` | +0.0401 | +0.0185 | +0.0174 | +0.0172 | +0.0174 |
| `117` | +0.0408 | +0.0190 | +0.0178 | +0.0173 | +0.0171 |
| **L0 pair** | +0.0405 | +0.0187 | **+0.0176** | +0.0173 | +0.0173 |

- **Step 0 is post-training rounding at `small`:** +0.0448 on L5 and +0.0405 on L0, against
  +0.0403 and +0.0343 at `screen` (rig `053`). Rounding costs more at 2.5 B tokens than at 1 B.
- **Recovery:** 48 QAT steps take back 54 % of the rounding cost on both bases; 96 steps 57 %
  (L5) and 57 % (L0). At `screen` the late arms recovered 59 % in 39 steps.
- **Is the gap still closing?** No. From 96 to 192 steps it moves by +0.0002 on L5 and −0.0003
  on L0, both inside 0.1σ. The 192-step point takes no verdict.
- **Against `screen`'s late arms** (`201` +0.0165 on L5, `199` +0.0142 on L0): the cost at
  `small` is larger by 0.003 on both bases, so the `screen` reading was not a step-count
  effect.

**Beside it** (pair means):

| further steps | 48 | 96 | 144 | 192 |
|---|---|---|---|---|
| L5 control − base final (4 % more tokens at the floor rate) | −0.0008 | −0.0014 | −0.0024 | −0.0028 |
| L0 control − base final | −0.0007 | −0.0017 | −0.0024 | −0.0030 |
| L5 quantised − base final | +0.0197 | +0.0177 | +0.0173 | +0.0166 |
| L0 quantised − base final | +0.0181 | +0.0159 | +0.0149 | +0.0143 |

The quantised arm keeps improving against the base's final score only at the rate the control
does; the difference between them is flat.

## Run health

| arm | wall-clock | tokens/s (median step) | peak per GPU |
|---|---|---|---|
| `132-control` / `133-control` (L5, 77.48 M) | 38.9 / 39.0 min | 49.3 k / 49.1 k | 3.86 GiB |
| `132-quant` / `133-quant` | 48.4 / 48.4 min | 39.6 k / 39.6 k (0.80×) | 3.86 GiB |
| `116-control` / `117-control` (L0, 100.09 M) | 27.5 / 27.4 min | 71.7 k / 71.7 k | 6.25 GiB |
| `116-quant` / `117-quant` | 29.6 / 29.6 min | 67.0 k / 67.0 k (0.93×) | 6.25 / 6.62 GiB |

`n_thermal` was 0 in all 19 sampled records of every arm; every arm ended with exit 0. The
fake-quant's throughput cost is the reference implementation's, not a hardware number (Ampere
has no FP4).

## Limits

Two seeds per base, 2 k context, fake-quant on weights only, quality only. The fine-tune
appends 96 QAT steps to a finished run where ADR-073's late arm replaces the last 2 %; the
control removes the extra tokens but the optimiser enters QAT at the floor rate in both forms.
The L0 reading is 0.0002 from its line, far inside what a third seed could move. One learning
rate and one group size (64).

## Interpretation

All four `small` checkpoints reproduce their final scores, so the fine-tune arms are read as
designed. Rounding the finished weights to FP4 costs 0.045 nats on L5 and 0.040 on L0;
96 quantised steps at the floor learning rate recover 57 % of it and leave **+0.0191 on L5**
and **+0.0176 on L0** against a bf16 control given the same steps. On L5 that is over
ADR-088's +0.0178 line, so **H3's FP4 clause is weakened at `small` on L5** and closes there
with this reading. On L0 it is 0.0002 under the line, in the middle band, so this rig takes no
verdict on L0 and the from-scratch late-QAT pair is put to the user (I54); the two bases differ
by 0.5σ, and both are about three times the +0.0059 the clause allows. The gap does not close
further between 96 and 192 steps on either base, and it is 0.003 larger than at `screen`, so
more QAT steps of this form show no sign of reaching the clause. FP4 is fake-quant on this
rig, so nothing else in the ladder depends on the result.
