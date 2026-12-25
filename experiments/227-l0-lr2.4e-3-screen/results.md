# 227-l0-lr2.4e-3-screen — L0 (dense) at lr 2.4e-3, `screen`

`python -m scripts.train.train --rung L0 --id 227-l0-lr2.4e-3-screen --tokens 1e9 --micro-batch 4 --seed 0 --lr 0.0024` (queue `queue_screen_31`, gate commit `27f6dd5`; the queue's first run) · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens · config in `config.yaml`, per-step log in `log.jsonl`.

**Bears on:** every between-architecture comparison, through ADR-098's lr bracket (ADR-094 §2 is already triggered). On its own it is silent on every H. Its comparator is `222-l0-lr1.2e-3-screen`, the same model and launch at lr 1.2e-3. The config differs from `222`'s only in the lr.

## Numbers

| | |
|---|---|
| params | 100.1 M total, 75.5 M non-embedding (as `100`/`222`) |
| tokens | 1.000 B in 1907 steps |
| lr | 2.4e-3 peak, 2 % warmup, cosine to 10 % |
| final val loss (full held-out, 5606 windows) | **3.1768** nats |
| final val loss, clean subset (ADR-095) | 3.1705 nats (`222`: 3.2258) |
| final train loss (last step) | 3.1480 |
| throughput | median 71,668 tokens/s aggregate (min 68,369) |
| peak memory per GPU | 6.25 GiB |
| wall-clock | 3.94 h = 3.87 h of steps + 0.06 h evals (0.1 % unaccounted) |
| `n_thermal` | 0 in all 190 samples (hottest card 79.8 °C) |
| seed | 0 |

No non-finite value and no divergence, so by ADR-098 §2 this run does not bracket L0. The largest rise in train loss over the previous 20 steps (+0.108) falls at step 1645, the same hard batch as in every run of `queue_screen_30`. Next come step 75 (+0.105: a one-step bump just after warmup, from 6.336 at step 70 to 6.362, back to 6.260 by step 80; `222` has none there) and step 1697 (+0.104). The largest gradient norm after step 100 is 0.62 (step 128), lower than `222`'s.

## Against lr 1.2e-3 and 6e-4, and against L1 and L5 at their best lr so far

| step | `100` L0, lr 6e-4 | `222` L0, lr 1.2e-3 | **`227` L0, lr 2.4e-3** | Δ vs `222` | Δ vs `100` | − `224` (L1, 1.2e-3) | − `226` (L5, 1.2e-3) |
|---|---|---|---|---|---|---|---|
| 100 | 6.0833 | 6.1237 | 6.0041 | −0.120 | −0.079 | +0.009 | +0.413 |
| 200 | 5.3003 | 5.3691 | 5.2032 | −0.166 | −0.097 | +0.088 | +0.471 |
| 500 | 4.0987 | 4.0534 | 3.9012 | −0.152 | −0.198 | +0.055 | +0.180 |
| 1000 | 3.5507 | 3.4687 | 3.4102 | −0.059 | −0.141 | +0.052 | +0.033 |
| 1500 | 3.3844 | 3.2863 | 3.2332 | −0.053 | −0.151 | +0.046 | −0.009 |
| 1907 (full set) | 3.3358 | 3.2321 | **3.1768** | **−0.0553** (−1.71 %, −13.2 $\sigma_\Delta$) | −0.1590 (−4.77 %) | +0.0450 (10.7 $\sigma_\Delta$) | −0.0234 (−5.6 $\sigma_\Delta$) |

Rows before the last use 976 windows; the last uses all 5606. $\sigma_\Delta$ = 0.0042 (one seed against one seed, ADR-090). The last two columns compare against the other arms at 1.2e-3, *not* at the same lr: L1 (`228`) and L5 (`229`) at 2.4e-3 have not run. They are a provisional reading, not a gap at each arm's best lr.

## L0 across the lr grid (final val loss, `screen`, one seed)

| lr | 3e-4 (`221`) | 6e-4 (`100`) | 1.2e-3 (`222`) | **2.4e-3 (`227`)** |
|---|---|---|---|---|
| val loss | 3.5681 | 3.3358 | 3.2321 | **3.1768** |
| gain from the lr below | — | −0.232 | −0.104 | −0.055 |

## Interpretation

Doubling the lr again gains L0 0.055 nats at 1 B tokens (−13.2 $\sigma_\Delta$), about half the 0.104 gained from 6e-4 to 1.2e-3. The returns diminish, but 2.4e-3 is still L0's best point and its optimum is still not bracketed. Most of the lead is won early (−0.15 to −0.17 at steps 200–500) and settles near −0.055 from step 1000. The run shows no instability: no divergence, a lower gradient-norm peak than `222`, and one short bump after warmup. **By ADR-098 §1, 2.4e-3 beats 1.2e-3 by more than 4 $\sigma_\Delta$ (0.0168), so the queue will run L0 at 4.8e-3** once `228` and `229` are done (id `230`). Against the other arms at their best lr so far (1.2e-3), dense L0 now beats L5 by 0.023 and trails L1 by 0.045, against 0.100 at 1.2e-3 for both. No gap is read from this yet: L1 and L5 at 2.4e-3 may gain as much or more. One seed.
