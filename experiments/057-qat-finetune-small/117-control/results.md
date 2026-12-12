# 057-qat-finetune-small/117-control — L0 at `screen`

`python -m scripts.train.train --rung L0 --id 057-qat-finetune-small/117-control --tokens 1.00663e+08 --micro-batch 4 --seed 1` · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens (16 × 4 × 2048 × 4) · config in `config.yaml`, per-step log in `log.jsonl`.

**Bears on:** H3 (FP4 clause); one arm of rig `057`, read in `../results.md` (ADR-088 §4).

## Numbers

| | |
|---|---|
| params | 100.1 M total, 75.5 M non-embedding |
| tokens | 0.101 B in 192 steps |
| final val loss (full held-out, 5606 windows) | **2.9917** nats |
| final train loss (last step, main head) | 2.9535 |
| throughput (last step) | 71,928 tokens/s aggregate |
| peak memory per GPU | 6.25 GiB |
| wall-clock (this session) | 0.46 h |
| seed | 1 |

## Interpretation

(one paragraph; state Δ vs the matched baseline, σ, T and the verdict rule)
