# 057-qat-finetune-small/132-quant — L5-qat0 at `screen`

`python -m scripts.train.train --rung L5-qat0 --id 057-qat-finetune-small/132-quant --tokens 1.00663e+08 --micro-batch 4 --seed 0` · 4 × RTX 3060, DDP, host-bounced NCCL · batch 524,288 tokens (16 × 4 × 2048 × 4) · config in `config.yaml`, per-step log in `log.jsonl`.

**Bears on:** H3 (FP4 clause); one arm of rig `057`, read in `../results.md` (ADR-088 §4).

## Numbers

| | |
|---|---|
| params | 77.5 M total, 52.9 M non-embedding |
| tokens | 0.101 B in 192 steps |
| final val loss (full held-out, 5606 windows) | **3.0946** nats |
| final train loss (last step, main head) | 3.1162 |
| throughput (last step) | 39,967 tokens/s aggregate |
| peak memory per GPU | 3.86 GiB |
| wall-clock (this session) | 0.81 h |
| seed | 0 |
| val_r_mean | 8.0000 |

## Interpretation

(one paragraph; state Δ vs the matched baseline, σ, T and the verdict rule)
