# 060-i61-rescore — I61 closed: the trainer's eval reproduces every recorded final loss on one GPU to 2e-6; `106`'s clean figure is 3.1988

No training. Run on 2026-12-25 after `queue_screen_30`'s QUEUE DONE, with the GPUs otherwise idle, code at `e9b2431`. The script is `scripts/rescore.py` here; the arms and method are in `config.yaml`, and the raw output is in `rescore.jsonl`. Wall-clock: about 14 min per run, four in parallel, one per GPU.

**Bears on:** no hypothesis (silent on all). It checks the evaluation instrument behind every verdict (I61), and it supplies the clean-subset comparator (ADR-095) that `220` lacked.

## What was run

The trainer's own `evaluate()` was run on each final checkpoint, over the full held-out set (5606 × 2048 windows), with bf16 autocast and ADR-095's clean masks. It was run two ways on one GPU:
- **w1:** all windows in order, in batches of 8.
- **w4:** the trainer's four-rank DDP split emulated. Rank $r$'s windows `[r::4]` are scored one rank after another, with the all-reduce switched off, and the four ranks' sums are combined.

## Numbers

| run | recorded final `val_loss` (DDP, 4 GPUs) | w1 − recorded | w4 − recorded | clean, w1 | recorded clean |
|---|---|---|---|---|---|
| `106` L1 `screen` | 3.204805 | +4.8e-7 | +7.5e-8 | **3.198758** | — (predates ADR-095) |
| `130` L1 `small` s0 | 2.880848 | +2.4e-7 | +4.4e-8 | 2.875236 | — |
| `220` L1-fg `screen` | 3.217128 | −2.1e-6 | −1.2e-7 | 3.211021 | 3.211023 |
| `222` L0 lr 1.2e-3 `screen` | 3.232086 | −9.5e-7 | +2.0e-7 | 3.225830 | 3.225830 |

## Interpretation

On one GPU, the trainer's eval reproduces the recorded DDP final eval to within 2.1e-6 in the w1 layout and 2e-7 in the w4 layout, on three arms (L0, L1, L1-fg) and both sizes. That includes `130`, the run on which I61 found a 1.5e-4 offset. So the offset does not come from DDP, from the batch layout of the trainer's eval, or from the GPU count. It comes from the scoring harness that found it: rig `059`'s `score.py` scores batches of 4 through `token_losses` rather than `model.loss` in batches of 8. That mechanism is the likely one but was not isolated, and it is not worth isolating. Every reading compares the trainer's eval with the trainer's eval, and rig `059`'s de-duplicated figures were differences within one harness, so no verdict depends on the offset. **I61 closes.** No action follows.

`106`'s clean-subset loss is 3.1988, so L1-fg against L1 on the clean set is 3.2110 − 3.1988 = **+0.0122** (2.9 $\sigma_\Delta$). That matches the full-set +0.0123: `220`'s reading (silent, does not beat L1) does not depend on the held-out duplicates.
