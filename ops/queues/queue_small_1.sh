#!/usr/bin/env bash
# Queue small-1 (2026-09-15): the `small` programme (docs/06 §2: 2.5 B tokens, 2 seeds; same
# model shapes as `screen`, only tokens and seeds change) in ladder order, L0 pair first because
# ADR-013 takes σ from it. Each config's two seeds run back to back so a pair completes together.
# Then the two `screen` presets that are ready without new code or an ADR:
#   128 L5-noej  E-Q2: router without the depth embedding e_j (1 B tokens, seed 0)
#   129 L7b      L7b preset, L_e = 2 (1 B tokens, seed 0)
# Micro-batches as at `screen` (L0/L5/L5d 4, L1/L2/L3 2). Runs are independent (no run is built on
# another's checkpoint), so a failure skips that run and the queue continues (queue_screen_4 pattern).
# Rig accepted on the 027/028 layout; GPU 0 (GPU-4673cc7d) is the card to watch: read n_thermal.
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_small_1.log

run() {  # id rung micro-batch tokens seed [--set overrides...]
  local id=$1 rung=$2 mb=$3 tok=$4 seed=$5; shift 5
  mkdir -p experiments/$id /mnt/nvme/ckpt/$id
  [ -e experiments/$id/ckpt ] || ln -s /mnt/nvme/ckpt/$id experiments/$id/ckpt
  echo "$(date -Is) START $id ($rung, mb $mb, tokens $tok, seed $seed, $*)" >> $Q
  .venv/bin/python -m scripts.train.train --rung $rung --id $id --tokens $tok \
    --micro-batch $mb --seed $seed "$@" > experiments/$id/train.log 2>&1
  local rc=$?
  echo "$(date -Is) END $id exit $rc $(grep -c 'eval step' experiments/$id/train.log) evals; last: $(grep 'eval step' experiments/$id/train.log | tail -1)" >> $Q
  [ $rc -eq 0 ] || echo "$(date -Is) $id FAILED, continuing" >> $Q
}

run 116-l0-small-s0  L0  4 2.5e9 0
run 117-l0-small-s1  L0  4 2.5e9 1
run 118-l1-small-s0  L1  2 2.5e9 0
run 119-l1-small-s1  L1  2 2.5e9 1
run 120-l2-small-s0  L2  2 2.5e9 0
run 121-l2-small-s1  L2  2 2.5e9 1
run 122-l3-small-s0  L3  2 2.5e9 0
run 123-l3-small-s1  L3  2 2.5e9 1
run 124-l5-small-s0  L5  4 2.5e9 0
run 125-l5-small-s1  L5  4 2.5e9 1
run 126-l5d-small-s0 L5d 4 2.5e9 0
run 127-l5d-small-s1 L5d 4 2.5e9 1
run 128-l5-noej-screen L5-noej 4 1e9 0
run 129-l7b-screen     L7b     4 1e9 0
echo "$(date -Is) QUEUE DONE" >> $Q
