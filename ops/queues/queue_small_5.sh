#!/usr/bin/env bash
# Queue small-5 (2026-09-23): H8's quality clause at `small` — L7b (two-layer experts, L_e = 2, d_ff 448,
# matched FLOPs/params/bytes against L5) at 2.5 B tokens, two seeds. `screen` of the same config is 137
# (+0.57 % vs 110 at one seed, 0.07 points over H8's 0.5 %, gap still closing at 1 B tokens), 6.28 h at
# 44.9 k tok/s, so ≈ 15.7 h per seed, ≈ 1.3 days for the pair. Comparator: the L5 pair 3.0748 (H8:
# Δ ≤ 0.5 % = 0.0154; weakens above T + 2σ = 0.0215 at σ = 0.0031).
# Chained behind queue_small_4: waits for its QUEUE DONE line and idle GPUs, so it can be armed early.
# If queue_small_4 is aborted it never logs QUEUE DONE and this script waits forever — kill it and relaunch.
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_small_5.log
PREV=/mnt/nvme/queue_small_4.log
echo "$(date -Is) ARMED, waiting for QUEUE DONE in $PREV" >> $Q
until grep -q 'QUEUE DONE' $PREV && [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; do sleep 60; done
nvidia-smi -L > /dev/null 2>&1 || { echo "$(date -Is) ABORT: nvidia-smi fails (driver mismatch?) — reboot first" >> $Q; exit 1; }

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

run 140-l7b-small-s0 L7b 4 2.5e9 0
run 141-l7b-small-s1 L7b 4 2.5e9 1
echo "$(date -Is) QUEUE DONE" >> $Q
