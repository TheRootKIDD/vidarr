#!/usr/bin/env bash
# Queue small-4 (2026-09-21): I29's H6 arm — L5-ne128 (N_e = 128, k = 4, 168.5 M non-embedding params,
# 68 % of L1's 246.6 M) at `small`, two seeds. `screen` of the same config is 112 (16.95 h, 16.5 k tok/s,
# 6.01 GiB at micro-batch 4), so ≈ 42 h per seed, ≈ 3.5 days for the pair. Comparator: the L1 pair 2.8839
# (H6 "matches" = |Δ| ≤ 2σ, ADR-013); also read against the L5 N_e = 8 pair (132/133).
# Chained behind queue_small_3: waits for its QUEUE DONE line and idle GPUs, so it can be armed early.
# If queue_small_3 is aborted it never logs QUEUE DONE and this script waits forever — kill it and relaunch.
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_small_4.log
PREV=/mnt/nvme/queue_small_3.log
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

run 138-l5-ne128-small-s0 L5-ne128 4 2.5e9 0
run 139-l5-ne128-small-s1 L5-ne128 4 2.5e9 1
echo "$(date -Is) QUEUE DONE" >> $Q
