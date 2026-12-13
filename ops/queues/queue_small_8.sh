#!/usr/bin/env bash
# Queue small-8 (2026-10-13): ADR-033 §3 outcome — L5c `small` pair (149 s0, 150 s1, 2.5 B tokens), comparator the L5 pair 3.0748.
# Runs the unit tests first (GPUs idle, no DDP live) and aborts on a failure. ≈ 14.3 h per run.
# launch: nohup /mnt/nvme/queue_small_8.sh > /mnt/nvme/queue_small_8.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_small_8.log
.venv/bin/python -m pytest -q tests > /mnt/nvme/queue_small_8.pytest 2>&1 || { echo "$(date -Is) ABORT: unit tests fail (see queue_small_8.pytest)" >> $Q; exit 1; }
echo "$(date -Is) unit tests pass ($(git rev-parse --short HEAD))" >> $Q
nvidia-smi -L > /dev/null 2>&1 || { echo "$(date -Is) ABORT: nvidia-smi fails (driver mismatch?) — reboot first" >> $Q; exit 1; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "$(date -Is) ABORT: GPUs busy" >> $Q; exit 1; }
run() {  # id rung micro-batch tokens seed [--set overrides...]
  local id=$1 rung=$2 mb=$3 tok=$4 seed=$5; shift 5
  mkdir -p experiments/$id /mnt/nvme/ckpt/$id
  [ -e experiments/$id/ckpt ] || ln -s /mnt/nvme/ckpt/$id experiments/$id/ckpt
  echo "$(date -Is) START $id ($rung, mb $mb, tokens $tok, seed $seed, $*)" >> $Q
  .venv/bin/python -m scripts.train.train --rung $rung --id $id --tokens $tok \
    --micro-batch $mb --seed $seed "$@" > experiments/$id/train.log 2>&1
  local rc=$?
  echo "$(date -Is) END $id exit $rc $(grep -c 'eval step' experiments/$id/train.log) evals; last: $(grep 'eval step' experiments/$id/train.log | tail -1)" >> $Q
  [ $rc -eq 0 ] || echo "$(date -Is) $id FAILED" >> $Q
}

run 149-l5c-small-s0 L5c 4 2.5e9 0
run 150-l5c-small-s1 L5c 4 2.5e9 1
echo "$(date -Is) QUEUE DONE" >> $Q
