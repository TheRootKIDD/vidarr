#!/usr/bin/env bash
# Queue screen-6 (2026-10-10): Phase 1 leftovers under ADR-031/032 — 146 L5c, 147 L5b at `screen`, seed 0,
# d_ff pinned 896; comparator 110. Waits for queue_screen_5 (145) to finish, then runs the unit tests
# (CPU is free once no DDP run is live) and aborts on a failure. ≈ 6–7 h per run.
# launch: nohup /mnt/nvme/queue_screen_6.sh > /mnt/nvme/queue_screen_6.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_screen_6.log
until grep -q "QUEUE DONE" /mnt/nvme/queue_screen_5.log 2>/dev/null; do sleep 120; done
.venv/bin/python -m pytest -q tests > /mnt/nvme/queue_screen_6.pytest 2>&1 || { echo "$(date -Is) ABORT: unit tests fail (see queue_screen_6.pytest)" >> $Q; exit 1; }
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

run 146-l5c-screen L5c 4 1e9 0
run 147-l5b-screen L5b 4 1e9 0
echo "$(date -Is) QUEUE DONE" >> $Q
