#!/usr/bin/env bash
# Queue small-3 (2026-09-19): the tail of queue_small_2 (123–129) rerun under fresh ids 131–137 after
# the NVIDIA driver upgrade (610.57 → 615.71) under the running queue burnt them at init. Same settings.
# Run only after a reboot has loaded the 615.71 kernel module: `nvidia-smi` must work first.
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_small_3.log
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

run 131-l3-small-s1  L3  2 2.5e9 1
run 132-l5-small-s0  L5  4 2.5e9 0
run 133-l5-small-s1  L5  4 2.5e9 1
run 134-l5d-small-s0 L5d 4 2.5e9 0
run 135-l5d-small-s1 L5d 4 2.5e9 1
run 136-l5-noej-screen L5-noej 4 1e9 0
run 137-l7b-screen     L7b     4 1e9 0
echo "$(date -Is) QUEUE DONE" >> $Q
