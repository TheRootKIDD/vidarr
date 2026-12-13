#!/usr/bin/env bash
# Queue small-9 (2026-10-16): waits for queue_screen_9 (031 rerun, 154/155 L5e small pair), then
#   156/157 L3b small pair (ADR-036 §3), seeds 0/1, 2.5 B tokens, mb 2 as at screen (152: 9.35 GiB), ≈ 2 x 16.3 h
# No unit gate: aborts instead if model/, scripts/ or costmodel/ changed since the gate at 36257dc.
# The L5d-8k pair (158/159) is NOT queued: it launches by hand after 031 is read.
# launch: nohup /mnt/nvme/queue_small_9.sh > /mnt/nvme/queue_small_9.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_small_9.log
until grep -q "QUEUE DONE" /mnt/nvme/queue_screen_9.log 2>/dev/null; do sleep 120; done
git diff --quiet 36257dc HEAD -- model scripts costmodel || { echo "$(date -Is) ABORT: model/scripts changed since the gate at 36257dc — rerun ruff + pytest first" >> $Q; exit 1; }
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
run 156-l3b-small-s0 L3b 2 2.5e9 0
run 157-l3b-small-s1 L3b 2 2.5e9 1
echo "$(date -Is) QUEUE DONE" >> $Q
