#!/usr/bin/env bash
# Queue screen-14 (2026-11-02, user: "draft the L7 ADR with option 1"). ADR-047: L7-g4, H4.
#   1. gate: ruff + the unit suite on current main, GPUs idle; any failure aborts the queue
#   2. 172-l7-g4-screen  (L7-g4: g = 4, 8 of 32 sub-experts active, width 224)  ≈ 9.2 h (rig 033)
# launch: nohup /mnt/nvme/queue_screen_14.sh > /mnt/nvme/queue_screen_14.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_screen_14.log
P=/mnt/nvme/post_queue14
mkdir -p $P
echo "$(date -Is) armed (ADR-047)" >> $Q
nvidia-smi -L > /dev/null 2>&1 || { echo "$(date -Is) ABORT: nvidia-smi fails (driver mismatch?) — reboot first" >> $Q; exit 1; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "$(date -Is) ABORT: GPUs busy" >> $Q; exit 1; }
.venv/bin/ruff check model scripts tests sim > $P/gate.log 2>&1 || { echo "$(date -Is) ABORT: ruff fails (see $P/gate.log)" >> $Q; exit 1; }
.venv/bin/python -m pytest -q tests >> $P/gate.log 2>&1 || { echo "$(date -Is) ABORT: unit tests fail (see $P/gate.log)" >> $Q; exit 1; }
echo "$(date -Is) ruff + unit tests pass ($(git rev-parse --short HEAD)); gate commit for this queue" >> $Q
GATE=$(git rev-parse HEAD)

run() {  # id rung micro-batch tokens seed [--set overrides...]
  git diff --quiet $GATE HEAD -- model scripts costmodel || { echo "$(date -Is) ABORT: code changed since the gate" >> $Q; exit 1; }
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
run 172-l7-g4-screen L7-g4 4 1e9 0
echo "$(date -Is) QUEUE DONE" >> $Q
