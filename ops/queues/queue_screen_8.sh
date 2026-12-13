#!/usr/bin/env bash
# Queue screen-8 (2026-10-14): Phase 1 leftovers drafted under ADR-034..037. Waits for queue_small_8
# (L5c pair 149/150), then gates on ruff + the unit suite (no DDP live, CPU free), then:
#   031-ctx8k-sizing  rig probe, 3 smoke steps each of L5 and L5d at context 8192, mb 1 (ADR-037)
#   151 L5e screen (ADR-034), 152 L3b screen (ADR-036, mb 2 as L3), 153 L5-pm screen (ADR-035, ≈ 20 h)
# The L5d-8k pair itself is NOT queued: it launches after 031 is read (≤ 10 GB per GPU).
# launch: nohup /mnt/nvme/queue_screen_8.sh > /mnt/nvme/queue_screen_8.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_screen_8.log
until grep -q "QUEUE DONE" /mnt/nvme/queue_small_8.log 2>/dev/null; do sleep 120; done
.venv/bin/ruff check model tests > /mnt/nvme/queue_screen_8.pytest 2>&1 || { echo "$(date -Is) ABORT: ruff fails (see queue_screen_8.pytest)" >> $Q; exit 1; }
.venv/bin/python -m pytest -q tests >> /mnt/nvme/queue_screen_8.pytest 2>&1 || { echo "$(date -Is) ABORT: unit tests fail (see queue_screen_8.pytest)" >> $Q; exit 1; }
echo "$(date -Is) ruff + unit tests pass ($(git rev-parse --short HEAD))" >> $Q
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

probe() {  # name rung — ADR-037 sizing at context 8192
  local d=/mnt/nvme/ckpt/031-ctx8k-sizing/$1  # off-repo: smoke runs save a checkpoint
  mkdir -p $d
  echo "$(date -Is) START 031 $1 ($2, ctx 8192, mb 1, 3 smoke steps)" >> $Q
  .venv/bin/python -m scripts.train.train --rung $2 --id 031-ctx8k-sizing-$1 --tokens 1e9 \
    --micro-batch 1 --seed 0 --smoke-steps 3 --out-dir $d --set context=8192 > $d/train.log 2>&1
  local rc=$?
  echo "$(date -Is) END 031 $1 exit $rc $(grep -c 'step ' $d/train.log) step lines" >> $Q
}
probe l5 L5
probe l5d L5d

run 151-l5e-screen L5e 4 1e9 0
run 152-l3b-screen L3b 2 1e9 0
run 153-l5-pm-screen L5-pm 4 1e9 0
echo "$(date -Is) QUEUE DONE" >> $Q
