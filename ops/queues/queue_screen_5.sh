#!/usr/bin/env bash
# Queue screen-5 (2026-10-10): first Phase 1 leftover under ADR-031 — L5-ne1 at `screen`, the N_e = 1 point of the L5 row (dense recurrent block). Preset exists; ≈ 6 h.
# launch: nohup /mnt/nvme/queue_screen_5.sh > /mnt/nvme/queue_screen_5.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_screen_5.log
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

run 145-l5-ne1-screen L5-ne1 4 1e9 0
echo "$(date -Is) QUEUE DONE" >> $Q
