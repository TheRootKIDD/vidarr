#!/usr/bin/env bash
# Queue small-10 (2026-10-18): waits for queue_screen_10 (158/159 L5d-8k pair + probes), then
#   160/161 the L5-pm small pair (ADR-035 §2; I29's H6 verdict vs the L1 pair 2.8839), seeds 0/1, 2.5 B tokens,
#   mb 4 as at screen (153: 7.56 GiB, 11.26 k tok/s) → ≈ 2 x 62 h. 153 is the finished screen of this config.
# No unit gate: aborts instead if model/, scripts/ or costmodel/ changed since the gate at 36257dc.
# launch: nohup /mnt/nvme/queue_small_10.sh > /mnt/nvme/queue_small_10.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_small_10.log
until grep -q "QUEUE DONE" /mnt/nvme/queue_screen_10.log 2>/dev/null; do sleep 120; done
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
run 160-l5-pm-small-s0 L5-pm 4 2.5e9 0
run 161-l5-pm-small-s1 L5-pm 4 2.5e9 1
echo "$(date -Is) QUEUE DONE" >> $Q
