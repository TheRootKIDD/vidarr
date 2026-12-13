#!/usr/bin/env bash
# Queue small-6 (2026-09-25): pick-up after the pause of 2026-09-25 16:30. (1) L5-ne128 at `small`, seed 1,
# rerun from scratch as 142 (139 was killed at step 850 and is burnt) — completes H6's matched-arm pair with
# 138 (2.9588; comparator the L1 pair 2.8839, "matches" = |Δ| ≤ 2σ). ≈ 43 h at 16.4 k tok/s, 6.01 GiB.
# (2) L7b at `small`, two seeds, 143/144 (ex-140/141, never started) — H8's quality clause vs the L5 pair
# 3.0748 (T = 0.5 % = 0.0154). ≈ 15.7 h per seed at 44.9 k tok/s. Total ≈ 3.1 days.
# Run only with idle GPUs and a working `nvidia-smi`; launch: nohup /mnt/nvme/queue_small_6.sh > /mnt/nvme/queue_small_6.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_small_6.log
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
  [ $rc -eq 0 ] || echo "$(date -Is) $id FAILED, continuing" >> $Q
}

run 142-l5-ne128-small-s1 L5-ne128 4 2.5e9 1
run 143-l7b-small-s0 L7b 4 2.5e9 0
run 144-l7b-small-s1 L7b 4 2.5e9 1
echo "$(date -Is) QUEUE DONE" >> $Q
