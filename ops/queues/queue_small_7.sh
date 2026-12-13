#!/usr/bin/env bash
# Queue small-7 (2026-10-09): pick-up after the pause of 2026-10-03 00:30. One run: L7b at `small`, seed 1,
# as 144 (reserved, never started) — completes H8's pair with 143 (3.0943) vs the L5 pair 3.0748 under
# ADR-013 (T = 2σ = 0.0057, weakens above 4σ = 0.0113). ≈ 15.7 h at 45 k tok/s. User: pause after this job,
# so the queue ends here; post_queue6 probes are NOT chained behind it.
# launch: nohup /mnt/nvme/queue_small_7.sh > /mnt/nvme/queue_small_7.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_small_7.log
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

run 144-l7b-small-s1 L7b 4 2.5e9 1
echo "$(date -Is) QUEUE DONE — PAUSED per the user's request (2026-10-09: pause after the next job)" >> $Q
