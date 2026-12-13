#!/usr/bin/env bash
# Queue screen-9 (2026-10-15): waits for queue_screen_8 (152 L3b, 153 L5-pm), then:
#   031-ctx8k-sizing  rerun of the rig probe with the expert width pinned at 896 (ADR-037 amendment
#                     2026-10-15); the first attempt (00:02) failed at config time, its logs are kept
#                     as train.attempt1.log
#   154/155 L5e small pair (ADR-031: 151 beat L5 by 3.6x 4 sigma), seeds 0/1, 2.5 B tokens, ≈ 2 x 14.7 h
# No unit gate: the tree is unchanged since queue_screen_8's gate passed (36257dc); only docs/experiments.
# The L5d-8k pair is NOT queued: it launches after 031 is read (≤ 10 GB per GPU).
# launch: nohup /mnt/nvme/queue_screen_9.sh > /mnt/nvme/queue_screen_9.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_screen_9.log
until grep -q "QUEUE DONE" /mnt/nvme/queue_screen_8.log 2>/dev/null; do sleep 120; done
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

probe() {  # name rung — ADR-037 sizing at context 8192, d_ff pinned at 896
  local d=/mnt/nvme/ckpt/031-ctx8k-sizing/$1  # off-repo: smoke runs save a checkpoint
  mkdir -p $d
  [ -e $d/train.log ] && [ ! -e $d/train.attempt1.log ] && mv $d/train.log $d/train.attempt1.log
  echo "$(date -Is) START 031 $1 ($2, ctx 8192, d_ff 896, mb 1, 3 smoke steps)" >> $Q
  .venv/bin/python -m scripts.train.train --rung $2 --id 031-ctx8k-sizing-$1 --tokens 1e9 \
    --micro-batch 1 --seed 0 --smoke-steps 3 --out-dir $d --set context=8192 experts.d_ff=896 \
    > $d/train.log 2>&1
  local rc=$?
  echo "$(date -Is) END 031 $1 exit $rc $(grep -c 'step ' $d/train.log) step lines" >> $Q
}
probe l5 L5
probe l5d L5d

run 154-l5e-small-s0 L5e 4 2.5e9 0
run 155-l5e-small-s1 L5e 4 2.5e9 1
echo "$(date -Is) QUEUE DONE" >> $Q
