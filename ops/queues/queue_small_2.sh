#!/usr/bin/env bash
# Queue small-2 (2026-09-16): queue_small_1 minus the L0 pair (116/117 done) and with 118 (killed
# at step 390 for a power outage) rerun as 130. Otherwise identical: see queue_small_1.sh.
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_small_2.log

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

run 130-l1-small-s0  L1  2 2.5e9 0
run 119-l1-small-s1  L1  2 2.5e9 1
run 120-l2-small-s0  L2  2 2.5e9 0
run 121-l2-small-s1  L2  2 2.5e9 1
run 122-l3-small-s0  L3  2 2.5e9 0
run 123-l3-small-s1  L3  2 2.5e9 1
run 124-l5-small-s0  L5  4 2.5e9 0
run 125-l5-small-s1  L5  4 2.5e9 1
run 126-l5d-small-s0 L5d 4 2.5e9 0
run 127-l5d-small-s1 L5d 4 2.5e9 1
run 128-l5-noej-screen L5-noej 4 1e9 0
run 129-l7b-screen     L7b     4 1e9 0
echo "$(date -Is) QUEUE DONE" >> $Q
