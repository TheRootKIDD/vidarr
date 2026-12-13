#!/usr/bin/env bash
# Ladder restart after the 2026-09-11 power outage killed 109-l5-screen at step 170/1907.
# 109 stays as a partial record (its results.md says why it is not resumed); L5 reruns
# under a fresh id, then L5d. Same tokens, seed and micro-batch as queue_screen_2.sh.
# L0-L3 are done: 100 (L_ref 3.336), 106, 107, 108.
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_screen_3.log

for spec in "110-l5-screen L5 4" "111-l5d-screen L5d 4"; do
  set -- $spec; id=$1; rung=$2; mb=$3
  mkdir -p experiments/$id /mnt/nvme/ckpt/$id
  [ -e experiments/$id/ckpt ] || ln -s /mnt/nvme/ckpt/$id experiments/$id/ckpt
  echo "$(date -Is) START $id ($rung, mb $mb)" >> $Q
  .venv/bin/python -m scripts.train.train --rung $rung --id $id --tokens 1e9 \
    --micro-batch $mb --seed 0 > experiments/$id/train.log 2>&1
  rc=$?
  echo "$(date -Is) END $id exit $rc $(grep -c 'eval step' experiments/$id/train.log) evals; last: $(grep 'eval step' experiments/$id/train.log | tail -1)" >> $Q
  # A rung that dies takes the queue down with it: one feature at a time, so a later
  # rung's number is not interpretable without the earlier one.
  [ $rc -eq 0 ] || { echo "$(date -Is) QUEUE ABORTED at $id" >> $Q; exit $rc; }
done
echo "$(date -Is) QUEUE DONE" >> $Q
