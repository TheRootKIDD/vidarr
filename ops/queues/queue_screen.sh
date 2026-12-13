#!/usr/bin/env bash
# Runs the ladder at `screen` one rung at a time after 100-l0-screen finishes.
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_screen.log
while pgrep -f "scripts.train.train --rung L0 --id 100-l0-screen" > /dev/null; do sleep 60; done
echo "$(date -Is) L0 finished" >> $Q
for spec in "101-l1-screen L1 2" "102-l2-screen L2 2" "103-l3-screen L3 2" "104-l5-screen L5 4" "105-l5d-screen L5d 4"; do
  set -- $spec; id=$1; rung=$2; mb=$3
  mkdir -p experiments/$id
  echo "$(date -Is) START $id ($rung, mb $mb)" >> $Q
  .venv/bin/python -m scripts.train.train --rung $rung --id $id --tokens 1e9 --micro-batch $mb --seed 0 > experiments/$id/train.log 2>&1
  echo "$(date -Is) END $id exit $? $(grep -c 'eval step' experiments/$id/train.log) evals; last: $(grep 'eval step' experiments/$id/train.log | tail -1)" >> $Q
done
echo "$(date -Is) QUEUE DONE" >> $Q
