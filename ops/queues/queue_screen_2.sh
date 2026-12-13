#!/usr/bin/env bash
# Ladder restart at `screen`, one rung at a time (docs/04, 2026-09-04 checklist step 5).
# Ids 101-105 are burnt: 101 was aborted mid-run on I23 and 102-105 were queued and
# cancelled, so this queue starts at 106 and never resumes a checkpoint -- the ladder
# is append-only and 101's throughput is invalid.
# L0 is already done (100-l0-screen, L_ref = 3.336 nats), so there is no wait loop.
# Launch only after the I23 acceptance soak passes.
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_screen_2.log

# Checkpoints go on the NVMe, not on /home: /home is SATA with btrfs zstd and was one
# of I22's suspects for the 18 h wall-clock against 4.28 h of timed steps. The repo
# still owns config.yaml, log.jsonl and results.md; only the heavy file moves.
for spec in "106-l1-screen L1 2" "107-l2-screen L2 2" "108-l3-screen L3 2" \
            "109-l5-screen L5 4" "110-l5d-screen L5d 4"; do
  set -- $spec; id=$1; rung=$2; mb=$3
  mkdir -p experiments/$id /mnt/nvme/ckpt/$id
  [ -e experiments/$id/ckpt ] || ln -s /mnt/nvme/ckpt/$id experiments/$id/ckpt
  echo "$(date -Is) START $id ($rung, mb $mb)" >> $Q
  .venv/bin/python -m scripts.train.train --rung $rung --id $id --tokens 1e9 \
    --micro-batch $mb --seed 0 > experiments/$id/train.log 2>&1
  rc=$?
  echo "$(date -Is) END $id exit $rc $(grep -c 'eval step' experiments/$id/train.log) evals; last: $(grep 'eval step' experiments/$id/train.log | tail -1)" >> $Q
  # A rung that dies takes the queue down with it: the ladder switches on one feature
  # at a time, so a later rung's number is not interpretable without the earlier one.
  [ $rc -eq 0 ] || { echo "$(date -Is) QUEUE ABORTED at $id" >> $Q; exit $rc; }
done
echo "$(date -Is) QUEUE DONE" >> $Q
