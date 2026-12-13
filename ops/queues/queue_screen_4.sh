#!/usr/bin/env bash
# Queue 4 (2026-09-12): the runs 110's result and I25/I27 put next, in order of information
# per GPU-hour. Waits for queue_screen_3 (111-l5d-screen) to finish before starting.
#   112 L5-ne128  H6's parameter-matched arm (193 M params, d_ff 448, k 4; ~19 h, 018)
#   113 L3-full   I27 #3: MTP heads trained on every position (mtp.subsample=1.0); micro-batch 1
#                 because three full logits passes at mb 2 would push L3's 8.8 GiB past the 10 GB cap
#   114 L5 r=4    I25 control: same model as 110 (d_ff pinned at 896 -- without the pin the
#   115 L5 r=12   budget solver would widen r=4 to 2496), only the depth changes
# L5e (H/L split) is not implemented in model/ yet and is not queued.
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_screen_4.log
echo "$(date -Is) waiting for queue_screen_3" >> $Q
until grep -q 'QUEUE DONE\|QUEUE ABORTED' /mnt/nvme/queue_screen_3.log; do sleep 60; done
grep -q 'QUEUE ABORTED' /mnt/nvme/queue_screen_3.log && { echo "$(date -Is) queue_screen_3 aborted; not starting" >> $Q; exit 1; }

run() {  # id rung micro-batch [--set overrides...]
  local id=$1 rung=$2 mb=$3; shift 3
  mkdir -p experiments/$id /mnt/nvme/ckpt/$id
  [ -e experiments/$id/ckpt ] || ln -s /mnt/nvme/ckpt/$id experiments/$id/ckpt
  echo "$(date -Is) START $id ($rung, mb $mb, $*)" >> $Q
  .venv/bin/python -m scripts.train.train --rung $rung --id $id --tokens 1e9 \
    --micro-batch $mb --seed 0 "$@" > experiments/$id/train.log 2>&1
  local rc=$?
  echo "$(date -Is) END $id exit $rc $(grep -c 'eval step' experiments/$id/train.log) evals; last: $(grep 'eval step' experiments/$id/train.log | tail -1)" >> $Q
  # These four are independent of each other (none is built on another), so a failure
  # skips that run and the queue continues -- unlike the ladder queues.
  [ $rc -eq 0 ] || echo "$(date -Is) $id FAILED, continuing" >> $Q
}

run 112-l5-ne128-screen L5-ne128 4
run 113-l3-full-screen  L3       1 --set mtp.subsample=1.0
run 114-l5-r4-screen    L5       4 --set middle.r_min=4 middle.r_max=4 experts.d_ff=896
run 115-l5-r12-screen   L5       4 --set middle.r_min=12 middle.r_max=12 experts.d_ff=896
echo "$(date -Is) QUEUE DONE" >> $Q
