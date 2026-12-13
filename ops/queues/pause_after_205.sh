#!/usr/bin/env bash
# 2026-11-27 16:50, user: "Pause the queue after the current element". queue_small_13.sh (pid 289627) is
# SIGSTOPped so it cannot start 206; 205's trainer (pid 317460) runs on. When it exits, log its END line the way
# the queue would, mark the pause, and remove the stopped queue script. 206 is never started (id stays free).
# Same method as pause_after_143.sh. queue_small_14's waiter (pid 289628) is left armed; it cannot fire.
Q=289627; P=317460; L=/mnt/nvme/queue_small_13.log; T=/home/rootkidd/Projects/vidarr/experiments/205-l5d-segmean-small-s0/train.log
while [ -e /proc/$P ] && [ "$(awk '{print $3}' /proc/$P/stat)" != Z ]; do sleep 30; done
rc=$(awk '{print $NF}' /proc/$P/stat 2>/dev/null); rc=$(( ${rc:-256} >> 8 ))
echo "$(date -Is) END 205-l5d-segmean-small-s0 exit $rc $(grep -c 'eval step' $T) evals; last: $(grep 'eval step' $T | tail -1)" >> $L
kill -9 $Q
echo "$(date -Is) PAUSED on the user's request after 205; 206-l5d-segmean-small-s1 not started (id free); queue script removed" >> $L
