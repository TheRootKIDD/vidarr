#!/usr/bin/env bash
# 2026-10-02 18:40, user: "pause when the current is done". queue_small_6.sh (pid 3599) is SIGSTOPped so it
# cannot start 144; 143's trainer (pid 56799) runs on. When it exits, log its END line the way the queue
# would, mark the pause, and remove the stopped queue script. 144 is never started (id stays free).
Q=3599; P=56799; L=/mnt/nvme/queue_small_6.log; T=/home/rootkidd/Projects/vidarr/experiments/143-l7b-small-s0/train.log
while [ -e /proc/$P ] && [ "$(awk '{print $3}' /proc/$P/stat)" != Z ]; do sleep 30; done
rc=$(awk '{print $NF}' /proc/$P/stat 2>/dev/null); rc=$(( ${rc:-256} >> 8 ))
echo "$(date -Is) END 143-l7b-small-s0 exit $rc $(grep -c 'eval step' $T) evals; last: $(grep 'eval step' $T | tail -1)" >> $L
kill -9 $Q
echo "$(date -Is) PAUSED on the user's request after 143; 144-l7b-small-s1 not started (id free); queue script removed" >> $L
