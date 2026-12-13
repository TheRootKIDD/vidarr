#!/usr/bin/env bash
# Queue screen-27 (2026-11-26, user: "Go with your recommendations and queue them"). ADR-083 (I45 option a).
# Waits for queue_screen_26 (ADR-076), then:
#   1. gate: ruff + the unit suite, GPUs idle; any failure aborts the queue (no merge)
#   2. 197-l8e-screen (vs 110), host-placed as built (ADR-071); the step-time gate of ADR-071 §4 is
#      waived for this run by ADR-083 (rig 052: 1.60x L5's step, 4.62 GiB); ≈ 9.2 h
#      host RAM is sampled once a minute into post_queue27/host_ram.log (ADR-071 §4's peak host RAM)
#   3. wiki-lead (covered splits) of 110 and 197, and the compare 197 vs 110
# queue_small_13 waits on this queue's log (re-pointed 2026-11-26).
# launch: nohup /mnt/nvme/queue_screen_27.sh > /mnt/nvme/queue_screen_27.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_screen_27.log
P=/mnt/nvme/post_queue27
mkdir -p $P
echo "$(date -Is) armed; waiting for queue_screen_26 to finish" >> $Q
until grep -qE "^[^ ]+ QUEUE DONE$" /mnt/nvme/queue_screen_26.log 2>/dev/null; do sleep 120; done
sleep 120
nvidia-smi -L > /dev/null 2>&1 || { echo "$(date -Is) ABORT: nvidia-smi fails (driver mismatch?) — reboot first" >> $Q; exit 1; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "$(date -Is) ABORT: GPUs busy" >> $Q; exit 1; }
.venv/bin/ruff check model scripts tests sim costmodel > $P/gate.log 2>&1 || { echo "$(date -Is) ABORT: ruff fails (see $P/gate.log)" >> $Q; exit 1; }
.venv/bin/python -m pytest -q tests >> $P/gate.log 2>&1 || { echo "$(date -Is) ABORT: unit tests fail (see $P/gate.log)" >> $Q; exit 1; }
echo "$(date -Is) ruff + unit tests pass ($(git rev-parse --short HEAD)); gate commit for this queue" >> $Q
GATE=$(git rev-parse HEAD)

run() {  # id rung micro-batch tokens seed [--set overrides...]
  git diff --quiet $GATE HEAD -- model scripts costmodel || { echo "$(date -Is) ABORT: code changed since the gate" >> $Q; exit 1; }
  local id=$1 rung=$2 mb=$3 tok=$4 seed=$5; shift 5
  mkdir -p experiments/$id /mnt/nvme/ckpt/$id
  [ -e experiments/$id/ckpt ] || ln -s /mnt/nvme/ckpt/$id experiments/$id/ckpt
  echo "$(date -Is) START $id ($rung, mb $mb, tokens $tok, seed $seed, $*)" >> $Q
  .venv/bin/python -m scripts.train.train --rung $rung --id $id --tokens $tok \
    --micro-batch $mb --seed $seed "$@" > experiments/$id/train.log 2>&1
  local rc=$?
  echo "$(date -Is) END $id exit $rc $(grep -c 'eval step' experiments/$id/train.log) evals; last: $(grep 'eval step' experiments/$id/train.log | tail -1)" >> $Q
  [ $rc -eq 0 ] || { echo "$(date -Is) $id FAILED" >> $Q; return 1; }
}
( while sleep 60; do echo "$(date -Is) $(free -m | awk '/^Mem:/{print "used_mib " $3 " shared_mib " $5 " avail_mib " $7}')"; done ) > $P/host_ram.log 2>&1 &
RAM=$!
run 197-l8e-screen L8e 4 1e9 0
RC=$?
kill $RAM 2>/dev/null
echo "$(date -Is) host RAM during 197: peak used $(awk '{if($3>m)m=$3}END{print m}' $P/host_ram.log) MiB, peak shared $(awk '{if($5>m)m=$5}END{print m}' $P/host_ram.log) MiB" >> $Q
if [ $RC -eq 0 ]; then
  PY=.venv/bin/python
  CUDA_VISIBLE_DEVICES=0 $PY -m scripts.analysis.eval_wiki_lead --id 110-l5-screen --covered --out experiments/110-l5-screen/wiki_lead_covered.json > $P/wiki_110.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 $PY -m scripts.analysis.eval_wiki_lead --id 197-l8e-screen --covered > $P/wiki_197.log 2>&1 &
  wait
  $PY -m scripts.analysis.eval_wiki_lead --compare 197-l8e-screen 110-l5-screen \
    --base-file experiments/110-l5-screen/wiki_lead_covered.json --name wiki_lead_compare_vs_110.json > $P/compare_197.log 2>&1
  echo "$(date -Is) compare exit $?" >> $Q
fi
echo "$(date -Is) QUEUE DONE" >> $Q
