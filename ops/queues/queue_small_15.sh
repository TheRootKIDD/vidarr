#!/usr/bin/env bash
# Queue small-15 (2026-12-02, user: "Go with your recommendations and queue them"). ADR-087.
# Waits for queue_screen_28 (which merged l8e-updater and ran rig 055), then:
#   1. gate: ruff + the unit suite, GPUs idle; any failure aborts the queue (no merge)
#   2. only if post_queue28/l8e_gate says PASS (ADR-087 §3/§4; nothing is waived on FAIL):
#      218/219 L8e small pair vs the L5 pair 132/133 (H24), host RAM sampled once a minute
#   3. wiki-lead (covered splits) of 218, 219, 132, 133 and the pair compare
# launch: nohup /mnt/nvme/queue_small_15.sh > /mnt/nvme/queue_small_15.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_small_15.log
P=/mnt/nvme/post_queue_small15
mkdir -p $P
echo "$(date -Is) armed; waiting for queue_screen_28 to finish" >> $Q
until grep -qE "^[^ ]+ QUEUE DONE$" /mnt/nvme/queue_screen_28.log 2>/dev/null; do sleep 120; done
sleep 120
nvidia-smi -L > /dev/null 2>&1 || { echo "$(date -Is) ABORT: nvidia-smi fails (driver mismatch?) — reboot first" >> $Q; exit 1; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "$(date -Is) ABORT: GPUs busy" >> $Q; exit 1; }
G=$(cat /mnt/nvme/post_queue28/l8e_gate 2>/dev/null || echo MISSING)
if [ "$G" != PASS ]; then
  echo "$(date -Is) SKIP L8e pair: rig 055 gate is $G, not PASS (ADR-087 §4: the pair does not run, nothing is waived; I46 returns to the user)" >> $Q
  echo "$(date -Is) QUEUE DONE" >> $Q
  exit 0
fi
.venv/bin/ruff check model scripts tests sim costmodel > $P/gate.log 2>&1 || { echo "$(date -Is) ABORT: ruff fails (see $P/gate.log)" >> $Q; exit 1; }
.venv/bin/python -m pytest -q tests >> $P/gate.log 2>&1 || { echo "$(date -Is) ABORT: unit tests fail (see $P/gate.log)" >> $Q; exit 1; }
echo "$(date -Is) ruff + unit tests pass ($(git rev-parse --short HEAD)); gate commit for this queue" >> $Q
GATE=$(git rev-parse HEAD)
PY=.venv/bin/python

run() {  # id rung micro-batch tokens seed [--set overrides...]
  git diff --quiet $GATE HEAD -- model scripts costmodel || { echo "$(date -Is) ABORT: code changed since the gate" >> $Q; exit 1; }
  local id=$1 rung=$2 mb=$3 tok=$4 seed=$5; shift 5
  mkdir -p experiments/$id /mnt/nvme/ckpt/$id
  [ -e experiments/$id/ckpt ] || ln -s /mnt/nvme/ckpt/$id experiments/$id/ckpt
  echo "$(date -Is) START $id ($rung, mb $mb, tokens $tok, seed $seed, $*)" >> $Q
  $PY -m scripts.train.train --rung $rung --id $id --tokens $tok \
    --micro-batch $mb --seed $seed "$@" > experiments/$id/train.log 2>&1
  local rc=$?
  echo "$(date -Is) END $id exit $rc $(grep -c 'eval step' experiments/$id/train.log) evals; last: $(grep 'eval step' experiments/$id/train.log | tail -1)" >> $Q
  [ $rc -eq 0 ] || { echo "$(date -Is) $id FAILED" >> $Q; return 1; }
}
pair_run() {  # id seed: one L8e run with the host RAM sampler beside it
  local id=$1 seed=$2 n=${1%%-*}
  ( while sleep 60; do echo "$(date -Is) $(free -m | awk '/^Mem:/{print "used_mib " $3 " shared_mib " $5 " avail_mib " $7}')"; done ) > $P/host_ram_$n.log 2>&1 &
  local ram=$!
  run $id L8e 4 2.5e9 $seed
  local rc=$?
  kill $ram 2>/dev/null
  echo "$(date -Is) host RAM during $n: peak used $(awk '{if($3>m)m=$3}END{print m}' $P/host_ram_$n.log) MiB, peak shared $(awk '{if($5>m)m=$5}END{print m}' $P/host_ram_$n.log) MiB" >> $Q
  return $rc
}
pair_run 218-l8e-small-s0 0
pair_run 219-l8e-small-s1 1
if [ -e experiments/218-l8e-small-s0/summary.json ] && [ -e experiments/219-l8e-small-s1/summary.json ]; then
  CUDA_VISIBLE_DEVICES=0 $PY -m scripts.analysis.eval_wiki_lead --id 218-l8e-small-s0 --covered > $P/wiki_218.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 $PY -m scripts.analysis.eval_wiki_lead --id 219-l8e-small-s1 --covered > $P/wiki_219.log 2>&1 &
  CUDA_VISIBLE_DEVICES=2 $PY -m scripts.analysis.eval_wiki_lead --id 132-l5-small-s0 --covered --out $P/wiki_lead_covered_132.json > $P/wiki_132.log 2>&1 &
  CUDA_VISIBLE_DEVICES=3 $PY -m scripts.analysis.eval_wiki_lead --id 133-l5-small-s1 --covered --out $P/wiki_lead_covered_133.json > $P/wiki_133.log 2>&1 &
  wait
  echo "$(date -Is) wiki-lead evals done" >> $Q
  $PY -m scripts.analysis.eval_wiki_lead --compare-pair 218-l8e-small-s0 219-l8e-small-s1 132-l5-small-s0 133-l5-small-s1 \
    --base-files $P/wiki_lead_covered_132.json $P/wiki_lead_covered_133.json > $P/compare_pair.log 2>&1
  echo "$(date -Is) pair compare exit $?" >> $Q
fi
echo "$(date -Is) QUEUE DONE" >> $Q
