#!/usr/bin/env bash
# Queue screen-21 (2026-11-18, user: "keep the experiments running"). ADR-069 (E-router-EQB).
# Waits for queue_screen_20 (ADR-068), then:
#   1. merges branch embla (no-op if already merged)
#   2. gate: ruff + the unit suite, GPUs idle; any failure aborts the queue
#   3. rig 051: 6-step DDP smokes of L5-ne128 and its two EQB arms (memory, step time); abort > 10 GiB
#   4. 190/191 EQB per iteration / per step at N_e = 8 (vs 110), 192/193 at N_e = 128 (vs 112)
#   5. 203-l5-balfix-screen (ADR-074, I43 control, vs 110)
#   6. probe_routing on 190-193 and 203 (GPU)
# launch: nohup /mnt/nvme/queue_screen_21.sh > /mnt/nvme/queue_screen_21.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_screen_21.log
P=/mnt/nvme/post_queue21
mkdir -p $P
echo "$(date -Is) armed; waiting for queue_screen_20 to finish" >> $Q
until grep -qE "^[^ ]+ QUEUE DONE$" /mnt/nvme/queue_screen_20.log 2>/dev/null; do sleep 120; done
sleep 120
nvidia-smi -L > /dev/null 2>&1 || { echo "$(date -Is) ABORT: nvidia-smi fails (driver mismatch?) — reboot first" >> $Q; exit 1; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "$(date -Is) ABORT: GPUs busy" >> $Q; exit 1; }
for try in 1 2 3; do
  [ -e .git/index.lock ] && sleep 60 || break
done
git merge --no-ff -m "chore: merge embla after queue_screen_20 (ADR-069 onward)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" embla >> $P/merge.log 2>&1 \
  || { echo "$(date -Is) ABORT: merge of embla failed (see $P/merge.log); run git merge --abort" >> $Q; exit 1; }
echo "$(date -Is) merged embla -> $(git rev-parse --short HEAD)" >> $Q
.venv/bin/ruff check model scripts tests sim costmodel > $P/gate.log 2>&1 || { echo "$(date -Is) ABORT: ruff fails (see $P/gate.log)" >> $Q; exit 1; }
.venv/bin/python -m pytest -q tests >> $P/gate.log 2>&1 || { echo "$(date -Is) ABORT: unit tests fail (see $P/gate.log)" >> $Q; exit 1; }
echo "$(date -Is) ruff + unit tests pass ($(git rev-parse --short HEAD)); gate commit for this queue" >> $Q
GATE=$(git rev-parse HEAD)
grep -q "def attention_reads" sim/params.py || { echo "$(date -Is) ABORT: sim attention counters missing (ADR-068, trap 9)" >> $Q; exit 1; }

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
lane() {  # gpu name cmd...: one probe on one card, logged
  local g=$1 name=$2; shift 2
  echo "$(date -Is) START gpu$g $name" >> $Q
  CUDA_VISIBLE_DEVICES=$g "$@" > $P/$name.log 2>&1
  local rc=$?
  echo "$(date -Is) END gpu$g $name exit $rc" >> $Q
}
# rig 051 (ADR-069 §3): smokes under DDP, micro-batch 4, 6 steps each
for arm in L5-ne128 L5-ne128-eqb-iter L5-ne128-eqb-step; do
  run 051-eqb-sizing/$arm $arm 4 3.2e6 0 --eval-every 1000 || { echo "$(date -Is) ABORT: smoke $arm failed" >> $Q; exit 1; }
  PEAK=$(python3 -c "import json;print(json.load(open('experiments/051-eqb-sizing/$arm/summary.json'))['final']['peak_gib'])")
  echo "$(date -Is) rig 051 $arm peak $PEAK GiB" >> $Q
  python3 -c "import sys; sys.exit(0 if $PEAK <= 10.0 else 1)" || { echo "$(date -Is) ABORT: $arm over 10 GiB per GPU" >> $Q; exit 1; }
done
run 190-eqb-iter-screen L5-eqb-iter 4 1e9 0
run 191-eqb-step-screen L5-eqb-step 4 1e9 0
run 192-eqb-iter-ne128-screen L5-ne128-eqb-iter 4 1e9 0
run 193-eqb-step-ne128-screen L5-ne128-eqb-step 4 1e9 0
run 203-l5-balfix-screen L5-balfix 4 1e9 0  # ADR-074 (I43): the controller fed every iteration
PY=.venv/bin/python
for g in 0 1 2 3; do
  id=$(echo 190-eqb-iter-screen 191-eqb-step-screen 192-eqb-iter-ne128-screen 193-eqb-step-ne128-screen | cut -d' ' -f$((g + 1)))
  lane $g routing_${id%%-*} $PY -m scripts.analysis.probe_routing --id $id --device cuda --batches 32 &
done
wait
lane 0 routing_203 $PY -m scripts.analysis.probe_routing --id 203-l5-balfix-screen --device cuda --batches 32
echo "$(date -Is) QUEUE DONE" >> $Q
