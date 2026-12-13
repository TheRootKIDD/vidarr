#!/usr/bin/env bash
# Queue screen-25 (2026-11-18, user: "keep the experiments running"). ADR-073 (L10b′).
# Waits for queue_screen_24 (ADR-072), then:
#   1. merges branch embla (no-op if already merged)
#   2. gate: ruff + the unit suite, GPUs idle; any failure aborts the queue
#   3. rig 053: post-training FP4 / INT4 rounding of 100 (L0) and 110 (L5), one card each
#   4. 199 L0 late QAT, 200 L0 QAT from 0, 201 L5 late QAT, 202 L5 QAT from 0
# launch: nohup /mnt/nvme/queue_screen_25.sh > /mnt/nvme/queue_screen_25.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_screen_25.log
P=/mnt/nvme/post_queue25
mkdir -p $P
echo "$(date -Is) armed; waiting for queue_screen_24 to finish" >> $Q
until grep -qE "^[^ ]+ QUEUE DONE$" /mnt/nvme/queue_screen_24.log 2>/dev/null; do sleep 120; done
sleep 120
nvidia-smi -L > /dev/null 2>&1 || { echo "$(date -Is) ABORT: nvidia-smi fails (driver mismatch?) — reboot first" >> $Q; exit 1; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "$(date -Is) ABORT: GPUs busy" >> $Q; exit 1; }
for try in 1 2 3; do
  [ -e .git/index.lock ] && sleep 60 || break
done
git merge --no-ff -m "chore: merge embla after queue_screen_24 (ADR-073 onward)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" embla >> $P/merge.log 2>&1 \
  || { echo "$(date -Is) ABORT: merge of embla failed (see $P/merge.log); run git merge --abort" >> $Q; exit 1; }
echo "$(date -Is) merged embla -> $(git rev-parse --short HEAD)" >> $Q
.venv/bin/ruff check model scripts tests sim costmodel > $P/gate.log 2>&1 || { echo "$(date -Is) ABORT: ruff fails (see $P/gate.log)" >> $Q; exit 1; }
.venv/bin/python -m pytest -q tests >> $P/gate.log 2>&1 || { echo "$(date -Is) ABORT: unit tests fail (see $P/gate.log)" >> $Q; exit 1; }
echo "$(date -Is) ruff + unit tests pass ($(git rev-parse --short HEAD)); gate commit for this queue" >> $Q
GATE=$(git rev-parse HEAD)
grep -q "def attention_reads" sim/params.py || { echo "$(date -Is) ABORT: sim attention counters missing (ADR-070 §4, trap 9)" >> $Q; exit 1; }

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
PY=.venv/bin/python
lane 0 quant_100 $PY -m scripts.analysis.probe_quant --id 100-l0-screen &
lane 1 quant_110 $PY -m scripts.analysis.probe_quant --id 110-l5-screen &
wait
run 199-l0-qat-late-screen L0-qat-late 4 1e9 0
run 200-l0-qat0-screen L0-qat0 4 1e9 0
run 201-l5-qat-late-screen L5-qat-late 4 1e9 0
run 202-l5-qat0-screen L5-qat0 4 1e9 0
echo "$(date -Is) QUEUE DONE" >> $Q
