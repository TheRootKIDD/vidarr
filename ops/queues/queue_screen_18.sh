#!/usr/bin/env bash
# Queue screen-18 (2026-11-18, user: "Accept them all, in the handoff's order" / "keep the experiments
# running"). ADR-066 (L5d-nope). Waits for queue_medium_1 (181 + its eval + compare), then:
#   1. merges branch embla (ADR-066 code: rope_scope, probe_copy, probe_g_recall)
#   2. gate: ruff + the unit suite, GPUs idle; any failure aborts the queue
#   3. 182-l5d-nope-screen      (rope_scope local)  ≈ 8.3 h
#      183-l5d-nope-all-screen  (rope_scope none)   ≈ 8.3 h
#   4. post-run evals on idle GPUs, one lane per card (ADR-066 §2, §6; rig 050 = the recall probe)
# launch: nohup /mnt/nvme/queue_screen_18.sh > /mnt/nvme/queue_screen_18.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_screen_18.log
P=/mnt/nvme/post_queue18
mkdir -p $P
echo "$(date -Is) armed; waiting for queue_medium_1 QUEUE DONE" >> $Q
until grep -q "QUEUE DONE" /mnt/nvme/queue_medium_1.log 2>/dev/null; do sleep 120; done
sleep 300  # let the 181 write-up commit land first (no index-lock race)
nvidia-smi -L > /dev/null 2>&1 || { echo "$(date -Is) ABORT: nvidia-smi fails (driver mismatch?) — reboot first" >> $Q; exit 1; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "$(date -Is) ABORT: GPUs busy" >> $Q; exit 1; }
for try in 1 2 3; do
  [ -e .git/index.lock ] && sleep 60 || break
done
git merge --no-ff -m "chore: merge embla (ADR-066 L5d-nope: rope_scope, probe_copy, probe_g_recall) after queue_medium_1

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" embla >> $P/merge.log 2>&1 \
  || { echo "$(date -Is) ABORT: merge of embla failed (see $P/merge.log); run git merge --abort" >> $Q; exit 1; }
echo "$(date -Is) merged embla -> $(git rev-parse --short HEAD)" >> $Q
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
lane() {  # gpu name cmd...: one probe on one card, logged
  local g=$1 name=$2; shift 2
  echo "$(date -Is) START gpu$g $name" >> $Q
  CUDA_VISIBLE_DEVICES=$g "$@" > $P/$name.log 2>&1
  local rc=$?
  echo "$(date -Is) END gpu$g $name exit $rc" >> $Q
}
run 182-l5d-nope-screen L5d-nope 4 1e9 0
run 183-l5d-nope-all-screen L5d-nope-all 4 1e9 0
PY=.venv/bin/python
( for id in 162-l5d-segmean-screen 182-l5d-nope-screen 183-l5d-nope-all-screen; do
    lane 0 copy_${id%%-*} $PY -m scripts.analysis.probe_copy --id $id --device cuda; done ) &
( for id in 162-l5d-segmean-screen 182-l5d-nope-screen 183-l5d-nope-all-screen; do
    lane 1 ctx_${id%%-*} $PY -m scripts.analysis.eval_context --id $id --context 2048 --device cuda --batch 4; done ) &
( for id in 162-l5d-segmean-screen 182-l5d-nope-screen; do
    lane 2 recall2k_${id%%-*} $PY -m scripts.analysis.probe_g_recall --id $id --context 2048; done ) &
( for id in 162-l5d-segmean-screen 182-l5d-nope-screen; do
    lane 3 recall8k_${id%%-*} $PY -m scripts.analysis.probe_g_recall --id $id --context 8192 --windows 64; done ) &
wait
echo "$(date -Is) QUEUE DONE" >> $Q
