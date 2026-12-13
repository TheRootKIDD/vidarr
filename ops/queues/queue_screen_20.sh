#!/usr/bin/env bash
# Queue screen-20 (2026-11-18, user: "keep the experiments running"). ADR-068 (L9-relu2).
# Waits for queue_screen_19 (ADR-067), then:
#   1. merges branch embla (no-op if already merged)
#   2. gate: ruff + the unit suite, GPUs idle; any failure aborts the queue
#   3. base by ADR-066 §7: L5d-nope unless 182 is > 4σ worse than 162 (then rope_scope all)
#   4. 188-l9-2b-screen (two-branch softmax control), 189-l9-relu2-screen, ≈ 8.5 h each
#   5. post-run evals on idle GPUs: probe_relu2 (189), copy probe and eval_context (188, 189)
# launch: nohup /mnt/nvme/queue_screen_20.sh > /mnt/nvme/queue_screen_20.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_screen_20.log
P=/mnt/nvme/post_queue20
mkdir -p $P
echo "$(date -Is) armed; waiting for queue_screen_19 to finish" >> $Q
until grep -qE "^[^ ]+ QUEUE DONE$" /mnt/nvme/queue_screen_19.log 2>/dev/null; do sleep 120; done
sleep 120
nvidia-smi -L > /dev/null 2>&1 || { echo "$(date -Is) ABORT: nvidia-smi fails (driver mismatch?) — reboot first" >> $Q; exit 1; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "$(date -Is) ABORT: GPUs busy" >> $Q; exit 1; }
for try in 1 2 3; do
  [ -e .git/index.lock ] && sleep 60 || break
done
git merge --no-ff -m "chore: merge embla after queue_screen_19 (ADR-068 onward)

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
L182=$(python3 -c "import json;print(json.load(open('experiments/204-l5d-nope-screen/summary.json'))['final']['val_loss'])" 2>/dev/null)
BASE=""
if [ -z "$L182" ]; then
  echo "$(date -Is) ABORT: no 204 (rerun of 182) result to choose the base (ADR-066 §7)" >> $Q; exit 1
fi
if python3 -c "import sys; sys.exit(0 if $L182 > 3.3443 + 0.0119 else 1)"; then
  BASE="--set attention.rope_scope=all"
  echo "$(date -Is) 204 (rerun of 182) = $L182 > 162 + 4σ: L9 arms on L5d (rope_scope all), ADR-066 §7" >> $Q
else
  echo "$(date -Is) 204 (rerun of 182) = $L182: L9 arms on L5d-nope (ADR-068 base)" >> $Q
fi
run 188-l9-2b-screen L9-2b 4 1e9 0 $BASE
run 189-l9-relu2-screen L9-relu2 4 1e9 0 $BASE
PY=.venv/bin/python
lane 0 relu2_189 $PY -m scripts.analysis.probe_relu2 --id 189-l9-relu2-screen &
( for id in 188-l9-2b-screen 189-l9-relu2-screen; do
    lane 1 copy_${id%%-*} $PY -m scripts.analysis.probe_copy --id $id --device cuda; done ) &
( for id in 188-l9-2b-screen 189-l9-relu2-screen; do
    lane 2 ctx_${id%%-*} $PY -m scripts.analysis.eval_context --id $id --context 2048 --device cuda --batch 4; done ) &
wait
echo "$(date -Is) QUEUE DONE" >> $Q
