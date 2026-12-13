#!/usr/bin/env bash
# Queue small-13 (2026-11-25, user: "Go with your recommendations and queue them"). ADR-077/078/079.
# Waits for queue_screen_27 (ADR-083: 197 L8e; re-pointed 2026-11-26 from queue_screen_26), then:
#   1. gate: ruff + the unit suite, GPUs idle; any failure aborts the queue (no merge)
#   2. 205/206 L5d-segmean small pair (comparator, ADR-077 §1), ≈ 20.7 h each
#   3. 207/208 L5h jb1 small pair (ADR-077, H20), ≈ 20.9 h each
#   4. 209/210 L5g [F,S,S,S]x2 small pair (ADR-078, H21), ≈ 22.4 h each
#   5. probes on 205-210: copy probe, eval_context; probe_ksel on 209/210
#   6. 211/212 L5-ne128 EQB per step small pair (ADR-079, H26 clause 3), ≈ 44.7 h each
#   7. probe_routing on 211/212
# launch: nohup /mnt/nvme/queue_small_13.sh > /mnt/nvme/queue_small_13.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_small_13.log
P=/mnt/nvme/post_queue_small13
mkdir -p $P
echo "$(date -Is) armed; waiting for queue_screen_27 to finish" >> $Q
until grep -qE "^[^ ]+ QUEUE DONE$" /mnt/nvme/queue_screen_27.log 2>/dev/null; do sleep 120; done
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
lane() {  # gpu name cmd...: one probe on one card, logged
  local g=$1 name=$2; shift 2
  echo "$(date -Is) START gpu$g $name" >> $Q
  CUDA_VISIBLE_DEVICES=$g "$@" > $P/$name.log 2>&1
  local rc=$?
  echo "$(date -Is) END gpu$g $name exit $rc" >> $Q
}
PY=.venv/bin/python
run 205-l5d-segmean-small-s0 L5d 4 2.5e9 0
run 206-l5d-segmean-small-s1 L5d 4 2.5e9 1
run 207-l5h-jb1-small-s0 L5h-jb1 4 2.5e9 0
run 208-l5h-jb1-small-s1 L5h-jb1 4 2.5e9 1
run 209-l5g-fsss-small-s0 L5g-fsss 4 2.5e9 0
run 210-l5g-fsss-small-s1 L5g-fsss 4 2.5e9 1
IDS="205-l5d-segmean-small-s0 206-l5d-segmean-small-s1 207-l5h-jb1-small-s0 208-l5h-jb1-small-s1 209-l5g-fsss-small-s0 210-l5g-fsss-small-s1"
( for id in $IDS; do [ -e experiments/$id/summary.json ] && lane 0 copy_${id%%-*} $PY -m scripts.analysis.probe_copy --id $id --device cuda; done ) &
( for id in $IDS; do [ -e experiments/$id/summary.json ] && lane 1 ctx_${id%%-*} $PY -m scripts.analysis.eval_context --id $id --context 2048 --device cuda --batch 4; done ) &
( for id in 209-l5g-fsss-small-s0 210-l5g-fsss-small-s1; do [ -e experiments/$id/summary.json ] && lane 2 ksel_${id%%-*} $PY -m scripts.analysis.probe_ksel --id $id; done ) &
wait
run 211-eqb-step-ne128-small-s0 L5-ne128-eqb-step 4 2.5e9 0
run 212-eqb-step-ne128-small-s1 L5-ne128-eqb-step 4 2.5e9 1
g=0
for id in 211-eqb-step-ne128-small-s0 212-eqb-step-ne128-small-s1; do
  [ -e experiments/$id/summary.json ] && lane $g routing_${id%%-*} $PY -m scripts.analysis.probe_routing --id $id --device cuda --batches 32 &
  g=$((g+1))
done
wait
echo "$(date -Is) QUEUE DONE" >> $Q
