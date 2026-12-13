#!/usr/bin/env bash
# Queue screen-13 (2026-11-01, user: "draft the sweep ADR and queue it"). ADR-045: L6 ponder-price sweep.
#   1. gate: ruff + the unit suite on current main, GPUs idle; any failure aborts the queue
#   2. 169-l6-lp01-screen  (L6, halting.ponder_cost 0.01)   ≈ 8.2 h
#      170-l6-lp03-screen  (L6, halting.ponder_cost 0.03)   ≈ 8.2 h
#   3. only if either arm's val_r_mean < 4 (ADR-045 §3):
#      171-l5d-r2-screen   (L5d fixed r = 2, d_ff 896)       ≈ 4 h
# launch: nohup /mnt/nvme/queue_screen_13.sh > /mnt/nvme/queue_screen_13.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_screen_13.log
P=/mnt/nvme/post_queue13
mkdir -p $P
echo "$(date -Is) armed (ADR-045)" >> $Q
nvidia-smi -L > /dev/null 2>&1 || { echo "$(date -Is) ABORT: nvidia-smi fails (driver mismatch?) — reboot first" >> $Q; exit 1; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "$(date -Is) ABORT: GPUs busy" >> $Q; exit 1; }
.venv/bin/ruff check model scripts tests sim > $P/gate.log 2>&1 || { echo "$(date -Is) ABORT: ruff fails (see $P/gate.log)" >> $Q; exit 1; }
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
  [ $rc -eq 0 ] || echo "$(date -Is) $id FAILED" >> $Q
}
rbar() {  # id -> val_r_mean from summary.json, or 99 if missing
  .venv/bin/python -c "import json,sys; print(json.load(open('experiments/$1/summary.json'))['final']['val_r_mean'])" 2>/dev/null || echo 99
}
run 169-l6-lp01-screen L6 4 1e9 0 --set halting.ponder_cost=0.01
run 170-l6-lp03-screen L6 4 1e9 0 --set halting.ponder_cost=0.03
R1=$(rbar 169-l6-lp01-screen); R2=$(rbar 170-l6-lp03-screen)
echo "$(date -Is) val_r_mean 169 = $R1, 170 = $R2" >> $Q
if .venv/bin/python -c "import sys; sys.exit(0 if min($R1, $R2) < 4 else 1)"; then
  echo "$(date -Is) ADR-045 §3 fires (an arm below r = 4): running the r = 2 control" >> $Q
  run 171-l5d-r2-screen L5d 4 1e9 0 --set middle.r_min=2 middle.r_max=2 experts.d_ff=896
else
  echo "$(date -Is) ADR-045 §3 does not fire; id 171 stays free" >> $Q
fi
echo "$(date -Is) QUEUE DONE" >> $Q
