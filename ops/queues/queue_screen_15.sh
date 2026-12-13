#!/usr/bin/env bash
# Queue screen-15 (2026-11-03, user: "yes, accept it, push, then continue"). ADR-053: L8, H17.
#   1. gate: ruff + the unit suite on current main, GPUs idle, the 040 table present; any failure aborts
#   2. 173-l8-screen  (L8: Wikipedia lead-sentence memory, k_m 32, expert width 704)  ≈ 10 h (rig 041)
#   3. wiki-lead evals (ADR-053 §7/§8): 110 (base), 173 with the usage probes, then the §10 compare
# launch: nohup /mnt/nvme/queue_screen_15.sh > /mnt/nvme/queue_screen_15.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_screen_15.log
P=/mnt/nvme/post_queue15
mkdir -p $P
echo "$(date -Is) armed (ADR-053)" >> $Q
nvidia-smi -L > /dev/null 2>&1 || { echo "$(date -Is) ABORT: nvidia-smi fails (driver mismatch?) — reboot first" >> $Q; exit 1; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "$(date -Is) ABORT: GPUs busy" >> $Q; exit 1; }
[ -s /mnt/nvme/memory/wiki-20231101-lead/manifest.json ] || { echo "$(date -Is) ABORT: no L8 table (run 040 first)" >> $Q; exit 1; }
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
evals() {  # ADR-053 §7/§8/§10 on GPU 0, GPUs otherwise idle
  echo "$(date -Is) START wiki-lead evals" >> $Q
  .venv/bin/python -m scripts.analysis.eval_wiki_lead --id 110-l5-screen > $P/eval_110.log 2>&1 \
    && .venv/bin/python -m scripts.analysis.eval_wiki_lead --id 173-l8-screen --probes > $P/eval_173.log 2>&1 \
    && .venv/bin/python -m scripts.analysis.eval_wiki_lead --compare 173-l8-screen 110-l5-screen > $P/compare.log 2>&1
  echo "$(date -Is) END wiki-lead evals exit $? verdict: $(grep -o '"verdict_h17": "[a-z]*"' $P/compare.log)" >> $Q
}
run 173-l8-screen L8 4 1e9 0 && evals
echo "$(date -Is) QUEUE DONE" >> $Q
