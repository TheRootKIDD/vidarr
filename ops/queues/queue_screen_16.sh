#!/usr/bin/env bash
# Queue screen-16 (2026-11-04, user: "yes, accept it, push, then continue"). ADR-055: L8q, H17 / I40.
#   1. gate: ruff + the unit suite on current main, GPUs idle, the 040 table and the encoder present
#   2. 174-l8q-screen  (L8q: L8 + query-side retrieval loss, lambda_q 0.1, chunk 64)  ≈ 7.7 h (rig 043)
#   3. evals (ADR-055 §5/§6): wiki-lead of 174 with probes, the compare vs 110 (H17) and vs 173,
#      the 042 diagnostic plus the teacher-agreement probe on 174
# launch: nohup /mnt/nvme/queue_screen_16.sh > /mnt/nvme/queue_screen_16.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_screen_16.log
P=/mnt/nvme/post_queue16
mkdir -p $P
echo "$(date -Is) armed (ADR-055)" >> $Q
nvidia-smi -L > /dev/null 2>&1 || { echo "$(date -Is) ABORT: nvidia-smi fails (driver mismatch?) — reboot first" >> $Q; exit 1; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "$(date -Is) ABORT: GPUs busy" >> $Q; exit 1; }
[ -s /mnt/nvme/memory/wiki-20231101-lead/manifest.json ] || { echo "$(date -Is) ABORT: no L8 table (run 040 first)" >> $Q; exit 1; }
[ -s /mnt/nvme/memory/encoder/bge-base-en-v1.5/model.safetensors ] || { echo "$(date -Is) ABORT: no teacher encoder" >> $Q; exit 1; }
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
evals() {  # ADR-055 §5/§6 on GPU 0, GPUs otherwise idle; 110's and 173's wiki_lead.json exist
  echo "$(date -Is) START evals" >> $Q
  .venv/bin/python -m scripts.analysis.eval_wiki_lead --id 174-l8q-screen --probes > $P/eval_174.log 2>&1 \
    && .venv/bin/python -m scripts.analysis.eval_wiki_lead --compare 174-l8q-screen 110-l5-screen > $P/compare_110.log 2>&1 \
    && .venv/bin/python -m scripts.analysis.eval_wiki_lead --compare 174-l8q-screen 173-l8-screen > $P/compare_173.log 2>&1 \
    && .venv/bin/python -m scripts.analysis.probe_l8_lookup --id 174-l8q-screen --out 174-l8q-screen --teacher-windows 32 > $P/diag_174.log 2>&1
  local rc=$?
  echo "$(date -Is) END evals exit $rc verdict vs 110: $(grep -o '"verdict_h17": "[a-z]*"' $P/compare_110.log)" >> $Q
}
run 174-l8q-screen L8q 4 1e9 0 && evals
echo "$(date -Is) QUEUE DONE" >> $Q
