#!/usr/bin/env bash
# Queue medium-1 (2026-11-09, user: "Draft the ADR for H17 at medium and then start the queue"). ADR-061: H17 at medium.
#   1. gate: ruff + the unit suite on current main, GPUs idle, the 040 table, the encoder
#   2. 180-l5-medium     (L5-medium, width 1920, 7 B tokens, seed 0), then its wiki-lead eval (covered splits)
#   3. 181-l8b-pv-medium (L8b-pv-medium, width 1856), then its wiki-lead eval (probes + covered)
#   4. the compare 181 vs 180 (ADR-061 §6) -> experiments/181-l8b-pv-medium/wiki_lead_compare_vs_180.json
# micro-batches from rig 049; DDP (ADR-061 §3)
# launch: nohup /mnt/nvme/queue_medium_1.sh > /mnt/nvme/queue_medium_1.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_medium_1.log
P=/mnt/nvme/post_queue_medium1
MB_L5=${MB_L5:?set from rig 049}
MB_PV=${MB_PV:?set from rig 049}
mkdir -p $P
echo "$(date -Is) armed (ADR-061; mb L5 $MB_L5, L8b-pv $MB_PV)" >> $Q
nvidia-smi -L > /dev/null 2>&1 || { echo "$(date -Is) ABORT: nvidia-smi fails (driver mismatch?) — reboot first" >> $Q; exit 1; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "$(date -Is) ABORT: GPUs busy" >> $Q; exit 1; }
[ -s /mnt/nvme/memory/wiki-20231101-lead/manifest.json ] || { echo "$(date -Is) ABORT: no L8 table" >> $Q; exit 1; }
[ -s /mnt/nvme/memory/encoder/bge-base-en-v1.5/model.safetensors ] || { echo "$(date -Is) ABORT: no encoder" >> $Q; exit 1; }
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
ev() {  # id [extra flags]: wiki-lead with the covered splits
  local id=$1 n=${1%%-*}; shift
  echo "$(date -Is) START eval $id" >> $Q
  .venv/bin/python -m scripts.analysis.eval_wiki_lead --id $id --covered "$@" > $P/eval_$n.log 2>&1
  local rc=$?
  echo "$(date -Is) END eval $id exit $rc" >> $Q
  return $rc
}
run 180-l5-medium L5-medium $MB_L5 7e9 0 && ev 180-l5-medium
run 181-l8b-pv-medium L8b-pv-medium $MB_PV 7e9 0 && ev 181-l8b-pv-medium --probes \
  && [ -s experiments/180-l5-medium/wiki_lead.json ] \
  && { .venv/bin/python -m scripts.analysis.eval_wiki_lead --compare 181-l8b-pv-medium 180-l5-medium \
         --name wiki_lead_compare_vs_180.json > $P/compare_181.log 2>&1;
       echo "$(date -Is) compare exit $? verdict: $(grep -oE '"verdict_h17(_covered)?": "[a-z]*"' $P/compare_181.log | tr '\n' ' ')" >> $Q; }
echo "$(date -Is) QUEUE DONE" >> $Q
