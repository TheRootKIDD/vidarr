#!/usr/bin/env bash
# Queue small-11 (2026-11-05, user: "yes, accept it, push, then continue"). ADR-058: L8b small pair, H17.
#   1. gate: ruff + the unit suite on current main, GPUs idle, the 040 table, the encoder, rig 046's L5-pair files
#   2. 176-l8b-small-s0, then its wiki-lead eval (probes + covered)   ≈ 21 h
#   3. 177-l8b-small-s1, then its wiki-lead eval                       ≈ 21 h
#   4. the pair compare vs 132/133 (ADR-058 §3) -> experiments/177-l8b-small-s1/wiki_lead_compare_pair.json
# launch: nohup /mnt/nvme/queue_small_11.sh > /mnt/nvme/queue_small_11.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_small_11.log
P=/mnt/nvme/post_queue_small11
R=experiments/046-l5-small-wiki-lead
mkdir -p $P
echo "$(date -Is) armed (ADR-058)" >> $Q
nvidia-smi -L > /dev/null 2>&1 || { echo "$(date -Is) ABORT: nvidia-smi fails (driver mismatch?) — reboot first" >> $Q; exit 1; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "$(date -Is) ABORT: GPUs busy" >> $Q; exit 1; }
[ -s /mnt/nvme/memory/wiki-20231101-lead/manifest.json ] || { echo "$(date -Is) ABORT: no L8 table" >> $Q; exit 1; }
[ -s /mnt/nvme/memory/encoder/bge-base-en-v1.5/model.safetensors ] || { echo "$(date -Is) ABORT: no encoder" >> $Q; exit 1; }
[ -s $R/wiki_lead_132.json ] && [ -s $R/wiki_lead_133.json ] || { echo "$(date -Is) ABORT: no rig 046 files" >> $Q; exit 1; }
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
ev() {  # id base_id base_file: wiki-lead with probes + covered, then the per-seed compare
  local id=$1 n=${1%%-*}
  echo "$(date -Is) START eval $id" >> $Q
  .venv/bin/python -m scripts.analysis.eval_wiki_lead --id $id --probes --covered > $P/eval_$n.log 2>&1 \
    && .venv/bin/python -m scripts.analysis.eval_wiki_lead --compare $id $2 --base-file $3 \
         --name wiki_lead_compare_vs_${2%%-*}.json > $P/compare_$n.log 2>&1
  local rc=$?
  echo "$(date -Is) END eval $id exit $rc per-seed verdict vs $2: $(grep -o '"verdict_h17": "[a-z]*"' $P/compare_$n.log)" >> $Q
  return $rc
}
run 176-l8b-small-s0 L8b 4 2.5e9 0 && ev 176-l8b-small-s0 132-l5-small-s0 $R/wiki_lead_132.json
run 177-l8b-small-s1 L8b 4 2.5e9 1 && ev 177-l8b-small-s1 133-l5-small-s1 $R/wiki_lead_133.json \
  && { .venv/bin/python -m scripts.analysis.eval_wiki_lead --compare-pair 176-l8b-small-s0 177-l8b-small-s1 \
         132-l5-small-s0 133-l5-small-s1 --base-files $R/wiki_lead_132.json $R/wiki_lead_133.json > $P/compare_pair.log 2>&1;
       echo "$(date -Is) pair compare exit $? verdict: $(grep -o '"verdict_h17": "[a-z]*"' $P/compare_pair.log)" >> $Q; }
echo "$(date -Is) QUEUE DONE" >> $Q
