#!/usr/bin/env bash
# Queue screen-26 (2026-11-19, user: "And fit b after the Embla chain" / "Accept both, push, then
# build it on a branch"). ADR-076 (I44 option (b)): rig 054-l8b-unknown-facts. No training.
# Waits for queue_screen_25 (ADR-073, the end of the Embla chain), then:
#   1. merges branch i44b (build_unknown_facts, eval_unknown_facts, tests)
#   2. gate: ruff + the unit suite, GPUs idle; any failure aborts the queue
#   3. builds the pool and its table rows (all GPUs for the encoder, ≈ 5 min)
#   4. scores 178/179/181 (t0 and hold) and 132/133/180 (t0) on real and renamed, one lane per card
#   5. the report with ADR-076 §4's reading -> experiments/054-l8b-unknown-facts/report.json
# launch: nohup /mnt/nvme/queue_screen_26.sh > /mnt/nvme/queue_screen_26.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_screen_26.log
P=/mnt/nvme/post_queue26
X=experiments/054-l8b-unknown-facts
mkdir -p $P
echo "$(date -Is) armed; waiting for queue_screen_25 to finish" >> $Q
until grep -qE "^[^ ]+ QUEUE DONE$" /mnt/nvme/queue_screen_25.log 2>/dev/null; do sleep 120; done
sleep 120
nvidia-smi -L > /dev/null 2>&1 || { echo "$(date -Is) ABORT: nvidia-smi fails (driver mismatch?) — reboot first" >> $Q; exit 1; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "$(date -Is) ABORT: GPUs busy" >> $Q; exit 1; }
for try in 1 2 3; do
  [ -e .git/index.lock ] && sleep 60 || break
done
git merge --no-ff -m "chore: merge i44b after queue_screen_25 (ADR-076: rig 054 unknown-facts probe)

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" i44b >> $P/merge.log 2>&1 \
  || { echo "$(date -Is) ABORT: merge of i44b failed (see $P/merge.log); run git merge --abort" >> $Q; exit 1; }
echo "$(date -Is) merged i44b -> $(git rev-parse --short HEAD)" >> $Q
.venv/bin/ruff check model scripts tests sim costmodel > $P/gate.log 2>&1 || { echo "$(date -Is) ABORT: ruff fails (see $P/gate.log)" >> $Q; exit 1; }
.venv/bin/python -m pytest -q tests >> $P/gate.log 2>&1 || { echo "$(date -Is) ABORT: unit tests fail (see $P/gate.log)" >> $Q; exit 1; }
echo "$(date -Is) ruff + unit tests pass ($(git rev-parse --short HEAD)); gate commit for this queue" >> $Q
lane() {  # gpu name cmd...: one probe on one card, logged
  local g=$1 name=$2; shift 2
  echo "$(date -Is) START gpu$g $name" >> $Q
  CUDA_VISIBLE_DEVICES=$g "$@" > $P/$name.log 2>&1
  local rc=$?
  echo "$(date -Is) END gpu$g $name exit $rc" >> $Q
  return $rc
}
PY=.venv/bin/python
echo "$(date -Is) START build 054" >> $Q
$PY -m scripts.data.build_unknown_facts --id 054-l8b-unknown-facts > $P/build.log 2>&1 \
  || { echo "$(date -Is) ABORT: build failed (see $P/build.log)" >> $Q; exit 1; }
echo "$(date -Is) END build 054: $(tail -1 $P/build.log)" >> $Q
uf() { lane $1 uf_${2%%-*} $PY -m scripts.analysis.eval_unknown_facts --id $2 --out $X/uf_${2%%-*}.json; }
( uf 0 178-l8b-pv-small-s0; uf 0 132-l5-small-s0 ) &
( uf 1 179-l8b-pv-small-s1; uf 1 133-l5-small-s1 ) &
( uf 2 181-l8b-pv-medium ) &
( uf 3 180-l5-medium ) &
wait
for n in 178 179 181 132 133 180; do
  [ -s $X/uf_$n.json ] || { echo "$(date -Is) ABORT: no $X/uf_$n.json (see $P/uf_$n.log)" >> $Q; exit 1; }
done
$PY -m scripts.analysis.eval_unknown_facts --report $X > $P/report.log 2>&1 \
  || { echo "$(date -Is) ABORT: report failed (see $P/report.log)" >> $Q; exit 1; }
echo "$(date -Is) reading: $($PY -c "import json;print(json.load(open('$X/report.json'))['reading'])")" >> $Q
echo "$(date -Is) QUEUE DONE" >> $Q
