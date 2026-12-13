#!/usr/bin/env bash
# Queue screen-23 (2026-11-18, user: "keep the experiments running"). ADR-071 (L8e).
# Waits for queue_screen_22 (ADR-070), then:
#   1. merges branch embla (no-op if already merged)
#   2. gate: ruff + the unit suite, GPUs idle; any failure aborts the queue
#   3. rig 052: 6-step DDP smokes of L5 and L8e; abort if L8e > 1.25x L5's step time or > 10 GiB
#   4. 197-l8e-screen (vs 110)
#   5. wiki-lead (covered splits) of 110 and 197, and the compare 197 vs 110
# launch: nohup /mnt/nvme/queue_screen_23.sh > /mnt/nvme/queue_screen_23.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_screen_23.log
P=/mnt/nvme/post_queue23
mkdir -p $P
echo "$(date -Is) armed; waiting for queue_screen_22 to finish" >> $Q
until grep -qE "^[^ ]+ QUEUE DONE$" /mnt/nvme/queue_screen_22.log 2>/dev/null; do sleep 120; done
sleep 120
nvidia-smi -L > /dev/null 2>&1 || { echo "$(date -Is) ABORT: nvidia-smi fails (driver mismatch?) — reboot first" >> $Q; exit 1; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "$(date -Is) ABORT: GPUs busy" >> $Q; exit 1; }
for try in 1 2 3; do
  [ -e .git/index.lock ] && sleep 60 || break
done
git merge --no-ff -m "chore: merge embla after queue_screen_22 (ADR-071 onward)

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
med_step() {  # median step_s of steps 2.. from a smoke's log
  python3 -c "import json,statistics;r=[json.loads(l) for l in open('experiments/$1/log.jsonl')];print(statistics.median(x['step_s'] for x in r if x['step']>=2))"
}
for arm in L5 L8e; do
  run 052-l8e-sizing/$arm $arm 4 3.2e6 0 --eval-every 1000 || { echo "$(date -Is) ABORT: smoke $arm failed" >> $Q; exit 1; }
done
S5=$(med_step 052-l8e-sizing/L5); SE=$(med_step 052-l8e-sizing/L8e)
PEAK=$(python3 -c "import json;print(json.load(open('experiments/052-l8e-sizing/L8e/summary.json'))['final']['peak_gib'])")
echo "$(date -Is) rig 052: L5 $S5 s/step, L8e $SE s/step, L8e peak $PEAK GiB" >> $Q
python3 -c "import sys; sys.exit(0 if $SE <= 1.25 * $S5 and $PEAK <= 10.0 else 1)" \
  || { echo "$(date -Is) ABORT: L8e over ADR-071 §4's gate (1.25x step time or 10 GiB); follow-up ADR" >> $Q; exit 1; }
run 197-l8e-screen L8e 4 1e9 0
PY=.venv/bin/python
CUDA_VISIBLE_DEVICES=0 $PY -m scripts.analysis.eval_wiki_lead --id 110-l5-screen --covered --out experiments/110-l5-screen/wiki_lead_covered.json > $P/wiki_110.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY -m scripts.analysis.eval_wiki_lead --id 197-l8e-screen --covered > $P/wiki_197.log 2>&1 &
wait
$PY -m scripts.analysis.eval_wiki_lead --compare 197-l8e-screen 110-l5-screen \
  --base-file experiments/110-l5-screen/wiki_lead_covered.json --name wiki_lead_compare_vs_110.json > $P/compare_197.log 2>&1
echo "$(date -Is) compare exit $?" >> $Q
echo "$(date -Is) QUEUE DONE" >> $Q
