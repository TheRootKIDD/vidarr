#!/usr/bin/env bash
# Queue screen-28 (2026-12-02, user: "Go with your recommendations and queue them"). ADR-086, ADR-087.
# Waits for queue_small_14 (ADR-084), then:
#   1. merges branch l8e-updater (ADR-087: rank-partitioned host updater for L8e, one test)
#   2. gate: ruff + the unit suite, GPUs idle; any failure aborts the queue
#   3. rig 055-l8e-updater-sizing: rig 052's method (6-step DDP smokes of L5 and L8e); ADR-071 §4's
#      gate (L8e <= 1.25x L5's step, <= 10 GiB). PASS/FAIL goes to post_queue28/l8e_gate; a FAIL does
#      NOT abort this queue (it only stops queue_small_15's pair, ADR-087 §4)
#   4. rig 056-ctx8k-embla-sizing: 3-step smokes of the three 8 k arms; all must be <= 10 GiB
#   5. 215 L5d-segmean-8k, 216 L5h-jb1-8k, 217 L5h-jb1-fsss-8k (ADR-086), ≈ 25-27 h each
#   6. evals: eval_context 8192 and the copy probe on 215-217, probe_ksel on 217
# launch: nohup /mnt/nvme/queue_screen_28.sh > /mnt/nvme/queue_screen_28.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_screen_28.log
P=/mnt/nvme/post_queue28
mkdir -p $P
echo "$(date -Is) armed; waiting for queue_small_14 to finish" >> $Q
until grep -qE "^[^ ]+ QUEUE DONE$" /mnt/nvme/queue_small_14.log 2>/dev/null; do sleep 120; done
sleep 120
nvidia-smi -L > /dev/null 2>&1 || { echo "$(date -Is) ABORT: nvidia-smi fails (driver mismatch?) — reboot first" >> $Q; exit 1; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "$(date -Is) ABORT: GPUs busy" >> $Q; exit 1; }
for try in 1 2 3; do
  [ -e .git/index.lock ] && sleep 60 || break
done
git merge --no-ff -m "chore: merge l8e-updater after queue_small_14 (ADR-087: rank-partitioned host updater for L8e)

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" l8e-updater >> $P/merge.log 2>&1 \
  || { echo "$(date -Is) ABORT: merge of l8e-updater failed (see $P/merge.log); run git merge --abort" >> $Q; exit 1; }
echo "$(date -Is) merged l8e-updater -> $(git rev-parse --short HEAD)" >> $Q
.venv/bin/ruff check model scripts tests sim costmodel > $P/gate.log 2>&1 || { echo "$(date -Is) ABORT: ruff fails (see $P/gate.log)" >> $Q; exit 1; }
.venv/bin/python -m pytest -q tests >> $P/gate.log 2>&1 || { echo "$(date -Is) ABORT: unit tests fail (see $P/gate.log)" >> $Q; exit 1; }
echo "$(date -Is) ruff + unit tests pass ($(git rev-parse --short HEAD)); gate commit for this queue" >> $Q
GATE=$(git rev-parse HEAD)
PY=.venv/bin/python

run() {  # id rung micro-batch tokens seed [--set overrides...]
  git diff --quiet $GATE HEAD -- model scripts costmodel || { echo "$(date -Is) ABORT: code changed since the gate" >> $Q; exit 1; }
  local id=$1 rung=$2 mb=$3 tok=$4 seed=$5; shift 5
  mkdir -p experiments/$id /mnt/nvme/ckpt/$id
  [ -e experiments/$id/ckpt ] || ln -s /mnt/nvme/ckpt/$id experiments/$id/ckpt
  echo "$(date -Is) START $id ($rung, mb $mb, tokens $tok, seed $seed, $*)" >> $Q
  $PY -m scripts.train.train --rung $rung --id $id --tokens $tok \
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
med() {  # median of a log.jsonl field over steps 2.. (0 if the field is absent)
  python3 -c "import json,statistics;r=[json.loads(l) for l in open('experiments/$1/log.jsonl')];print(statistics.median(x.get('$2',0) for x in r if x['step']>=2))"
}
peak() { python3 -c "import json;print(json.load(open('$1/summary.json'))['final']['peak_gib'])"; }

# ---- rig 055 (ADR-087 §2): rig 052's method on the merged updater ----
echo UNKNOWN > $P/l8e_gate
R55=055-l8e-updater-sizing
OK55=1
for arm in L5 L8e; do
  run $R55/$arm $arm 4 3.2e6 0 --eval-every 1000 || { echo "$(date -Is) rig 055: smoke $arm failed" >> $Q; OK55=0; }
done
if [ $OK55 -eq 1 ]; then
  S5=$(med $R55/L5 step_s); SE=$(med $R55/L8e step_s); PK=$(peak experiments/$R55/L8e)
  echo "$(date -Is) rig 055: L5 $S5 s/step, L8e $SE s/step (update $(med $R55/L8e engram_update_s) s, scatter $(med $R55/L8e engram_scatter_s) s, rows $(med $R55/L8e engram_rows)), L8e peak $PK GiB" >> $Q
  if python3 -c "import sys; sys.exit(0 if $SE <= 1.25 * $S5 and $PK <= 10.0 else 1)"; then
    echo PASS > $P/l8e_gate
  else
    echo FAIL > $P/l8e_gate
  fi
else
  echo FAIL > $P/l8e_gate
fi
echo "$(date -Is) rig 055 gate (ADR-071 §4: <= 1.25x L5's step, <= 10 GiB): $(cat $P/l8e_gate)" >> $Q

# ---- rig 056 (ADR-086 §2): 3-step smokes of the 8 k arms ----
R56=056-ctx8k-embla-sizing
SET8K="context=8192 experts.d_ff=896"
SCHED='attention.schedule=[F,S,S,S,F,S,S,S]'
smoke8k() {  # arm rung [extra --set items...]
  local arm=$1 rung=$2; shift 2
  local out=/mnt/nvme/ckpt/$R56/$arm
  mkdir -p $out experiments/$R56/$arm
  echo "$(date -Is) START rig 056 $arm" >> $Q
  $PY -m scripts.train.train --rung $rung --id $R56-$arm --tokens 1e9 --micro-batch 1 --seed 0 \
    --smoke-steps 3 --out-dir $out --set $SET8K "$@" > $out/train.log 2>&1
  local rc=$?
  cp $out/config.yaml $out/log.jsonl $out/summary.json $out/train.log experiments/$R56/$arm/ 2>/dev/null
  echo "$(date -Is) END rig 056 $arm exit $rc: $(grep '^step' $out/train.log | tail -1)" >> $Q
  return $rc
}
OK56=1
smoke8k l5d L5d || OK56=0
smoke8k l5h-jb1 L5h-jb1 || OK56=0
smoke8k l5h-jb1-fsss L5h-jb1 "$SCHED" attention.k_sel=128 || OK56=0
if [ $OK56 -eq 1 ]; then
  for arm in l5d l5h-jb1 l5h-jb1-fsss; do
    PK=$(peak experiments/$R56/$arm)
    echo "$(date -Is) rig 056: $arm peak $PK GiB" >> $Q
    python3 -c "import sys; sys.exit(0 if $PK <= 10.0 else 1)" || OK56=0
  done
fi

# ---- the 8 k runs (ADR-086 §1) ----
if [ $OK56 -eq 1 ]; then
  run 215-l5d-segmean-8k-screen L5d 1 1e9 0 --set $SET8K
  run 216-l5h-jb1-8k-screen L5h-jb1 1 1e9 0 --set $SET8K
  run 217-l5h-jb1-fsss-8k-screen L5h-jb1 1 1e9 0 --set $SET8K "$SCHED" attention.k_sel=128
  IDS="215-l5d-segmean-8k-screen 216-l5h-jb1-8k-screen 217-l5h-jb1-fsss-8k-screen"
  g=0
  for id in $IDS; do
    [ -e experiments/$id/summary.json ] && lane $g ctx8k_${id%%-*} $PY -m scripts.analysis.eval_context --id $id --context 8192 --device cuda --batch 1 &
    g=$((g+1))
  done
  ( [ -e experiments/217-l5h-jb1-fsss-8k-screen/summary.json ] && lane 3 ksel_217 $PY -m scripts.analysis.probe_ksel --id 217-l5h-jb1-fsss-8k-screen --k-sel 64,128,256,512 --batch 1
    for id in $IDS; do [ -e experiments/$id/summary.json ] && lane 3 copy_${id%%-*} $PY -m scripts.analysis.probe_copy --id $id --device cuda --batch 2; done ) &
  wait
else
  echo "$(date -Is) SKIP 8k runs: rig 056 failed (a smoke crashed or an arm is over 10 GiB; ADR-086 §2)" >> $Q
fi
echo "$(date -Is) QUEUE DONE" >> $Q
