#!/usr/bin/env bash
# Queue screen-11 (2026-10-21, user: "Fix I33 and queue both controls after 161, give L3c a design
# pass (I26) and a screen run, and the I32"). Waits for queue_small_10 (160/161 L5-pm small pair), then:
#   1. merges branch l3c-i33 (ADR-038 I33 fix, ADR-039 L3c, I34 verifier; code written while 161 ran)
#   2. gate: ruff + the unit suite, GPUs idle; any failure aborts the queue
#   3. rig 032-l3c-sizing: 3 smoke steps of L3c at micro-batch 2 -> mb 2 if peak <= 9.5 GiB, else mb 1
#   4. I34 probes on GPU: acceptance of the L3/L3b checkpoints against the main head (and as logged)
#   5. 162-l5d-segmean-screen (ADR-038 control, vs 111)  ≈ 8.3 h
#      163-l5-r9-screen       (ADR-040, I32's control)  ≈ 6.5 h
#      164-l3c-screen         (ADR-039)                  ≈ 8-10 h
# launch: nohup /mnt/nvme/queue_screen_11.sh > /mnt/nvme/queue_screen_11.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_screen_11.log
P=/mnt/nvme/post_queue11
until grep -q "QUEUE DONE" /mnt/nvme/queue_small_10.log 2>/dev/null; do sleep 120; done
nvidia-smi -L > /dev/null 2>&1 || { echo "$(date -Is) ABORT: nvidia-smi fails (driver mismatch?) — reboot first" >> $Q; exit 1; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "$(date -Is) ABORT: GPUs busy" >> $Q; exit 1; }
git merge --no-ff -m "chore: merge l3c-i33 (ADR-038, ADR-039, I34) after 161, per the session log 2026-10-21 (15:00)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" l3c-i33 >> $P/merge.log 2>&1 \
  || { echo "$(date -Is) ABORT: merge of l3c-i33 failed (see $P/merge.log); run git merge --abort" >> $Q; exit 1; }
echo "$(date -Is) merged l3c-i33 -> $(git rev-parse --short HEAD)" >> $Q
.venv/bin/ruff check model scripts tests > $P/gate.log 2>&1 || { echo "$(date -Is) ABORT: ruff fails (see $P/gate.log)" >> $Q; exit 1; }
.venv/bin/python -m pytest -q tests >> $P/gate.log 2>&1 || { echo "$(date -Is) ABORT: unit tests fail (see $P/gate.log)" >> $Q; exit 1; }
echo "$(date -Is) ruff + unit tests pass ($(git rev-parse --short HEAD)); gate commit for this queue" >> $Q
GATE=$(git rev-parse HEAD)

# 3. rig 032: L3c sizing
D=/mnt/nvme/ckpt/032-l3c-sizing; mkdir -p $D
echo "$(date -Is) START 032 l3c (L3c, mb 2, 3 smoke steps)" >> $Q
.venv/bin/python -m scripts.train.train --rung L3c --id 032-l3c-sizing --tokens 1e9 --micro-batch 2 \
  --seed 0 --smoke-steps 3 --out-dir $D > $D/train.log 2>&1
rc=$?
PEAK=$(.venv/bin/python -c "import json;print(json.load(open('$D/summary.json'))['final']['peak_gib'])" 2>/dev/null || echo 99)
MB=1; [ $rc -eq 0 ] && .venv/bin/python -c "import sys; sys.exit(0 if $PEAK <= 9.5 else 1)" && MB=2
echo "$(date -Is) END 032 l3c exit $rc peak $PEAK GiB -> 164 runs at micro-batch $MB" >> $Q

# 4. I34 probes, one lane per card
probe() {  # gpu ids...
  local g=$1; shift
  for id in "$@"; do
    echo "$(date -Is) START gpu$g mtp_acceptance_i34 $id" >> $Q
    CUDA_VISIBLE_DEVICES=$g .venv/bin/python -m scripts.analysis.probe_mtp_acceptance --id $id \
      --device cuda --batches 64 --batch 2 --out mtp_acceptance_i34.json > $P/accept_$id.log 2>&1
    echo "$(date -Is) END gpu$g mtp_acceptance_i34 $id exit $?" >> $Q
  done
}
probe 0 122-l3-small-s0 156-l3b-small-s0 &
probe 1 131-l3-small-s1 157-l3b-small-s1 &
probe 2 152-l3b-screen 108-l3-screen &
probe 3 113-l3-full-screen &
wait

# 5. the three screen runs
git diff --quiet $GATE HEAD -- model scripts costmodel || { echo "$(date -Is) ABORT: code changed since the gate" >> $Q; exit 1; }
run() {  # id rung micro-batch tokens seed [--set overrides...]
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
run 162-l5d-segmean-screen L5d 4 1e9 0
run 163-l5-r9-screen L5 4 1e9 0 --set middle.r_min=9 middle.r_max=9 experts.d_ff=896
run 164-l3c-screen L3c $MB 1e9 0
echo "$(date -Is) QUEUE DONE" >> $Q
