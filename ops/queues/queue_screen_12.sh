#!/usr/bin/env bash
# Queue screen-12 (2026-10-29, user: "Start drafting ADR-007/008 and I24/I25 for L6 and queue the work
# at the end of the current queue"). Waits for queue_screen_11 (162/163/164), then:
#   1. merges branch l6-adr041 (ADR-041 gated ACT, ADR-042 L6c threshold expert-choice depth)
#   2. gate: ruff + the unit suite, GPUs idle; any failure aborts the queue
#   3. I34 probes on GPU, re-run with the fixed probe (b96364b; queue_screen_11's all crashed)
#   4. 165-l6-screen      (ADR-041)                        ≈ 8.5 h
#      166-l6c-screen     (ADR-042)                        ≈ 8.5 h
#      167-l5d-r4-screen  (ADR-041 §3, L5d depth curve)    ≈ 6 h
#      168-l5d-r6-screen  (ADR-041 §3, L5d depth curve)    ≈ 7 h
# launch: nohup /mnt/nvme/queue_screen_12.sh > /mnt/nvme/queue_screen_12.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_screen_12.log
P=/mnt/nvme/post_queue12
mkdir -p $P
echo "$(date -Is) armed; waiting for queue_screen_11 QUEUE DONE" >> $Q
until grep -q "QUEUE DONE" /mnt/nvme/queue_screen_11.log 2>/dev/null; do sleep 120; done
nvidia-smi -L > /dev/null 2>&1 || { echo "$(date -Is) ABORT: nvidia-smi fails (driver mismatch?) — reboot first" >> $Q; exit 1; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "$(date -Is) ABORT: GPUs busy" >> $Q; exit 1; }
git merge --no-ff -m "chore: merge l6-adr041 (ADR-041, ADR-042) after 164, per the session log 2026-10-29

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" l6-adr041 >> $P/merge.log 2>&1 \
  || { echo "$(date -Is) ABORT: merge of l6-adr041 failed (see $P/merge.log); run git merge --abort" >> $Q; exit 1; }
echo "$(date -Is) merged l6-adr041 -> $(git rev-parse --short HEAD)" >> $Q
.venv/bin/ruff check model scripts tests > $P/gate.log 2>&1 || { echo "$(date -Is) ABORT: ruff fails (see $P/gate.log)" >> $Q; exit 1; }
.venv/bin/python -m pytest -q tests >> $P/gate.log 2>&1 || { echo "$(date -Is) ABORT: unit tests fail (see $P/gate.log)" >> $Q; exit 1; }
echo "$(date -Is) ruff + unit tests pass ($(git rev-parse --short HEAD)); gate commit for this queue" >> $Q
GATE=$(git rev-parse HEAD)

# 3. I34 probes, one lane per card (rc saved before any $(...) — queue_screen_11 logged $? of date)
probe() {  # gpu ids...
  local g=$1; shift
  for id in "$@"; do
    echo "$(date -Is) START gpu$g mtp_acceptance_i34 $id" >> $Q
    CUDA_VISIBLE_DEVICES=$g .venv/bin/python -m scripts.analysis.probe_mtp_acceptance --id $id \
      --device cuda --batches 64 --batch 2 --out mtp_acceptance_i34.json > $P/accept_$id.log 2>&1
    local rc=$?
    local ok=missing; [ -s experiments/$id/mtp_acceptance_i34.json ] && ok=written
    echo "$(date -Is) END gpu$g mtp_acceptance_i34 $id exit $rc json $ok" >> $Q
  done
}
probe 0 122-l3-small-s0 156-l3b-small-s0 &
probe 1 131-l3-small-s1 157-l3b-small-s1 &
probe 2 152-l3b-screen 108-l3-screen &
probe 3 113-l3-full-screen &
wait

# 4. the four screen runs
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
run 165-l6-screen L6 4 1e9 0
run 166-l6c-screen L6c 4 1e9 0
run 167-l5d-r4-screen L5d 4 1e9 0 --set middle.r_min=4 middle.r_max=4 experts.d_ff=896
run 168-l5d-r6-screen L5d 4 1e9 0 --set middle.r_min=6 middle.r_max=6 experts.d_ff=896
echo "$(date -Is) QUEUE DONE" >> $Q
