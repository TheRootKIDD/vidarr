#!/usr/bin/env bash
# Queue screen-10 (2026-10-18, user: "follow your suggestion"): waits for queue_small_9 (156/157 L3b small pair), then
#   158/159 the L5d-8k pair (ADR-037 + amendment): L5 and L5d at context 8192, d_ff pinned 896, mb 1 x accum 16,
#   1 B tokens, seed 0. Sized by 031: 3.88 / 3.97 GiB, ≈ 7.6 h + ≈ 24 h.
#   Then GPU probes, one lane per card: eval_context 8192 on 158 and 159 (per-position buckets, ADR-037 §3),
#   probe_routing on 153 (L5-pm depth partitioning, vs 112/138/142).
# queue_small_10.sh (160/161 L5-pm small pair) waits for this queue's QUEUE DONE.
# No unit gate: aborts instead if model/, scripts/ or costmodel/ changed since the gate at 36257dc.
# launch: nohup /mnt/nvme/queue_screen_10.sh > /mnt/nvme/queue_screen_10.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_screen_10.log
P=/mnt/nvme/post_queue10
until grep -q "QUEUE DONE" /mnt/nvme/queue_small_9.log 2>/dev/null; do sleep 120; done
git diff --quiet 36257dc HEAD -- model scripts costmodel || { echo "$(date -Is) ABORT: model/scripts changed since the gate at 36257dc — rerun ruff + pytest first" >> $Q; exit 1; }
nvidia-smi -L > /dev/null 2>&1 || { echo "$(date -Is) ABORT: nvidia-smi fails (driver mismatch?) — reboot first" >> $Q; exit 1; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "$(date -Is) ABORT: GPUs busy" >> $Q; exit 1; }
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
probe() {  # gpu tag module id [args...]
  local g=$1 tag=$2 mod=$3 id=$4; shift 4
  echo "$(date -Is) START gpu$g $tag $id" >> $Q
  CUDA_VISIBLE_DEVICES=$g .venv/bin/python -m scripts.analysis.$mod --id $id --device cuda "$@" > $P/${tag}_$id.log 2>&1
  echo "$(date -Is) END gpu$g $tag $id exit $?" >> $Q
}
run 158-l5-8k-screen  L5  1 1e9 0 --set context=8192 experts.d_ff=896
run 159-l5d-8k-screen L5d 1 1e9 0 --set context=8192 experts.d_ff=896
probe 0 ctx8k eval_context 158-l5-8k-screen --context 8192 &
probe 1 ctx8k eval_context 159-l5d-8k-screen --context 8192 &
probe 2 routing probe_routing 153-l5-pm-screen &
wait
echo "$(date -Is) QUEUE DONE" >> $Q
