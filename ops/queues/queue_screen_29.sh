#!/usr/bin/env bash
# Queue screen-29 (2026-12-02, user: "Accept ADR-088 and queue it"). ADR-088.
# Waits for queue_small_15, then:
#   1. merges branch qat-ft (trainer --init-from: start from a finished checkpoint at the floor
#      learning rate, full eval before the first step; one test file)
#   2. gate: ruff + the unit suite, GPUs idle; any failure aborts the queue
#   3. rig 057-qat-finetune-small: from the final checkpoints of 132/133 (L5) and 116/117 (L0),
#      192 further steps in bf16 (control) and with FP4 fake-quant (quantised), full held-out
#      evals at 0/48/96/144/192. ADR-088 §3: the control's step-0 score must reproduce the base
#      run's final eval to 1e-4 nats, or the rig stops.
#   4. post_queue29/report.json: the curves and Δ96 = quantised − control per base (ADR-088 §4)
# launch: nohup /mnt/nvme/queue_screen_29.sh > /mnt/nvme/queue_screen_29.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_screen_29.log
P=/mnt/nvme/post_queue29
mkdir -p $P
echo "$(date -Is) armed; waiting for queue_small_15 to finish" >> $Q
until grep -qE "^[^ ]+ QUEUE DONE$" /mnt/nvme/queue_small_15.log 2>/dev/null; do sleep 120; done
sleep 120
nvidia-smi -L > /dev/null 2>&1 || { echo "$(date -Is) ABORT: nvidia-smi fails (driver mismatch?) — reboot first" >> $Q; exit 1; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "$(date -Is) ABORT: GPUs busy" >> $Q; exit 1; }
for try in 1 2 3; do
  [ -e .git/index.lock ] && sleep 60 || break
done
git merge --no-ff -m "chore: merge qat-ft after queue_small_15 (ADR-088: trainer --init-from)

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" qat-ft >> $P/merge.log 2>&1 \
  || { echo "$(date -Is) ABORT: merge of qat-ft failed (see $P/merge.log); run git merge --abort" >> $Q; exit 1; }
echo "$(date -Is) merged qat-ft -> $(git rev-parse --short HEAD)" >> $Q
.venv/bin/ruff check model scripts tests sim costmodel > $P/gate.log 2>&1 || { echo "$(date -Is) ABORT: ruff fails (see $P/gate.log)" >> $Q; exit 1; }
.venv/bin/python -m pytest -q tests >> $P/gate.log 2>&1 || { echo "$(date -Is) ABORT: unit tests fail (see $P/gate.log)" >> $Q; exit 1; }
echo "$(date -Is) ruff + unit tests pass ($(git rev-parse --short HEAD)); gate commit for this queue" >> $Q
GATE=$(git rev-parse HEAD)
PY=.venv/bin/python
R=057-qat-finetune-small

run() {  # id rung micro-batch tokens seed [extra args...]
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
ft() {  # arm rung base seed: 192 further steps (192 x 524,288 tokens) from the base's checkpoint
  run $R/$1 $2 4 100663296 $4 --init-from experiments/$3/ckpt/latest.pt --eval-every 48 --eval-tokens 100000000000
}
STOP=0
for spec in "132-l5-small-s0 L5 0" "133-l5-small-s1 L5 1" "116-l0-small-s0 L0 0" "117-l0-small-s1 L0 1"; do
  set -- $spec; base=$1; rung=$2; seed=$3; n=${base%%-*}
  ft $n-control $rung $base $seed || { STOP=1; break; }
  if python3 - "$base" "$R/$n-control" >> $Q <<'PYEOF'
import datetime, json, sys
base, arm = sys.argv[1], sys.argv[2]
ref = json.load(open(f"experiments/{base}/summary.json"))["final"]["val_loss"]
got = json.loads(open(f"experiments/{arm}/log.jsonl").readline())["val_loss"]
ok = abs(got - ref) <= 1e-4
now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
print(f"{now} rig 057: {base} step-0 control {got:.6f} vs the run's final {ref:.6f} "
      f"(diff {got - ref:+.6f}): reproduction {'PASS' if ok else 'FAIL'} (ADR-088 §3)")
sys.exit(0 if ok else 1)
PYEOF
  then :; else STOP=1; break; fi
  ft $n-quant $rung-qat0 $base $seed || { STOP=1; break; }
done
[ $STOP -eq 0 ] || echo "$(date -Is) rig 057 STOPPED before all arms ran (a run failed or a checkpoint did not reproduce; ADR-088 §3)" >> $Q
python3 - $R > $P/report.log 2>&1 <<'PYEOF'
import json, pathlib, sys
R = pathlib.Path("experiments") / sys.argv[1]
rep = {}
for d in sorted(R.iterdir()):
    f = d / "log.jsonl"
    if f.exists():
        rep[d.name] = {str(r["step"]): r["val_loss"] for r in map(json.loads, f.open()) if "val_loss" in r}
out = {"val_loss": rep, "delta": {}}
for n in ("132", "133", "116", "117"):
    c, q = rep.get(f"{n}-control", {}), rep.get(f"{n}-quant", {})
    out["delta"][n] = {s: q[s] - c[s] for s in c if s in q}
pathlib.Path("/mnt/nvme/post_queue29/report.json").write_text(json.dumps(out, indent=2) + "\n")
for n, d in out["delta"].items():
    print(n, {s: round(v, 4) for s, v in d.items()})
PYEOF
echo "$(date -Is) rig 057 report: $(tr '\n' ';' < $P/report.log)" >> $Q
echo "$(date -Is) QUEUE DONE" >> $Q
