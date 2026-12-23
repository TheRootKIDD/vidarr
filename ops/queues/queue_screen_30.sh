#!/usr/bin/env bash
# Queue screen-30 (2026-12-23, user: "Accept your recommendations for I56 to I60"). ADR-094, with
# ADR-093/095/096's code. No predecessor queue: it starts when launched, but only if
#   0. the dnf exclude `excludepkgs=*nvidia*,akmod*` is active in /etc/dnf/dnf.conf (CLAUDE.md)
#      and the GPUs are idle; otherwise it aborts before touching git
#   1. merges branch audit-fixes (as-built FLOPs, L1-fg preset with a shared expert, L8e resume,
#      eval depth, subset-eval logging, val_loss_clean, L8b encoder without padding, wider leak test,
#      probe_quant --group)
#   2. gate: ruff + the unit suite; any failure aborts the queue
#   3. 220 L1-fg at `screen` vs 106 (ADR-094 §1; micro-batch 1: at 2 it peaks at 10.63 GiB, ≈ 12.7 h)
#   4. 221–226: L0, L1, L5 at lr 3e-4 and 1.2e-3 vs 100 / 106 / 110 at 6e-4 (ADR-094 §2; ≈ 31 h)
#   5. post_queue30/report.txt: each run against its comparator in σ_Δ = √2·σ (ADR-090)
# Each run's launch command equals its comparator's except for id, rung (220) or --lr
# (candidate configs in ops/queues/queue_screen_30/). ≈ 43 h in all.
# launch: nohup /mnt/nvme/queue_screen_30.sh > /mnt/nvme/queue_screen_30.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_screen_30.log
P=/mnt/nvme/post_queue30
mkdir -p $P
echo "$(date -Is) armed" >> $Q
grep -qE '^[[:space:]]*excludepkgs=\*nvidia\*,akmod\*' /etc/dnf/dnf.conf \
  || { echo "$(date -Is) ABORT: excludepkgs=*nvidia*,akmod* is not active in /etc/dnf/dnf.conf (CLAUDE.md: restore it first)" >> $Q; exit 1; }
nvidia-smi -L > /dev/null 2>&1 || { echo "$(date -Is) ABORT: nvidia-smi fails (driver mismatch?) — reboot first" >> $Q; exit 1; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "$(date -Is) ABORT: GPUs busy" >> $Q; exit 1; }
for try in 1 2 3; do
  [ -e .git/index.lock ] && sleep 60 || break
done
git merge --no-ff -m "chore: merge audit-fixes for queue_screen_30 (ADR-093/094/095/096: as-built FLOPs, L1-fg, L8e resume, eval depth, val_loss_clean, L8b encoder, leak test)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" audit-fixes >> $P/merge.log 2>&1 \
  || { echo "$(date -Is) ABORT: merge of audit-fixes failed (see $P/merge.log); run git merge --abort" >> $Q; exit 1; }
echo "$(date -Is) merged audit-fixes -> $(git rev-parse --short HEAD)" >> $Q
.venv/bin/ruff check model scripts tests sim costmodel > $P/gate.log 2>&1 || { echo "$(date -Is) ABORT: ruff fails (see $P/gate.log)" >> $Q; exit 1; }
.venv/bin/python -m pytest -q tests >> $P/gate.log 2>&1 || { echo "$(date -Is) ABORT: unit tests fail (see $P/gate.log)" >> $Q; exit 1; }
echo "$(date -Is) ruff + unit tests pass ($(git rev-parse --short HEAD)); gate commit for this queue" >> $Q
GATE=$(git rev-parse HEAD)
PY=.venv/bin/python

run() {  # id rung micro-batch tokens seed [extra trainer flags...]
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

# ---- ADR-094 §1: the fine-grained layered baseline ----
run 220-l1fg-screen L1-fg 1 1e9 0
# ---- ADR-094 §2: the lr check (each identical to its comparator but for --lr) ----
run 221-l0-lr3e-4-screen L0 4 1e9 0 --lr 0.0003
run 222-l0-lr1.2e-3-screen L0 4 1e9 0 --lr 0.0012
run 223-l1-lr3e-4-screen L1 2 1e9 0 --lr 0.0003
run 224-l1-lr1.2e-3-screen L1 2 1e9 0 --lr 0.0012
run 225-l5-lr3e-4-screen L5 4 1e9 0 --lr 0.0003
run 226-l5-lr1.2e-3-screen L5 4 1e9 0 --lr 0.0012

# ---- report: one seed against one seed, σ_Δ = √2 · 0.00296 (ADR-090) ----
$PY - > $P/report.txt 2>&1 <<'PYEOF'
import json, math, pathlib
E = pathlib.Path("experiments")
def final(run):
    d = next(E.glob(run + "*"), None)
    if d is None or not (d / "summary.json").exists():
        return None, None
    s = json.loads((d / "summary.json").read_text())
    return s["final"]["val_loss"], s.get("val_loss_clean", s["final"].get("val_loss_clean"))
sd = math.sqrt(2) * 0.00296
pairs = [("220", "106", "L1-fg vs L1 (ADR-094 §1: beats if < -4 sd)")] + [
    (n, c, f"lr {lr} vs 6e-4") for n, c, lr in
    [("221", "100", "3e-4"), ("222", "100", "1.2e-3"), ("223", "106", "3e-4"),
     ("224", "106", "1.2e-3"), ("225", "110", "3e-4"), ("226", "110", "1.2e-3")]]
print(f"sigma_Delta (one seed vs one) = {sd:.4f}; 4 sigma_Delta = {4 * sd:.4f}")
for n, c, what in pairs:
    (a, ac), (b, _) = final(n), final(c)
    if a is None or b is None:
        print(f"{n} vs {c}: missing ({what})")
        continue
    d = a - b
    print(f"{n} {a:.4f} (clean {ac}) vs {c} {b:.4f}: {d:+.4f} = {d / sd:+.1f} sigma_Delta  [{what}]")
PYEOF
echo "$(date -Is) report: $(tr '\n' ';' < $P/report.txt)" >> $Q
echo "$(date -Is) QUEUE DONE" >> $Q
