#!/usr/bin/env bash
# Queue small-16 (2026-12-27, the user: "Go with your recommendation" on I63 → ADR-099). The `small`
# re-reads at each arm's bracketed best lr (ADR-098: L0 2.4e-3, L1 1.2e-3, L5 2.4e-3), then L5-pm at
# 2.4e-3 at `screen` (the node-day rule) before its `small` pair (queue_small_17, not here).
# No predecessor queue, no branch to merge: it starts when launched, but only if
#   0. the dnf exclude `excludepkgs=*nvidia*,akmod*` is active and the GPUs are idle
#   1. gate: ruff + the unit suite on main's HEAD; any failure aborts
#   2. seed 0: 232 L0 @2.4e-3, 233 L1 @1.2e-3, 234 L5 @2.4e-3 (each launched like 116 / 130 / 132
#      but for --lr; ≈ 9.8 + 14.0 + 14.3 h)
#   3. seed 1: 235 L0, 236 L1, 237 L5 (like 117 / 119 / 133 but for --lr; ≈ 38 h)
#   4. 238 L5-pm @2.4e-3, screen (like 153 but for --lr; ≈ 25 h)
#   5. post_queue_small16/report.txt: pairs vs their 6e-4 pairs, the three gaps in σ_Δ, 238 vs 153
# A failed run is logged and the queue goes on (ADR-099 §4: its arm's reading waits for the user).
# launch: nohup /mnt/nvme/queue_small_16.sh > /mnt/nvme/queue_small_16.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_small_16.log
P=/mnt/nvme/post_queue_small16
mkdir -p $P
echo "$(date -Is) armed" >> $Q
grep -qE '^[[:space:]]*excludepkgs=\*nvidia\*,akmod\*' /etc/dnf/dnf.conf \
  || { echo "$(date -Is) ABORT: excludepkgs=*nvidia*,akmod* is not active in /etc/dnf/dnf.conf (CLAUDE.md: restore it first)" >> $Q; exit 1; }
nvidia-smi -L > /dev/null 2>&1 || { echo "$(date -Is) ABORT: nvidia-smi fails (driver mismatch?) — reboot first" >> $Q; exit 1; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "$(date -Is) ABORT: GPUs busy" >> $Q; exit 1; }
PY=.venv/bin/python
.venv/bin/ruff check model scripts tests sim costmodel > $P/gate.log 2>&1 || { echo "$(date -Is) ABORT: ruff fails (see $P/gate.log)" >> $Q; exit 1; }
$PY -m pytest -q tests >> $P/gate.log 2>&1 || { echo "$(date -Is) ABORT: unit tests fail (see $P/gate.log)" >> $Q; exit 1; }
GATE=$(git rev-parse HEAD)
echo "$(date -Is) ruff + unit tests pass ($(git rev-parse --short HEAD)); gate commit for this queue" >> $Q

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

# ---- ADR-099 §1: seed 0 of every arm, then seed 1 ----
run 232-l0-lr2.4e-3-small-s0 L0 4 2.5e9 0 --lr 0.0024
run 233-l1-lr1.2e-3-small-s0 L1 2 2.5e9 0 --lr 0.0012
run 234-l5-lr2.4e-3-small-s0 L5 4 2.5e9 0 --lr 0.0024
run 235-l0-lr2.4e-3-small-s1 L0 4 2.5e9 1 --lr 0.0024
run 236-l1-lr1.2e-3-small-s1 L1 2 2.5e9 1 --lr 0.0012
run 237-l5-lr2.4e-3-small-s1 L5 4 2.5e9 1 --lr 0.0024

# ---- ADR-099 §5: L5-pm at 2.4e-3 at screen before its small pair ----
run 238-l5pm-lr2.4e-3-screen L5-pm 4 1e9 0 --lr 0.0024

# ---- report: σ = 0.00296; pair vs pair σ_Δ = σ, one vs one σ_Δ = √2 σ (ADR-090) ----
$PY - > $P/report.txt 2>&1 <<'PYEOF'
import json, math, pathlib
E = pathlib.Path("experiments")
s = 0.00296
def final(run):
    d = next(E.glob(run + "-*"), None)
    try:
        return json.loads((d / "summary.json").read_text())["final"]["val_loss"]
    except Exception:
        return None
arms = {"L0": (("232", "235"), ("116", "117"), "2.4e-3"),
        "L1": (("233", "236"), ("130", "119"), "1.2e-3"),
        "L5": (("234", "237"), ("132", "133"), "2.4e-3")}
print(f"sigma = {s}; pair vs pair sigma_Delta = {s:.4f} (4 sigma_Delta {4*s:.4f}); one vs one {math.sqrt(2)*s:.4f}")
mean = {}
for arm, (new, old, lr) in arms.items():
    a = [final(r) for r in new]; b = [final(r) for r in old]
    if None in a:
        print(f"{arm} @{lr}: {new} -> {a}: a run failed or is missing; no pair reading"); continue
    m, mo = sum(a) / 2, sum(b) / 2
    mean[arm] = m
    print(f"{arm} @{lr}: {a[0]:.4f} / {a[1]:.4f}, pair {m:.4f} (seed spread {abs(a[0]-a[1]):.4f}); "
          f"6e-4 pair {mo:.4f}: {m-mo:+.4f} = {(m-mo)/s:+.1f} sigma_Delta")
for x, y in [("L1", "L0"), ("L5", "L0"), ("L5", "L1")]:
    if x in mean and y in mean:
        d = mean[x] - mean[y]
        print(f"{x} - {y} at each arm's best lr (small, pairs): {d:+.4f} ({100*d/mean[y]:+.2f} %) = {d/s:+.1f} sigma_Delta")
a, b = final("238"), final("153")
if a is None:
    print("238 L5-pm @2.4e-3 screen: failed or missing")
else:
    d = a - b
    print(f"238 L5-pm @2.4e-3 screen: {a:.4f} vs 153 @6e-4 {b:.4f}: {d:+.4f} = {d/(math.sqrt(2)*s):+.1f} sigma_Delta"
          + ("  -> more than 4 sigma_Delta worse: queue_small_17 waits for the user (ADR-099 §5)" if d > 4*math.sqrt(2)*s else ""))
PYEOF
echo "$(date -Is) report: $(tr '\n' ';' < $P/report.txt)" >> $Q
echo "$(date -Is) QUEUE DONE" >> $Q
