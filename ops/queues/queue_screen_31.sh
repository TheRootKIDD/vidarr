#!/usr/bin/env bash
# Queue screen-31 (2026-12-25, the user: "Go with your recommendation" on I62 → ADR-098). Brackets
# each arm's best lr at `screen`, where ADR-094's grid {3e-4, 6e-4, 1.2e-3} put L0, L1 and L5 all at
# its top. No predecessor queue, no branch to merge: it starts when launched, but only if
#   0. the dnf exclude `excludepkgs=*nvidia*,akmod*` is active and the GPUs are idle
#   1. gate: ruff + the unit suite on main's HEAD; any failure aborts
#   2. 227 L0, 228 L1, 229 L5 at lr 2.4e-3 (each identical to `222` / `224` / `226` but for --lr;
#      ≈ 3.9 + 5.6 + 5.7 h)
#   3. ADR-098 §2: an arm whose 2.4e-3 beats its 1.2e-3 by more than 4 σ_Δ (0.0168) also runs at
#      4.8e-3, ids from 230 in the order L0, L1, L5 (≈ 4–6 h each; at most three). A run that fails
#      (e.g. diverges) brackets its arm: no further lr for it.
#   4. post_queue31/report.txt: every arm's four or five lrs and the grid-best per arm, in σ_Δ
# launch: nohup /mnt/nvme/queue_screen_31.sh > /mnt/nvme/queue_screen_31.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_screen_31.log
P=/mnt/nvme/post_queue31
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

final() {  # id -> final val_loss, or empty
  $PY -c "import json,sys; print(json.load(open('experiments/$1/summary.json'))['final']['val_loss'])" 2>/dev/null
}

# ---- ADR-098 §1: lr 2.4e-3 ----
run 227-l0-lr2.4e-3-screen L0 4 1e9 0 --lr 0.0024
run 228-l1-lr2.4e-3-screen L1 2 1e9 0 --lr 0.0024
run 229-l5-lr2.4e-3-screen L5 4 1e9 0 --lr 0.0024

# ---- ADR-098 §2: lr 4.8e-3 only where 2.4e-3 beats 1.2e-3 by > 4 σ_Δ ----
NEXT=230
for spec in "227-l0-lr2.4e-3-screen 222-l0-lr1.2e-3-screen L0 4 l0" \
            "228-l1-lr2.4e-3-screen 224-l1-lr1.2e-3-screen L1 2 l1" \
            "229-l5-lr2.4e-3-screen 226-l5-lr1.2e-3-screen L5 4 l5"; do
  read -r hi lo rung mb tag <<< "$spec"
  a=$(final $hi); b=$(final $lo)
  if [ -z "$a" ] || [ -z "$b" ]; then
    echo "$(date -Is) ADR-098 §2: $hi has no final eval — its arm is bracketed (no 4.8e-3)" >> $Q; continue
  fi
  if $PY -c "import sys; sys.exit(0 if $a - $b < -4 * 2**0.5 * 0.00296 else 1)"; then
    echo "$(date -Is) ADR-098 §2: $hi $a beats $lo $b by > 4 sigma_Delta -> 4.8e-3 as $NEXT" >> $Q
    run $NEXT-$tag-lr4.8e-3-screen $rung $mb 1e9 0 --lr 0.0048
    NEXT=$((NEXT + 1))
  else
    echo "$(date -Is) ADR-098 §2: $hi $a vs $lo $b: not > 4 sigma_Delta better -> bracketed" >> $Q
  fi
done

# ---- report: every lr per arm, σ_Δ = √2 · 0.00296 (ADR-090) ----
$PY - > $P/report.txt 2>&1 <<'PYEOF'
import json, math, pathlib
E = pathlib.Path("experiments")
sd = math.sqrt(2) * 0.00296
arms = {
    "L0": {"3e-4": "221", "6e-4": "100", "1.2e-3": "222", "2.4e-3": "227"},
    "L1": {"3e-4": "223", "6e-4": "106", "1.2e-3": "224", "2.4e-3": "228"},
    "L5": {"3e-4": "225", "6e-4": "110", "1.2e-3": "226", "2.4e-3": "229"},
}
for d in sorted(E.glob("23[0-9]-*-lr4.8e-3-screen")):
    arms[d.name.split("-")[1].upper()]["4.8e-3"] = d.name[:3]
def final(run):
    d = next(E.glob(run + "-*"), None)
    try:
        return json.loads((d / "summary.json").read_text())["final"]["val_loss"]
    except Exception:
        return None
print(f"sigma_Delta (one seed vs one) = {sd:.4f}; 4 sigma_Delta = {4 * sd:.4f}")
best = {}
for arm, lrs in arms.items():
    vals = {lr: final(r) for lr, r in lrs.items()}
    ok = {lr: v for lr, v in vals.items() if v is not None}
    b = min(ok, key=ok.get)
    best[arm] = (b, ok[b])
    row = ", ".join(f"{lr} {('%.4f' % v) if v is not None else 'failed/missing'}" for lr, v in vals.items())
    order = list(lrs)
    edge = "at the grid's edge (NOT bracketed)" if b in (order[0], order[-1]) else "bracketed"
    print(f"{arm}: {row}; best {b} {ok[b]:.4f}, {edge}")
for x, y in [("L1", "L0"), ("L5", "L0"), ("L5", "L1")]:
    d = best[x][1] - best[y][1]
    print(f"{x} - {y} at each arm's best lr: {d:+.4f} = {d / sd:+.1f} sigma_Delta")
PYEOF
echo "$(date -Is) report: $(tr '\n' ';' < $P/report.txt)" >> $Q
echo "$(date -Is) QUEUE DONE" >> $Q
