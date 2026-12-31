#!/usr/bin/env bash
# Queue small-17 (ADR-099 §5). The L5-pm pair at L5's bracketed best lr (2.4e-3), H6's re-read at `small`
# against the L1 pair at L1's best lr (233/236). Armed by Claude after queue_small_16's write-ups, unless a
# §1 run failed or 238 came in > 0.0168 above 153 (the user, 2026-12-29: close the experiments first).
#   0. the dnf exclude `excludepkgs=*nvidia*,akmod*` is active and the GPUs are idle
#   1. gate: ruff + the unit suite on main's HEAD; any failure aborts
#   2. 239 L5-pm @2.4e-3 small seed 0, 240 seed 1 (each launched like 160 / 161 but for --lr; ≈ 62 h each)
#   3. post_queue_small17/report.txt: the pair vs 160/161 (6e-4) and vs the L1 pair 233/236, in σ_Δ
# A failed run is logged and the queue goes on (ADR-099 §4: its reading waits for the user).
# launch: nohup /mnt/nvme/queue_small_17.sh > /mnt/nvme/queue_small_17.nohup 2>&1 &
set -u
cd /home/rootkidd/Projects/vidarr
Q=/mnt/nvme/queue_small_17.log
P=/mnt/nvme/post_queue_small17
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

run 239-l5pm-lr2.4e-3-small-s0 L5-pm 4 2.5e9 0 --lr 0.0024
run 240-l5pm-lr2.4e-3-small-s1 L5-pm 4 2.5e9 1 --lr 0.0024

# ---- report: σ = 0.00296; pair vs pair σ_Δ = σ (ADR-090) ----
$PY - > $P/report.txt 2>&1 <<'PYEOF'
import json, pathlib
E = pathlib.Path("experiments")
s = 0.00296
def final(run):
    d = next(E.glob(run + "-*"), None)
    try:
        return json.loads((d / "summary.json").read_text())["final"]["val_loss"]
    except Exception:
        return None
def pair(a, b):
    x, y = final(a), final(b)
    return None if None in (x, y) else (x, y, (x + y) / 2)
pm = pair("239", "240")
print(f"sigma = {s}; pair vs pair sigma_Delta = {s:.4f} (4 sigma_Delta {4*s:.4f})")
if pm is None:
    print(f"L5-pm @2.4e-3: 239 {final('239')}, 240 {final('240')}: a run failed or is missing; no pair reading")
else:
    print(f"L5-pm @2.4e-3: {pm[0]:.4f} / {pm[1]:.4f}, pair {pm[2]:.4f} (seed spread {abs(pm[0]-pm[1]):.4f})")
    for name, ref in [("L5-pm @6e-4 (160/161)", ("160", "161")), ("L1 @1.2e-3 (233/236)", ("233", "236")),
                      ("L0 @2.4e-3 (232/235)", ("232", "235")), ("L5 @2.4e-3 (234/237)", ("234", "237"))]:
        r = pair(*ref)
        if r is None:
            print(f"vs {name}: missing"); continue
        d = pm[2] - r[2]
        print(f"L5-pm - {name} {r[2]:.4f}: {d:+.4f} ({100*d/r[2]:+.2f} %) = {d/s:+.1f} sigma_Delta")
PYEOF
echo "$(date -Is) report: $(tr '\n' ';' < $P/report.txt)" >> $Q
echo "$(date -Is) QUEUE DONE" >> $Q
