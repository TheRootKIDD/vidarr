# 10 — Handoff: state on 2026-12-26 and how to pick the work up

Written for someone who has never seen the project: a later session on the same rig, or
another researcher (or agent) on another machine. It holds what the other documents do not:
what is finished, what waits on a decision, what exists only on the rig, and how the work is
done day to day. It does not repeat results; those are in `docs/09` (digest), `docs/03 §1`
(status per hypothesis) and each `experiments/<id>/results.md`.

## 1. State in one paragraph

**Running: `queue_small_17`** (since 2026-12-31 20:37: the L5-pm pair `239`/`240` at lr 2.4e-3, `small`, the H6 re-read; ≈ 124 h, ends ≈ 2027-01-06). As of 2026-12-31 20:34: 121 training runs (`experiments/100`–`238`) and 59 rig measurements
(`000`–`060`) are written up, committed and pushed to both remotes. The ablation ladder has been
run at `screen` and `small` for most model-side points, plus two `medium` runs and five runs at
8 k context. On 2026-12-23 an audit of the whole record (rig `059`) led to ADR-090–097, all
accepted: verdicts re-graded (read every difference in $\sigma_\Delta$), FLOPs reported as
built, and a fine-grained layered baseline plus an lr check (ADR-094) before the brainstorm.
`queue_screen_30` ran them (`220`–`226`, 2026-12-23 10:20 to 2026-12-25 07:03): L1-fg is silent
against L1 (`220`, no `small` pair), and the lr check found every arm (L0, L1, L5) best at lr
1.2e-3, the top of the grid, unbracketed, gaining unequally. **ADR-094 §2 is therefore
triggered:** every between-architecture figure at `small`, `medium` and 8 k (all at lr 6e-4),
the lead line "L5 is 2.64 % worse than dense" and H6 included, is not quoted as a gap until
re-read at each arm's best lr. At `screen` and 1.2e-3, L5 beats dense by 0.99 % (level at
6e-4). The user chose I62 (a): bracket the lr at `screen` first (ADR-098). `queue_screen_31` (`227`–`231`,
2026-12-25 11:53 to 2026-12-26 12:52) did: best lr L0 2.4e-3, L1 1.2e-3, L5 2.4e-3 (4.8e-3 a
near-tie). At each arm's best lr, at `screen`: L1 − L0 −0.045 (−0.131 at 6e-4), L5 − L0 −0.020
(−0.003), L5 − L1 +0.025 (+0.128); L5-pm is owed (L5's best lr ≠ L1's). The user chose I63 (a)
(ADR-099, 2026-12-27): three `small` pairs at each arm's best lr, then the L5-pm pair. `queue_small_16` ran them (`232`–`238`, to 2026-12-31 20:34). At `small`, at each arm's best lr: L1 − L0 −2.42 % (−3.74 % at 6e-4), L5 − L0 +1.46 % (+2.64 %), L5 − L1 +3.98 % (+6.62 %), two seeds each. These replace the 6e-4 gaps as the `small` record, and `238` (L5-pm at `screen`, 3.0524) passed ADR-099 §5's gate. Rig `060` closed I61; the `../vidarr-audit` worktree is
removed. Outside the project: set up Mistral 5 Nano beside Small 4 (the user asked
2026-12-23; plan in the maintainer's memory notes), after `queue_small_17` (the user, 2026-12-29: close the experiments first); it must not overlap a training run. The simulator (`sim/`) is at milestone 1; its rig
check is a composition check, not a calibration (ADR-097), so no systems result may be quoted.

## 2. Reading order

1. `README.md`: the map, and the short results table.
2. `CLAUDE.md`: the binding working rules, the queue table, reference numbers and verdicts.
3. `docs/09-findings-summary.md`: findings written for a co-author.
4. `docs/03-research-plan.md` §1 (hypotheses H1–H26 with status), §2 (the ladder).
5. `docs/04-decision-log.md`: ADRs are binding until superseded. Read §Open questions, then
   §Session log from the top (newest first) as far back as needed.
6. `docs/06-compute-envelope.md` before sizing or launching anything.
7. `docs/01` (model, **notation**) and `docs/02` (systems) when touching code.

## 3. What is where

**In the repository (both remotes):** specs, ADRs, code (`model/`, `scripts/`, `sim/`,
`costmodel/`, `tests/`), every experiment's `config.yaml`, `results.md`, `log.jsonl`,
`summary.json` and probe outputs, and the queue scripts as run (`ops/queues/`, copied from
`/mnt/nvme/` on 2026-12-13; they are records, with this rig's absolute paths).

**Only on the rig (`/mnt/nvme`, not in git):**

| Path | Size | What | Reproducible from the repo? |
|---|---|---|---|
| `corpus/fineweb-edu/tok-mistral32k/` | 22 GB (48 GB with raw) | tokenised corpus: 11.01 B tokens, 111 train shards + `val.bin`, `uint16` | yes: `scripts/data/tokenize_fineweb.py` (ADR-014; FineWeb-Edu `sample/10BT`, Mistral-7B-v0.1 32 k tokenizer) |
| `memory/` | 13 GB | Wikipedia lead-sentence table, encoder, unknown-facts pool (L8 / L8b / wiki-lead evals) | yes: `scripts/data/build_wiki_memory.py`, `build_memory_pca.py`, `build_unknown_facts.py` (ADR-053, ADR-057, ADR-076) |
| `ckpt/<id>/latest.pt` | 195 GB, 130 runs | the final checkpoint of each run (model and optimiser state); `experiments/<id>/ckpt` is a symlink to it | **no**: only by rerunning. Runs kept `latest.pt` only, no intermediate checkpoints |
| `queue_*.log`, `post_queue*/` | small | queue logs, gate logs, raw probe outputs | the outputs that matter are committed inside the experiment directories |
| `experiments/<id>/train.log` | small | the trainer's stdout | not committed; `log.jsonl` holds the same numbers |

A probe or fine-tune on a finished run (as rig `057` did) needs the rig's checkpoints. If they
must move, copy `/mnt/nvme/ckpt` (or the few runs needed: the `small` comparators are `116`,
`117`, `119`, `130`, `132`, `133`, `138`, `142`, `211`, `212`).

**Git:** `main` holds everything. The other branches (`embla`, `i44b`, `l3c-i33`, `l6-adr041`,
`sim-m1`, `l8e-updater`, `qat-ft`, `worktree-agent-…`) are all merged (0 commits ahead of
`main`) and can be deleted. One stale worktree exists on the rig, `../vidarr-embla`; it can be
removed. **Except `audit-fixes`** (worktree `../vidarr-audit`), which waits for `queue_screen_30` to merge it.

## 4. Open decisions (the user's; nothing is queued for any of them)

Closed on 2026-12-23: I54 and I56–I60 (the audit; ADR-090–097 accepted). Closed 2026-12-25: I61 (rig `060`) and I62 (ADR-098).


| Id | Question | Recommended |
|---|---|---|
| ~~I63~~ (closed 2026-12-27, ADR-099) | Every arm's lr is bracketed at `screen` (L0 2.4e-3, L1 1.2e-3, L5 2.4e-3 with 4.8e-3 a near-tie; ADR-098). Which `small` re-reads run, and at which lr? L5-pm is owed for H6 (L5's best lr ≠ L1's). | three pairs (L0 2.4e-3, L1 1.2e-3, L5 2.4e-3, ≈ 76 h), read them, then an L5-pm pair at L5's best lr (≈ 124 h); own ADR first |
| **I52** | H20 beats its comparator and H21 is silent (within its allowance) at 8 k at one seed (`216`, `217`), so ADR-086 §4's trigger holds. Run an 8 k confirmation, and in what form? | no run now; take it to the brainstorm |
| **I53** | H24's first clause is supported at `small` (L8e pair `218`/`219`, −0.0846 vs L5). What follows: ADR-065's second test (blocked by ADR-075), a `medium` run, or nothing? | nothing now; a `medium` run is the question for the brainstorm |
| **I55** | NVIDIA driver 620.85.02 shows a `reliability` clock-event bit (0x400) on every card under load (rig `058`); it is not in `n_thermal` and the step time is unchanged. Log it in the trainer? | read the driver's release notes first; log it only if it can precede a slowdown |

**Parked for the post-ladder brainstorm** (the user asked for a session over all findings
before the next big run):
- **I28**, the user's standing idea: train small domain models on consumer hardware and
  compose them into one model or a network of modules (P18 as a training method, P17 memory
  tables as the other composable object).
- **I49**: a chunked global cache (one $\mathcal{G}$ entry per chunk of tokens; fixed chunks
  first, learned boundaries after; the H-Net reading is in I49).
- **I51**: a combined arm from the components that beat L5 at `small` and have never been
  combined: L8e −2.75 %, L5c −1.70 %, L5f −1.32 %, L5e −0.96 %.

**Proposed ADRs, not accepted:** ADR-065 (L8e beside L8b-pv; see I53), ADR-024 (parallel
prefill), ADR-028 (unit-model revisions from the author's hardware document).

**Systems side:** S0's point (a) is a composition check (ADR-097); a held-out local
configuration (e.g. `138` or `180`), predicted before it is measured, is owed. I39 (the published
calibration point is inconclusive) blocks quoting any S-result; I35 ($w_{max}$ has no value).

**Ladder rungs not run:** L9 (index over $\mathcal{G}$, H15b), L10a (2:4 sparsity, H3's other
clause), L11 (per-vector LoRA, H18), L4 (two streams, H12; optional, last). The full list of
open questions is `docs/04 §Open questions`.

## 5. Next steps on this rig, in order

1. ~~System update~~ **done 2026-12-13/14**: kernel 7.2.5-200.fc44 → 7.3.8-200.fc44, NVIDIA
   driver 615.71.09 → 620.85.02, torch 2.13.0+cu130 unchanged; recorded in `docs/06 §1`. Rig
   `058` re-checked L5's 6-step smoke: 10.86 s per step, 48.3 k tok/s, against rig `055`'s
   10.88 s and 48.2 k, same memory and loss, so the throughput tables carry over. **Still to
   do before the next queue: put `excludepkgs=*nvidia*,akmod*` back in `/etc/dnf/dnf.conf`**
   (it is commented out). The new driver shows a `reliability` clock-event bit under load (I55).
2. ~~`queue_screen_30`~~ **done 2026-12-25** (ADR-094: `220`–`226`; ADR-094 §2 triggered; see §1
   and `docs/04 §Session log` 2026-12-25). ~~`queue_screen_31`~~ **done 2026-12-26** (ADR-098, `227`–`231`: every arm's lr bracketed at `screen`). ~~`queue_small_16`~~ **done 2026-12-31** (ADR-099: the `small` pairs `232`–`237` and `238`). Then **`queue_small_17`** (L5-pm pair `239`/`240`, running since 2026-12-31 20:37). At its QUEUE DONE: the H6 re-read and a docs sweep, then the Mistral 5 Nano setup (the user's side task). Before arming any
   queue, check that `excludepkgs=*nvidia*,akmod*` is active in `/etc/dnf/dnf.conf`.
3. **The decisions of §4**, then the brainstorm.
4. Whatever the brainstorm selects, by its own ADR, sized by a `screen` or a sizing rig first.

Unrelated to the project but on the same machine: `/mnt/nvme/models/mistral-small-4` (188 GB)
and the user's llama.cpp plan in their home directory. It is the user's side task and shares
the GPUs, so it must not overlap a training run.

## 6. Setting up on another machine

```
python -m venv .venv && .venv/bin/pip install -e ".[data,dev,bench]"   # Python ≥ 3.11, torch ≥ 2.9
.venv/bin/ruff check model scripts tests sim costmodel && .venv/bin/python -m pytest -q tests
```

- **Corpus:** build it with `scripts/data/tokenize_fineweb.py` (its docstring has the command).
  The trainer's default path is `/mnt/nvme/corpus/fineweb-edu/tok-mistral32k`; pass `--corpus`
  on another layout. Never tokenise inside a run.
- **Checkpoints:** the queue scripts symlink `experiments/<id>/ckpt` to a directory on fast
  storage before a run; do the same.
- **The stored numbers are this rig's.** Loss comparators (CLAUDE.md §Reference numbers) come
  from 4-GPU DDP at batch 524,288 tokens, and DDP here is not bit-reproducible (seed-to-seed σ
  = 0.0030 nats). On other hardware, rerun at least one comparator first (`110`, L5 at
  `screen`, 3.3328; about 6 h here) and check it lands within 2σ before reading a new arm
  against the stored pairs. If the GPU count or batch differs, the comparators have to be
  rerun; that is a recommendation of this document, not an ADR.
- **Throughput and memory numbers do not transfer.** `docs/06` and
  `sim/scenarios/local_3060.yaml` are measurements of this machine; a new machine needs its own
  `scripts/bench/` pass and its own scenario file (hardware numbers are scenario inputs, each
  with a source line).
- **Rules tied to this rig** (10 GB per GPU, one node-day, no CPU probes beside a DDP run,
  `n_thermal`) are in `docs/06 §7` and CLAUDE.md; keep the intent and re-derive the numbers.

## 7. How the work is done

**A change to behaviour:** edit `docs/01` or `docs/02` → ADR in `docs/04` (next free:
**ADR-090**) → code on a branch → unit tests. An ADR for a run fixes the comparator and the
verdict bands *before* the run.

**A run:**
```
python -m scripts.train.train --rung <preset> --id <NNN-slug> --tokens <1e9|2.5e9> --micro-batch 4 --seed <s>
```
The trainer starts DDP on all visible GPUs itself, refuses to overwrite an existing id
(`--resume` continues one), and writes `config.yaml`, `log.jsonl`, `summary.json` and a
`results.md` stub. Sizes: `screen` 1 B tokens, one seed (≈ 6–11 h); `small` 2.5 B, two seeds
(≈ 14–17 h each); `medium` 7 B, one seed. Next free ids: **ladder 220, rig 059**; ids are
never reused (burnt: 101–105, 118, 123–129, 139; `109` and `182` are partial).

**A queue:** runs are chained by a shell script that waits for its predecessor's
`QUEUE DONE` line, merges the code branch, runs `ruff` and the unit suite as a gate, records
the gate commit, refuses to continue if `model/`, `scripts/` or `costmodel/` changed since,
and logs `START` / `END … exit <rc>` per run. `ops/queues/queue_screen_29.sh` (merge, gate,
a rig with an internal stop condition, a report) and `queue_small_15.sh` (a gated pair with
probes) are the templates. While a queue runs, only docs and experiment write-ups are
committed to `main`.

**A write-up** (`experiments/<id>/results.md`; `214`, `219` and rig `057` are good models):
the command, hardware, code commit, dates; which H it bears on and the verdict (supports /
weakens / silent) by the run's ADR and ADR-013's bands (σ = 0.0030; 2σ = 0.0059 "within
noise", 4σ = 0.0119 "beats"; unrounded 0.00296 for σ multiples); numbers with units; the eval
curve against the comparator; run health (wall-clock accounted, tokens/s, `n_thermal`);
limits; one paragraph of interpretation. The first seed of a pair is reported per-seed and
provisional; the verdict is taken on pair means. Then: `docs/03` row, `docs/09` if a verdict
moved, a `docs/04` session-log entry (newest first), CLAUDE.md §Current phase, README counts.

**Commit and push:** prefixes `docs:`, `model:`, `sim:`, `cost:`, `exp:`, `chore:`. `origin`
pushes to both GitLab and the GitHub mirror; push after every write-up and check both hold
the commit (`git ls-remote`). On this rig IPv6 is broken: `GIT_SSH_COMMAND="ssh -4" git push`.

## 8. Things that have cost time

- **Thermal:** read `n_thermal` in `log.jsonl`, never `n_throttled` (the power cap, which a
  healthy card hits more). A throttled card invalidates throughput, not loss.
- **Driver upgrades under a live queue** kill every run that has not initialised (`123`–`129`).
  Hold the driver while anything is queued.
- **CPU-side probes beside a DDP run** cost it 3–12 %. Probes run on idle GPUs.
- **Power outages** left `109` and `182` partial; checkpoints are ≤ 30 min apart and
  `--resume` works, but a resumed run is noted as such in its results.
- **The auxiliary-loss confound (I33)** and the segment-mean fix (ADR-038) changed the L5d
  family's comparator: arms trained after ADR-038 compare against `205`/`206`, after ADR-085
  against `207`/`208`. Arms with $N_e$ ≥ 128 compare against `211`/`212` (ADR-089). Check the
  comparator in the arm's ADR, not by family name.
- **L8e's table** (1.61 B parameters in host RAM) is not parameter-matched to anything; say so
  whenever its gain is quoted.
- **One seed is not a verdict** at `small`; at `screen` and 8 k one seed is all there is, and
  the write-ups say "at one seed".
- **Session memory:** earlier sessions kept notes in Claude Code's per-project memory on the
  rig. Everything in them that matters is in this document, CLAUDE.md and `docs/04`; nothing
  needs to be recovered from there.
