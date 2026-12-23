# CLAUDE.md — bigmoe

Research project: an LLM architecture derived from Bjarke Hammersholt Roune's 19-point note "The big-DC MoE LLM design" (`docs/source/`). Everything from the note is a hypothesis until measured.

## Start of every session
1. Read `README.md` (map of the project), then the doc relevant to the task.
2. Check `docs/04-decision-log.md` — accepted ADRs are binding until a new ADR supersedes them.
3. Check `docs/03-research-plan.md` §5 for the current phase.
4. Picking the work up cold (new session, new machine, new person): `docs/10-handoff.md`.

## Hard rules
- **Spec first.** Behaviour lives in `docs/01` (model) and `docs/02` (systems). Change the doc, add an ADR to `docs/04`, then change code. If code and doc disagree, the doc wins until an ADR says otherwise.
- **Ablation ladder is the order of work.** Never switch on two new ladder features in one experiment unless the ladder step says so.
- **Baselines travel with every experiment**: matched-FLOPs dense and matched-FLOPs fine-grained MoE at the same token budget. L1 (8 experts, top-2) is coarse; the fine-grained layered baseline is L1-fg (ADR-094). Match FLOPs *as built* (ADR-093), not by the 12-block dense figure.
- **Notation is fixed** in `docs/01 §1`. Use `d, U, k, N_e, r_t, c_t, p_t, E/M/F, W` etc. Don't invent parallel names.
- **Report units, not adjectives.** FLOPs/token, bytes/token/iteration on the fabric, latency/iteration, tokens in flight, utilisation. "Faster" is not a result.
- **Hypotheses by number** (H1–H19 map to the note's points P1–P19; H20–H26 are the Embla follow-ups, `docs/03 §2.1`). Every `results.md` states which H it bears on and whether it supports, weakens, or is silent on it.
- **Experiments are append-only.** `experiments/<id>/` with `config.yaml` and `results.md` (numbers, seeds, hardware, wall-clock, one-paragraph interpretation). New run → new id.
- **Simulation is the source of truth for systems claims.** No hand-wavy network arguments; run `sim/`.
- **Unknown → question, not guess.** Add to `docs/04 §Open questions`.
- **Don't "fix" the note silently.** Disagreements go in `docs/00` or `docs/04`.
- **The author's answers** (`docs/04 §Author's answers`) settle *intent* — what the design means — not performance. A confirmed intent is still a hypothesis to measure.
- **Hardware numbers are scenario inputs**, never constants in code. Each number in `sim/scenarios/*.yaml` carries a source line.

## Compute envelope (`docs/06`)
- One workstation: 4 × RTX 3060 12 GB (Ampere, SM 8.6), Threadripper PRO 3945WX (12 cores), 256 GB DDR4 (251.5 GiB), no NVLink, no PCIe P2P — NCCL bounces through host memory.
- Sizes: `screen` (1 B tokens, 1 seed) → `small` (2.5 B, 2 seeds) → `medium` (7 B, 1 seed, FSDP). No config may exceed 10 GB per GPU. No run > 1 node-day without a finished `screen` of the same config.
- Training uses DDP with all experts replicated at `screen`/`small`; cross-GPU expert or tensor parallelism exists only in the measurement scripts for S0/S10.
- Ampere has no FP8/FP4: those are fake-quant, quality-only. 2:4 sparsity is real at inference shapes (`bench_sparse24`).
- Per-iteration external retrieval is not feasible in training here: L8 = GPU product-key memory; L8b = chunk-level retrieval (ADR-057: exact GPU search once per 16 tokens, computed online — that amends the offline clause of `06 §5.1`; L8 itself closed at `screen`).
- Use measured numbers from `scripts/bench/` (recorded in `sim/scenarios/local_3060.yaml`) for every budget and throughput claim; the nominal specs in `docs/06 §1` are placeholders.

## Code conventions
- Python ≥ 3.11, PyTorch. Type hints everywhere. `ruff` clean. `pytest` for `sim/`, `costmodel/`, and unit tests of `model/` blocks (shapes, causal masks, stream visibility, halting/ragged-depth semantics).
- `model/` is a *reference implementation*: readability over speed. Simulated hardware quantisation (`U`, `s_min`) is a config knob that sets `d_ff` and reported utilisation — no custom kernels in Phases 0–2.
- `sim/` is a discrete-event simulator (SimPy or hand-rolled event loop). All parameters in one dataclass; every scenario is a YAML in `sim/scenarios/`. If it becomes too slow, port the hot loop, not the model.
- `costmodel/` functions are pure and unit-tested against the worked examples in `docs/01 §10` and `docs/02 §2`.
- Commit prefixes: `docs:`, `model:`, `sim:`, `cost:`, `exp:`, `chore:`.

## Current phase
**Phase 3 ladder work (the Embla follow-ups at `small` and 8 k), with Phase 2's simulator checked on the rig only (a composition check, not a calibration: ADR-097).** Next: ADR-094's `screen` checks (`queue_screen_30`), then the brainstorm. Phase 0 exited 2026-09-02 and Phase 1 on 2026-11-02 (`docs/03 §5`). This section holds what a session needs to act; the history is `docs/04 §Session log` (condensed here on 2026-12-03, nothing was dropped from the log), the digest is `docs/09`, and per-hypothesis status is `docs/03 §1`.

### Running and queued (updated 2026-12-23: `queue_screen_30` **running** since 10:20, gate `72d3360`)
Each queue is `/mnt/nvme/<name>.sh` (copied to `ops/queues/` on 2026-12-13), logs to `<name>.log`, and waits for its predecessor's `<timestamp> QUEUE DONE` line.

| Queue | Runs | Reads | State |
|---|---|---|---|
| `queue_small_13` | `211`/`212` L5-ne128 EQB per step, then the routing probe | H26 clause 3 by ADR-079 §3 vs `138`/`142` | **done 2026-12-06**: pair 2.9513, −0.0074 vs `138`/`142` (2.5σ) → H26 clause 3 *supported* at two seeds, not "beats"; ADR-064 accepted for $N_e$ ≥ 128 only (ADR-089) |
| `queue_small_14` | `213`/`214` L5f | H25 by ADR-084 §3 vs `132`/`133` | **done 2026-12-07**: pair 3.0341, −0.0407 vs `132`/`133` (13.7σ) → beats L5 at `small`; 21.3 % of the L5–L1 gap → H25 *weakened* at two seeds (0.0011 past the line); a combined arm is parked for the brainstorm (I51) |
| `queue_screen_28` | merges `l8e-updater` → gate → rig `055` (L8e step-time gate) → rig `056` (8 k sizing) → `215`/`216`/`217` at 8 k | ADR-087 §2; H20 and H21 at 8 k by ADR-086 §3 | merged `2f5c214`; rig `055` **PASS** (1.153×, 4.62 GiB); rig `056` passed (3.97 / 3.98 / 4.21 GiB); **`215` done 2026-12-08: 3.3549** (−0.0062 vs `159`, 2.1σ, no question; +0.0190 vs `158`, H15a's 8 k end stays supported; 26.0 h); **`216` done 2026-12-09: 3.3248** (−0.0301 vs `215`, 10.2σ → H20's loss clause supported at 8 k at one seed, beats L5d-8k; −0.0111 vs `158`, 3.7σ, not read; 26.0 h); **`217` done 2026-12-11: 3.3278** (+0.0030 vs `216`, 1.0σ → H21's loss clause met at 8 k at one seed; 28.0 h); both of ADR-086 §4's conditions hold (I52); evals in `217`'s results.md (lead over `215` in every position bucket; schedule cost +0.003 to +0.005 past 1 k, flat to 8 k; eval $K_{sel}$ 64–512 within 0.002; no arm copies); **QUEUE DONE 2026-12-11 02:55** |
| `queue_small_15` | `218`/`219` L8e, only if `post_queue28/l8e_gate` says PASS | H24 by ADR-087 §5 vs `132`/`133` | **done 2026-12-12**: `218` 2.9889, `219` 2.9914; pair 2.9901, −0.0846 vs `132`/`133` (28.6σ) → H24's first clause *supported* at two seeds; 44 % of the L5–L1 gap, lead still shrinking; step 1.15× L5's, host RAM peak 39.9 GiB; ADR-065's second test is with the user (I53) |
| `queue_screen_29` | merges `qat-ft` → gate → rig `057` (QAT fine-tune of `116`/`117`/`132`/`133`) | H3's FP4 clause by ADR-088 §4 | **done 2026-12-12 16:50** (merged `de07a01`): all four reproduction checks PASS; Δ96 = +0.0191 on L5 (`132`/`133`) → H3's FP4 clause *weakened* at `small` on L5; +0.0176 on L0 (`116`/`117`) → middle band, no verdict, 0.0002 under the line (I54); gap flat from 96 to 192 steps; 4.83 h |
| `queue_screen_30` | **aborts unless `excludepkgs=*nvidia*,akmod*` is active**, merges `audit-fixes` → gate → `220` L1-fg (mb 1, ≈ 12.7 h) → `221`–`226` L0/L1/L5 at lr 3e-4 and 1.2e-3 (≈ 31 h) → report in $\sigma_\Delta$ | ADR-094: L1-fg vs `106`; each lr arm vs `100`/`106`/`110` | **running**: launched by the user 2026-12-23 10:19 (exclude restored); merged `audit-fixes` → `72d3360`, gate passed 10:20; `220` at ≈ 19.8 k tok/s, 8.45 GiB (≈ 14 h); queue ETA ≈ Dec 25 midday |

- **System update done 2026-12-14:** kernel 7.3.8-200.fc44, NVIDIA 620.85.02 (`06 §1`); rig `058` re-checked L5's step at 0.998× rig `055`'s, so throughput numbers carry over. **Before arming any queue, check that `excludepkgs=*nvidia*,akmod*` is back in `/etc/dnf/dnf.conf`** (commented out since the update; the user's to restore).
- **While a queue runs:** commit docs and experiment write-ups only; never touch `model/`, `scripts/`, `costmodel/` on main. Code goes on a branch that a queue merges and gates.
- **Branch merged by the running queue:** `audit-fixes` (worktree `../vidarr-audit`, to remove when the queue is done; ADR-093/094/095/096 code), merged by `queue_screen_30` as `72d3360` and gated. **Note:** after it merges, the trainer writes `val_loss_clean`, saves L8e's full table state, and L8b's neighbours shift ≈ 1e-5 against `178`/`179`/`181`.
- **Branches merged by queues:** `qat-ft` by `queue_screen_29` on 2026-12-12 (`de07a01`), worktree removed. `l8e-updater` was merged by `queue_screen_28` on 2026-12-07 (`2f5c214`) and its worktree removed.
- **No CPU probes beside a DDP run** (they cost it 3–12 %); with the GPUs idle, run probes on GPU.
- A queue that logs ABORT or FAILED, or a run that dies without an END line: diagnose and report; anything needing a code change or an ADR waits for the user.
- **Next free:** ladder id 220 (`220`–`226` reserved for `queue_screen_30`, so 227 for anything else), rig id 060, ADR-098, I62. Burnt ladder ids: 101–105, 118, 123–129, 139; `109` and `182` are partial records (power outages).
- **Audit of 2026-12-23** (rig `059`, `docs/04` session log): no leak and no arithmetic error. **ADR-090–097 accepted the same day** (the user: "Accept your recommendations for I56 to I60"): differences are read in $\sigma_\Delta = \sigma\sqrt{1/n_a+1/n_b}$, one-seed readings by ADR-066 §1 for every H, a reading within 0.5 $\sigma_\Delta$ of a line is indeterminate (ADR-090); H3's FP4 line is ADR-013's 0.0119 (ADR-091); H17 silent (ADR-092); FLOPs reported as built, summaries lead with L5 vs dense (ADR-093); L1-fg and an lr check before H6 is read again (ADR-094); `val_loss_clean` beside `val_loss` (ADR-095); latent defects fixed on branch `audit-fixes` (ADR-096); H26's confound recorded and S0's point (a) a composition check (ADR-097).
- **Open with the user:** I61 (a 1.5e-4 offset between a single-GPU re-score and the recorded final eval, not from the branch; recommended: re-score `220` once and act only if it varies by arm); I55 (driver 620's `reliability` clock-event bit, active under load, not in `n_thermal`: log it? recommended: read the release notes first); I53 (H24 supported at `small`: does anything follow for L8e — ADR-065's second test, a `medium` run, or nothing now? recommended: nothing now, brainstorm); I52 (H20 beats its comparator and H21 is silent at 8 k at one seed, so ADR-086 §4's trigger holds: run an 8 k confirmation, and in what form? recommended: no run now, brainstorm). **Parked for the post-ladder brainstorm (not queued):** I51, a combined arm of L5f with L5c or L5e (ADR-084 §4; the user, 2026-12-07); I49, a chunked global cache (one $\mathcal{G}$ entry per chunk of tokens; the concept-model / H-Net question), for the post-ladder brainstorm. Proposed and waiting on results: ADR-065 (L8e beside L8b-pv, on `218`/`219`), ADR-024/028 (Phase 2–3 systems).

### Reference numbers
- σ = 0.0030 nats, one run's spread, from twelve `small` pairs (unrounded 0.00296, ±20 %). The same σ is used at `screen` and 8 k, where it was never measured. **Read every difference against $\sigma_\Delta = \sigma\sqrt{1/n_a+1/n_b}$ (ADR-090):** pair vs pair 0.0030 (2 $\sigma_\Delta$ 0.0059, 4 $\sigma_\Delta$ 0.0119); one seed vs one seed 0.0042 (4 $\sigma_\Delta$ 0.0168); one seed vs a pair 0.0036.
- $L_{ref}$: `screen` 3.3358 (`100`), `small` 2.9958 (`116`/`117`).
- `small` pairs: L1 2.8839 (`130`/`119`), L2 2.8851 (`120`/`121`), L5 3.0748 (`132`/`133`), L5-ne128 2.9587 (`138`/`142`), L5-ne128 EQB per step 2.9513 (`211`/`212`), L5-pm 2.9321 (`160`/`161`), L5f 3.0341 (`213`/`214`), L5d-segmean 3.0885 (`205`/`206`, the comparator for L5d-family arms trained after ADR-038), L5h 3.0755 (`207`/`208`, the comparator for new L5d-family arms after ADR-085), L5g 3.0883 (`209`/`210`), L8e 2.9901 (`218`/`219`).
- `screen` bases: L5 3.3328 (`110`), L5-ne128 3.2232 (`112`), L5d-segmean 3.3443 (`162`), L1 3.2048 (`106`); 8 k: L5 3.3359 (`158`), L5d 3.3611 (`159`, aux summed), L5d-segmean 3.3549 (`215`), L5h 3.3248 (`216`), L5h with `[F,S,S,S] × 2` 3.3278 (`217`).
- `medium`: L5 2.7250 (`180`), L8b-pv 2.7276 (`181`).

### Verdicts so far
- **FLOPs as built** (`python -m scripts.analysis.flops_as_built`, after `audit-fixes` merges): L0 0.566, L1 / L1-fg 0.573, L5 family 0.600–0.603, L5e 0.647, L5d/L5h family 0.574 at 2 k; at 8 k L5 0.940 vs the L5d family 0.800 (+17.4 %).
- **Lead with this (ADR-093):** the design point L5 ($N_e$ = 8) is +2.64 % *worse* than dense L0 at `small`, at +5.9 % FLOPs as built (0.600 vs 0.566 GFLOP/token); every $N_e$ = 8 recurrent arm is still worse than dense; L8e only ties it (−0.0057, 1.9σ). L5-ne128 beats dense by 1.24 % at 2.2× its non-embedding params, the MoE's gain (L1 −3.74 %).
- **H2** quality clause supported at `small`. **H6** weakened at two seeds at matched params (L5-pm +1.67 % vs L1; I29 closed), against a coarse L1 at an untuned lr and +4.8 % FLOPs as built in L5-pm's favour (0.601 vs L1's 0.573); re-read after ADR-094's L1-fg and lr check. **H8** weakened (L7b +0.58 %). **H13** weakened and closed (L3, L3b, L3c; ADR-044). **H15a** supported at 2 k (two seeds); silent at 8 k (one seed, +0.0190 vs `215`; ADR-090).
- **H7** closed silent at `screen` (ADR-046): the ladder keeps fixed $r$ = 8. **H4** closed at `screen` (ADR-048): $g$ = 1 stays.
- **H17** silent at `small` and `medium` (ADR-092: the ARC test was never run, the substitute passed inside its own seed spread, the control gained more); the arm stopped (ADR-075). L8/L8q/L8k closed (ADR-057).
- **H20** loss clause supported at two seeds; ADR-085 makes the bridged cache ($j_b$ = 1) the L5d family's default at 2 k; at 8 k beats its comparator at one seed (`216` − `215` = −0.0301, 7.2 $\sigma_\Delta$). **H21** loss clause supported at two seeds; the schedule is an S6 input, not a default; at 8 k on L5h silent at one seed (`217` − `216` = +0.0030); the reads saving is notional as built (S iterations mask, not skip).
- **H22** silent (ADR-090: +0.0152 is 3.6 $\sigma_\Delta$) and **H23** not supported, both closed at `screen` (ADR-082, ADR-081). **H24** first clause supported at `small` (two seeds: L8e −0.0846 vs the L5 pair, 44 % of the L5–L1 gap, 1.61 B table parameters not matched, lead still shrinking; −0.0840 / −0.0820 on the de-duplicated held-out set). **H25** at the line, indeterminate, at `small` (two seeds: L5f beats L5 by 0.0407 and closes 21.3 % of the L5–L1 gap, 0.0011 = 0.37 $\sigma_\Delta$ from the line; ADR-090). **H26** clause 3 supported at `small` (two seeds, $N_e$ = 128; −0.0074, not "beats"; confounded: EQB also drops the aux loss, ADR-097), clause 1 supported, clause 3 silent and clause 2 silent pointing against at `screen`. By ADR-089 (2026-12-07) new arms with $N_e$ ≥ 128 set `router.balance: eqb_step` and compare against `211`/`212`; $N_e$ = 8 keeps ADR-004's bias update; presets are unchanged. **H3** FP4 clause weakened at `screen` on every arm and at `small` on L5 (+0.0191) and L0 (+0.0176) (rig `057`, 96 QAT steps; ADR-091, I54 closed), for E2M1 in groups of 64.
- Side results: L8e −2.75 %, L5c −1.70 %, L5f −1.32 % and L5e −0.96 % vs the L5 pair at `small`; I33's aux confound is not measurable (every L5d verdict stands).
- **Systems:** `sim/` milestone 1; S0's point (a) passes on the rig (`038`) as a composition check, not a calibration (ADR-097: a held-out configuration, predicted before measured, is owed); I1 inconclusive on I39 (`039`), so **no S-result may be quoted**; I35 open ($w_{max}$ has no value).


**Read `docs/04 §Session log` from 2026-09-10 before trusting any throughput number.** Thermal throttling on the pre-rebuild layout invalidated `014-train-step-rungs` entirely, and I21 was opened on the artefact. Both are settled: `018`/`026` are the per-rung table (DDP and single-GPU), `024` closed I23, and the rig now holds four cards at full clock indefinitely. A throttled card invalidates throughput numbers but not loss numbers (`06 §7`), and the field to read is **`n_thermal`**, never `n_throttled` — the latter counts the power cap, which a healthy card hits more often, not less.
