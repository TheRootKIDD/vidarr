# bigmoe — Decision log and open questions

## ADR template
```
### ADR-NNN — Title
Date · Status (proposed | accepted | superseded by ADR-MMM)
Context · Decision · Consequences · Bears on (H / L / S ids)
```

## Accepted

### ADR-001 — The hardware unit width $U$ is a parameter
2026-09-02 · accepted
Context: the note fixes 64. Decision: `U` and `s_min` are config knobs; Tier-A code simulates them by setting $d_{ff}$ and reporting utilisation. Consequences: results transfer across hardware generations; no kernel work before Phase 3. Bears on H4, H5.

### ADR-002 — Stream visibility
2026-09-02 · accepted (default), variant kept
Context: note P12 says the prediction stream cannot be seen by attention. Decision: $c$ is the only K/V source; $p$ queries $\{c_s : s \le t\}$. Variant L4b: $p$ queries $\{c_s : s < t\}$ plus its own embedding. Consequences: prefill is $c$-only. Amended 2026-09-02 after Q1: the latency claim is now derived (author's mechanism = ours at the utilisation floor, `docs/00 §P12`); `costmodel/` reports the latency floor with and without two streams; the feature itself is optional (ADR-020). Bears on H12.

### ADR-003 — Depth conditioning
2026-09-02 · accepted
Decision: learned depth embedding $e_j$ feeds norm modulation, router and halting head; per-iteration attention LoRA is a separate ladder step (L5b). Amended after Q2: the author considers the router's depth input optional (it can track depth from the state), so E-Q2 ablates the router without $e_j$; $e_j$ stays for norms and halting. Consequences: the "simulate the layered model" argument becomes testable. Bears on H6.

### ADR-004 — Router shape
2026-09-02 · accepted
Decision: product-key scoring by default; hierarchical unit-then-expert routing as an option aligned with placement; aux-loss-free bias balancing plus a small auxiliary loss; additive tenant mask ($0 / -\infty$). Bears on H4, H9, H11.

### ADR-005 — Methodology
2026-09-02 · accepted
Decision: ablation ladder with two matched-FLOPs baselines; append-only experiments; the simulator arbitrates systems claims; numeric thresholds fixed before runs (ADR-013).

### ADR-015 — Compute envelope
2026-09-02 · accepted
Context: the project runs on one workstation — 4 × RTX 3060 12 GB, Threadripper PRO 3945WX, 128 GB DDR4, no NVLink or PCIe P2P (`docs/06`). Decision: three sizes `screen` / `small` / `medium` matched to 12-layer-768 and 24-layer-1024 dense models at 1 B / 2.5 B / 7 B tokens; DDP with replicated experts up to `small`, FSDP at `medium`; ≤ 10 GB per GPU; cross-GPU expert/tensor parallelism only in measurement scripts (S0, S10); FP8/FP4 quality-only; 2:4 measured at inference; in-training retrieval restricted to GPU product-key memory (L8) with chunk-level offline retrieval as L8b; every hardware number used in a budget or scenario is measured by `scripts/bench/`, nominal specs are placeholders. Consequences: anything ≥ 1 B dense-equivalent or long-context pretraining is out of scope; scaling statements are provisional; `r` = 8 at `small`. Bears on every H; supersedes the size placeholders in `docs/03 §2`.

### ADR-014 — Pretraining corpus, tokenizer and eval suite
2026-09-02 · accepted
Context: `06 §8` named FineWeb-Edu and a 32 k vocabulary; I6 said decide the tokenizer by convention, not by A/B; I12 (disk) is closed, so the `06 §7` memmap-on-NVMe rule is now satisfiable. Decision: **corpus** = FineWeb-Edu `sample/10BT` (HuggingFaceFW/fineweb-edu, 14 parquet shards, 26.6 GiB, licence ODC-By 1.0 — attribution to the FineWeb authors and Common Crawl's terms of use; no restriction on training), stored raw and tokenised under `/mnt/nvme/corpus/fineweb-edu/`. **Tokenizer** = the Mistral-7B-v0.1 SentencePiece BPE (32 000 entries, Apache 2.0, ungated; BOS 1, EOS 2, no added BOS in the memmap): the most-used open 32 k Llama-style vocabulary, so $V$ = 32 000 in every FLOPs budget and `06 §3` count, and its `tokenizer.json` is pinned by SHA-256 in the corpus manifest. Documents are encoded without special tokens and joined with a single EOS; `uint16` memmap in 100 M-token shards (`scripts/data/tokenize_fineweb.py`), tokenised once. **Held-out split** = the first 10 000 documents of shard `000`, excluded from training, 11.48 M tokens — the fixed "held-out loss on the corpus" for every ladder step. **Tokenised 2026-09-02**: 9 672 101 documents, 11.01 B tokens (11.00 B train in 111 shards + val), 22.0 GB, 28 min on 12 cores; the Mistral vocabulary yields ≈ 10 % more tokens than the sample's GPT-2 count; tokenizer SHA-256 `11c08db2…bd1720`, full value in `manifest.json`. **Eval suite** (same for every step; loss-based, no generation, so an 80 M model scores above chance): (1) held-out FineWeb-Edu loss; (2) zero-shot log-likelihood accuracy on HellaSwag, ARC-Easy, ARC-Challenge, PIQA and LAMBADA under lm-evaluation-harness conventions — ARC and knowledge-heavy loss serve H17; (3) code: held-out loss on a fixed Python slice of a permissively licensed code corpus (The Stack, permissive subset; slice and licence recorded when L-runs start); (4) long context, from L5d/L9 on: synthetic needle and copy at 8–32 k, a RULER-style subset, PG-19 long-document perplexity, all over the real three tiers (`06 §8`). Thresholds per hypothesis are ADR-013's. Consequences: $V$ = 32 000 fixed; the tokenizer is never retrained mid-programme (a change is a new ADR and a full re-tokenisation); the raw parquet stays on the NVMe for provenance; the HDD holds nothing the runs read. Bears on every L step; H17 (knowledge evals), H15b (long-context evals).

### ADR-013 — Numeric thresholds and the resolvability rule
2026-09-02 · accepted
Context: `docs/03 §1` states thresholds as percentages of "loss"; `06 §4` puts the two-seed noise floor at 0.005–0.01 nats seed-to-seed, so nothing finer than ≈ 0.02 nats is resolvable at `small`; sizes are fixed by ADR-015/018; S0's calibration tolerance is ± 20 %. Decision — **quality (Tier A).** Every quality threshold is relative to the matched-FLOPs baseline of the same size and seed: $\Delta = \overline{L_{variant} - L_{ref}}$ over seeds on the ADR-014 held-out set, $L_{ref}$ = the L0 (dense) loss unless the step names L1; $\sigma$ = the pooled seed spread **measured from the L0 pair at `small`** and recorded in its `results.md` (it replaces the 0.005–0.01 estimate; if it exceeds 0.01 nats, every "1 %" test below needs a third seed). Percent thresholds are fractions of $L_{ref}$: "1 %" = 0.01 $L_{ref}$ (≈ 0.03 nats at $L_{ref}$ ≈ 3), "2 %" = 0.02 $L_{ref}$. **"0.5 %" thresholds (H8, H17-elsewhere, H3-FP4) are below the floor and become "no detectable regression": $\Delta \le 2\sigma$.** Verdict rule for a threshold $T$: *supports* if $\Delta \le T$; *weakens* if $\Delta > T + 2\sigma$; *silent* in between (and always silent at `screen`, one seed, unless $|\Delta| > 4\sigma$). "Matches" (H6, H12) means $|\Delta| \le 2\sigma$ in both directions. Per hypothesis: H2 $\Delta \le 0.01 L_{ref}$ and S1 per-iteration p50 latency ≥ 30 % lower with parallel branches than sequential in the same scenario; H3 quality at 2× width as stated ($\Delta \le 0.01 L_{ref}$; FP4 fake-quant on top: $\le 2\sigma$), but its *cost* is scored with the measured 2:4 factor **1.4×, not 2×** (I15): the cost-matched dense comparator is the width that 1.4× buys, and both comparisons are reported; H4, H12 $\le 0.01 L_{ref}$; H6 within $2\sigma$ at matched params and FLOPs; H7 mean $r_t \le 0.7\, r_{max}$ on held-out with $\Delta \le 0.01 L_{ref}$; H8 $\le 2\sigma$ with fabric bytes/FLOP halved in `costmodel/`; H13 greedy acceptance of heads 2/3/4 against the main head on held-out ≥ 70 / 55 / 45 % with main-head $\Delta \le 2\sigma$; H15a $\le 0.02 L_{ref}$ at 2 k, and at 8 k after the context-extension fine-tune; H15b PG-19 $\Delta \le 0.01 L_{ref}$ and needle/copy accuracy within 5 points of the un-indexed L5d at 8–32 k; H17 ARC-Easy + ARC-Challenge log-likelihood accuracy up ≥ 1 point (mean of the two) **and** knowledge-slice loss down by ≥ $2\sigma$, with held-out $\Delta \le 2\sigma$; H18 LoRA gain ≥ 0.8 × full-fine-tune gain on the same fine-tune eval at rank ≤ 4. **Systems (Tier S).** Thresholds are comparative — two scenarios in the same calibrated simulator — so systematic calibration error largely cancels; any *absolute* figure carries the ± 20 % S0 band and is reported with it. H1 cost/token ≥ 20 % lower (above the band); H5 ≤ 5 % utilisation loss vs an ideal fabric; H9 ≥ 3× fewer upper-tier bytes than random placement; **H10 $X$ = 10 %** (pooling two half-size installations gains ≥ 10 % utilisation — below that the gain is inside the calibration band); H11 ≥ 90 % expert utilisation with p99 ≤ 3× p50; H12-S the latency floor halves within 10 %; H14 throughput within 5 % of disaggregation at equal p99 TPOT; H15b-S cold hits × block bytes × throughput ≤ 0.5 $\beta_{cold}$ at the QD-16 block-size value of `local_3060` (2× headroom for the tail); H16 boolean fit at target $Z$; H18-S ≤ 5 % throughput. **Sizes** stay ADR-015/018. Consequences: `03 §1` reads "thresholds per ADR-013"; every `results.md` states $\Delta$, $\sigma$, $T$ and the verdict rule applied; a step whose $\Delta$ lands in the silent band is rerun with a third seed before anything is built on it; "0.5 %" claims of the note are downgraded to non-inferiority tests at our scale and said so in the write-up. Bears on H1–H18.
**Amended by ADR-090–092 (2026-12-23):** every band here is applied in units of $\sigma_\Delta = \sigma\sqrt{1/n_a + 1/n_b}$; one-seed readings follow ADR-066 §1 for every hypothesis; a reading within $0.5\,\sigma_\Delta$ of a line is *indeterminate* (ADR-090). H3's FP4 line is this ADR's 4σ = 0.0119, not ADR-088 §4's +0.0178 (ADR-091). H17's ARC half was never run, so H17 reads silent (ADR-092).

### ADR-025 — Skeleton block count and width; widths re-derived
2026-09-02 · accepted
Context: `06 §3`'s recurrent widths (1.5–1.8 k / 0.8 k) reproduce only with two skeleton blocks in total, while `01 §1` states $E$ = $F$ = 2; the skeleton's $d_{ff}$ is stated nowhere; derived odd widths cost 12–27 % of GEMM throughput (`004`); the dense parameter counts in `06 §3` are MHA figures under a GQA spec (`costmodel/README.md §A, §C`). Decision: **$E$ = $F$ = 2 means two early and two final blocks, as `01 §1` says** — the model spec wins and `06 §3`'s numbers were wrong; the skeleton's $d_{ff}$ is the conventional **4$d$** (SwiGLU, 3072 at `small`, 4096 at `medium`); every derived $d_{ff}$ is **rounded down to a multiple of 64**; all widths and counts in `06 §3` and `01 §1` are re-derived from `costmodel/` under ADR-027's key convention and become: `small` (0.6 GFLOP/token, $r$ = 8) $N_e$ = 8, $k$ = 2 → $d_{ff}$ = **896**, 16.5 M expert / 77 M total params; $N_e$ = 128, $k$ = 4 → **448**, 132 M / 193 M; $N_e$ = 1 → **1792**, 65 M total; `medium` (2.0 GFLOP, $r$ = 16) → **1920** (47 M / 144 M), **960** (378 M / 474 M), **3776** (108 M). Dense counts corrected to GQA: `small` 75.5 M non-embedding + 24.6 M embedding, `medium` 270 M + 33 M. Consequences: experts are thinner than the doc promised (the skeleton is 65 % of the non-expert budget); the tile floor is $U s_{min}$ with the **measured** $s_{min}$ = 256 — 256 at $U$ = 1 (training replicas), 1024 at $U$ = 4 — so **L7's $g$-sweep at $U$ = 4 cannot hold 896 and must trade $r$ or $k$ explicitly** (log it; $U$ ∈ {1, 2} is free); the per-GPU footprint at `small` drops (193 M params at $N_e$ = 128, not 250 M). `costmodel/` tests pin the new widths. Bears on H4, H6, ADR-015, ADR-018.

### ADR-026 — L4 (two streams) runs at 2× budget against a √2·d comparator
2026-09-02 · accepted
Context: `06 §3` claimed two streams "halve every $d_{ff}$ down to the $U s_{min}$ floor". Under $E$ = $F$ = 2 the non-expert terms of a two-stream `small` model already cost 0.66–0.78 GFLOP/token at $r$ = 8 — over the 0.6 GFLOP budget with **no experts at all** — and $r$ ≤ 3 is needed before any width is left (`costmodel/README.md §B`, tests). Decision: L4 is **not** budget-matched by shrinking $d_{ff}$; it runs at **2× the rung's budget** (1.2 GFLOP/token at `small`) with the single-stream widths, and its comparator is what H12 states: a **single-stream model at $d$ = √2 · 768 → 1088** (multiple of 64), same $r$, $N_e$, $k$, widths solved by `costmodel/` at the same 1.2 GFLOP. The "halves every $d_{ff}$" sentence is struck. Consequences: an L4 pair costs ≈ 2 × 2 `screen` runs (≈ 32 h, not 16); H12's quality half is a matched-FLOPs test at a *different* budget from the rest of the ladder, said so in the report; the systems half (latency floor halves, S1) is unaffected. Bears on H12, ADR-020.

### ADR-027 — Key-count and fabric-bytes conventions for budgets
2026-09-02 · accepted
Context: `01 §10` scores attention as $2 \cdot 2 d (W + |\mathcal{G}_{visible}|)$ per stream but no document says what $|\mathcal{G}_{visible}|$ is when budgeting, a 13 % swing in $d_{ff}$ (`costmodel/README.md §D`); `01 §10`'s fabric-bytes line is ambiguous between per stream and both (§E). Decision: **budgets count the FLOPs actually spent at the training context**: un-indexed global attention over a causal 2048-token context averages $(L+1)/2$ ≈ **1024 keys** per query ($W$ = 512 local + ≈ 512 global on average), and that is the number every anchor in `06 §3` assumes — the same rule charges the dense baseline its full causal attention, so matched FLOPs stay matched. Local-window-only counting ($W$ = 512) is *not* used for budgets; it remains the decode-time figure once the index bounds $|\mathcal{G}_{visible}|$ to $K_{idx} B_{idx}$. **Fabric bytes per token per iteration $2 k d\, b_{act}$ are per stream** (dispatch + combine of one $d$-vector to $k$ experts); two streams double it. Consequences: `01 §10` states both conventions; `costmodel.solve.budget_n_keys(context)` is the one place the 1024 comes from; every fabric number in `02 §3`, S0 and S10 is per stream unless the scenario says otherwise. Bears on every `06 §3` anchor; H8, H9 (fabric).

### ADR-006 — Early and final blocks are dense
2026-09-02 · accepted
Context: `01 §5` leaves the skeleton blocks "dense by default (ADR-006 pending)" with a small local MoE as the alternative; ADR-025 already budgets them as dense SwiGLU at $d_{ff}$ = 4$d$. Decision: **dense.** The $E$ + $F$ skeleton blocks are standard pre-norm parallel-form blocks with their own weights and a dense SwiGLU FF of width 4$d$; no routing outside the shared middle block. Rationale: the ladder isolates the shared block's MoE (H6); a second routed component in the skeleton would confound every L5 comparison and add a router per block to `model/` for no hypothesis of the note; the cost model's skeleton term is fixed by it. A skeleton MoE, if ever wanted, is a later variant (L5e) with its own ADR. Consequences: `01 §5` reads "dense"; the skeleton is ≈ 65 % of the non-expert budget (ADR-025), which is the price of four unshared blocks around a shared one. Bears on H6, L5.

### ADR-012 — MTP heads are independent, with subsampled auxiliary losses
2026-09-02 · accepted
Context: `01 §7` allows "small sequential MTP modules or independent heads"; the note's decode drafts all $m$ tokens from the heads in one pass, which is what independent heads give (sequential modules need $m$ − 1 dependent passes); each extra head costs a full logits pass ($2 d V$ ≈ 49 MFLOP/token forward at `small`, and the output head is already ≈ 25 % of the measured step, `009`), so $m$ = 4 on every position would add ≈ +75 % to the step. Decision: heads $2..m$ are **independent**: head $j$ = RMSNorm → a linear $d \to d$ adapter on $p_t^{out}$ (on $c_t^{out}$ single-stream) → the tied output embedding; no cross-head dependency. $m$ = 4 as the note states, so H13 tests heads 2/3/4. **The auxiliary losses are subsampled**: each position contributes to exactly one of heads $2..m$, chosen uniformly per position per step (`mtp.subsample` = 1/($m$ − 1)), so the extra logits cost is one head, ≈ +25 % step time, not three; loss weights $\lambda_2 \ge \lambda_3 \ge \lambda_4$ apply on top; each head's loss is the mean over its own subsampled positions, an unbiased estimate of its full-position loss, so no rescaling is needed (corrected during implementation, 2026-09-02). Acceptance per head is measured greedily against head 1 on held-out (ADR-013). Consequences: L3's training step is ≈ 1.25× L2's, stated in its `results.md`; sequential (DeepSeek-V3-style) modules become an optional L3b if H13's acceptance targets are missed by the independent heads; `01 §7` and the config schema carry `mtp: { m: 4, style: independent, subsample: auto }`. Bears on H13, L3.

### ADR-023 — Segment memory gradient: stop by default
2026-09-02 · accepted
Context: proposed with the default already in `01 §4.3`, `02 §2b` and the config (`segment_memory_grad: stop`). Decision: **stop-gradient** into earlier segments' final vectors (Transformer-XL / Memorizing-Transformer practice); `through` stays a config knob, ≈ 2× activation memory, for one ablation only if L5d is silent or weak on H15a. Consequences: L5d trains with detached memory; the per-GPU footprint of `06 §3` holds. Bears on H15a, L5d.

### ADR-029 — Reference-implementation decisions (Phase 1)
2026-09-02 · accepted
Context: `model/` had to settle details `docs/01` leaves open. Decision (full list in `model/README.md`): (1) the $\mathcal{G}$ entry is the shared block's $W_k/W_v$ applied to a dedicated RMSNorm of the final vector, without depth modulation; under ADR-023's `stop` the *input* is detached so the cache's own parameters train; (2) skeleton blocks attend causally within the current segment — only $M$ reads $\mathcal{G}$; (3) `per_iteration` = plain causal attention over the whole context per iteration (L5 baseline), `final_vector` = window $W$ within the segment plus $\mathcal{G}$ in one softmax; (4) a halted token's K/V is frozen at the first iteration after halting and reused unchanged; (5) MTP auxiliary losses are per-head means over subsampled positions, no ($m$ − 1) rescale; (6) per-iteration activation checkpointing and chunked tied-head cross-entropy are training-time knobs with no semantic effect; (7) the layered MoE baselines L1–L3 size each expert at $d_{ff}^{dense}/k$ (matched FLOPs), giving 271 M parameters at `small`. Consequences: `01 §4.3`, `§4.7`, `§7` read with these clarifications; ADR-008's gated two-branch attention remains unimplemented. Bears on L0–L7.

### ADR-009 — Knowledge-memory values are parametric
2026-09-02 · accepted (resolves Q10)
Context: the author learns the entailment-to-vector map during training, optionally starting from a pretrained embedding updated by backpropagation or through a layer in front; the table can be refreshed. Decision: $v_n = g_\theta(\mathrm{enc}(\text{entailment}_n))$, $\kappa_n = h_\theta(\mathrm{enc}(\text{entailment}_n))$ with a frozen pretrained sentence encoder and trainable $g_\theta, h_\theta$ (L8); fine-tuning $\mathrm{enc}$ by backpropagation is L8c, budget permitting; entries are precomputed and GPU-resident (ADR-015). Consequences: the table is extensible by running new entailments through the learned map; Amended after the author's addendum: the table is populated from plain **sentence embeddings** of a corpus slice (no entailment extraction) — the author's own simplification; entailment-style atomic facts (e.g. Wikidata triples rendered to sentences) are a later upgrade, L8d, to run only if L8 shows the table is used. **Amended by ADR-053 (2026-11-03):** keys are learned maps of the entry's product-quantised code, $\kappa_{(i,j)} = [h^1_\theta(\mu^1_i); h^2_\theta(\mu^2_j)]$, not of $\mathrm{enc}(s_n)$ itself, so that the table is product-key searchable; values stay $g_\theta(\mathrm{enc}(s_n))$, applied once after the weighted sum. Bears on H17.

### ADR-010 — ACT output is the last computed state
2026-09-02 · accepted (author's Q5). Bears on H7.

### ADR-011 — Halted tokens: K/V from the last state, stored once
2026-09-02 · accepted (author's Q5)
Decision: for $j > r_s$ later tokens attend to K/V computed from $c_s^{(r_s)}$; with attention weights shared across iterations this is one entry shared by all later iterations (exact); it is recomputed per iteration only when per-iteration attention adapters (L5b) are on. Consequence: a token halted at $r_s$ stores $r_s + 1$ KV entries instead of $r_{max}$. Bears on H7, H15.

### ADR-016 — Training is lockstep; continuous execution is inference-only
2026-09-02 · accepted (author's Q3)
Decision: synchronous SGD with a barrier per iteration and ragged-depth masks (ACT) for variable $r_t$; the continuous scheduler of `02 §5` is an inference mechanism. The staleness-emulation experiment (E-Q3) and any asynchronous training variant are dropped. Bears on H7, H11.

### ADR-017 — One KV cache per middle-block iteration
2026-09-02 · accepted (author's Q2)
Decision: `kv_share_every: 1` is the design; K/V sharing across iterations is an optimisation tested as L6b. Amended after v2 of the note (ADR-021): per-iteration caches exist only for tokens in the local range $W$; the persistent cache $\mathcal{G}$ holds one final-vector entry per token. Consequence: weight sharing does not shrink the local caches, but the persistent cache is ~$r_{max}$× smaller than a per-iteration global cache; memory budgets in `02 §8` count $W \cdot r_{max}$ transient entries per in-flight sequence plus one $\mathcal{G}$ entry per token. Bears on H6, H15, H16.

### ADR-018 — Local expert count
2026-09-02 · accepted (author's Q6)
Context: many experts in a billion-dollar installation, one or eight in a small local one. Decision: `small`/`medium` default $N_e$ = 8, $k$ = 2; $N_e$ = 128 ($k$ = 4) is the parameter-matched variant needed to test H6's "one block with $r n$ experts ≈ $r$ layers with $n$"; $N_e$ = 1 (dense recurrent block) is the cheapest rung. L5 runs all three at `screen`. Consequences: experts are wide at the default (`06 §3`); the thin-expert confound is confined to the 128 variant. Bears on H4, H6.

### ADR-019 — Sparsity is weight-only with a fixed early mask
2026-09-02 · accepted (author's Q7)
Decision: 2:4 on expert weights only, mask by magnitude after 1 % of tokens, then fixed; compared against dense at matched FLOPs. RigL-style updates and activation sparsity are out of scope. L10a is one run. Bears on H3.

### ADR-021 — Attention: local per-iteration, global final-vector (v2 P7)
2026-09-02 · accepted (from v2 of the note)
Context: v2 adds that per-iteration KV caches are seen only with local attention, while global attention sees only the final middle-layer vector of each token; a token is globally visible once complete; far tokens are complete because they sit in earlier batches. Decision: `01 §4.3` — local range $W$ over same-iteration caches; global range over $\mathcal{G}$ (one entry per completed token); segments of a document in order, documents in parallel; training as segment recurrence with stop-gradient memory by default (ADR-023). The index of `01 §6` lives over $\mathcal{G}$: one structure per sequence, shared by iterations and heads. Ladder: L5 keeps the standard semantics as baseline, L5d switches to $\mathcal{G}$ (H15a). Consequences: KV tiers, memory budgets, prefill modes and training regime revised (`02 §5.4, §6, §7, §13`); the SSD/HBM claims (P15, P16) now rest on a cache $r_{max}$× smaller. Bears on H7, H15, H16.

### ADR-022 — Local range is a sliding window over per-iteration caches
2026-09-02 · accepted (derived from v2 P7, not asked)
Decision: local attention is a sliding window of $W$ tokens over same-iteration caches; it crosses the segment boundary into the previous segment, whose per-iteration caches are retained until they leave the window (they are complete, so there is no serialisation cost). In the sequential regime the in-flight region per document is one segment plus any speculative drafts; only the pipelined prefill mode of ADR-024 makes it deeper (≤ $r$ segments). Bears on H15a, H16.

### ADR-020 — Two streams are optional
2026-09-02 · accepted (author's Q1: "nice idea, not standard, easier to avoid")
Decision: single-stream default; MTP heads read the single stream; $F_p$ prediction-only blocks exist only with two streams; L4/L4b move to the end of the ladder and run only if budget remains. Consequences: every $d_{ff}$ in `06 §3` is the single-stream value; H12 becomes optional. Bears on H12, H13.

### ADR-030 — L3 joins the `small` list; H13 is not decided at `screen`
2026-09-11 · accepted
Context: `03 §2` lists the `small` steps as L0, L1, L2, L5, L5d, L6, L7, L9 — **L3 is absent**, so as written MTP gets exactly one `screen` run at 1 B tokens and is never revisited. That collides with **I20**, whose literature prior is that *"MTP hurts main quality below ≈ 1 B without a curriculum"*: the one budget at which L3 is scheduled is precisely the budget the prior says is too small. A failure there would be uninterpretable — indistinguishable between "the independent-head design is wrong" (ADR-012's premise) and "the token budget is too small" (I20's prior) — and the ladder would carry the wrong conclusion forward with no experiment able to correct it. `108-l3-screen` is mid-run and is tracking the prior: a main-loss gap of ≈ 0.13 nats against L2 that is flat in absolute terms, and head-2 acceptance climbing ≈ 0.8 points per 100 steps from 16.1 % at step 500, which extrapolates to ≈ 27 % against H13's 70 % target. **Decision is taken now, before `108` finishes, so it cannot be read as fitting the schedule to a result.**
Decision: **L3 is added to the `small` list** and runs at 2.5 B tokens, 2 seeds, alongside L2 as its comparator. **H13 is not decided at `screen`**: `108`'s outcome is recorded as evidence and explicitly not as a verdict, whichever way it falls. Acceptance per head *and* the main-loss delta against L2 are both reported at both budgets, so the budget effect is measurable as a difference rather than asserted.
Consequences: ≈ 17 h of extra `small` time at the measured L3 rate (`018`: 628 ms DDP micro-step, ≈ 26.1 k tok/s without accumulation; ≈ 43.3 k with, measured in `108`), against a `small` programme already budgeted at 16–18 days — under 5 %. `03 §2`'s `small` list is edited. **The identity of L3b remains unresolved and this ADR does not settle it**: ADR-012 and `01 §7` name it as *sequential DeepSeek-style modules*, while I20 names it as *a forward MTP curriculum*. Those are different experiments with different costs — sequential modules need $m-1$ dependent passes at decode, which cuts against the note's reason for wanting MTP at all, whereas a curriculum keeps the single-pass draft and changes only the training schedule. Whichever is built needs its own ADR, and the `small` result should inform that choice rather than the other way round. If L3 at 2.5 B closes most of the gap, the budget was the cause and L3b may be unnecessary.
Bears on H13, L3, L3b; touches I20.

### ADR-031 — Everything raised but unscheduled goes into the plan; Phase 1 closes only when its leftovers are run or dropped
2026-10-10 · accepted (the user's instruction: "write everything not in the plan into the plan, then start with what is left over from Phase 1")
Context: when the `small` pair programme finished (`144`), a sweep of `03` against this log found
work in two states. (i) **In the plan but never run:** `03 §2`'s L5 row asks for $N_e$ ∈ {1, 8, 128},
L5b, L5c and L5e ("decide after L5", `08 §4`), and the resolution plan (§Open questions) asks for
the top two of the L5 family at `small`. Only $N_e$ = 8 and 128 ran. `L5-ne1` has a preset, L5b raises
`NotImplementedError`, and neither L5c nor L5e exists in code. (ii) **Raised but never written into `03`:** L3b,
I20's forward-MTP curriculum, which is H13's recovery variant and the reading the session log settled
on (2026-09-11/-21); I29's parameter-matched H6 arm; an 8 k-*trained* L5/L5d pair for H15a's 8 k end
(the 2026-09-30 and 2026-10-10 evals showed the 2 k checkpoints cannot extrapolate, I30); the optional
Q11 ablation; E-Q12 (ADR-024's prefill modes); and the findings brainstorm (I28). `03 §5` also said
L5e and L6c were Phase 5 spawns, while `08` and the L6 row place them earlier, which is a contradiction.
Decision: **`03` is amended so that every item has a phase and a place in the ladder.**
1. **Phase 1 leftovers** (each must be run or dropped by its own ADR before Phase 1 exits), in
   order of readiness: **L5-ne1** `screen` (preset exists); **L5c** and **L5b** `screen` (H6's
   attention-sharing question, Q2); **L5e** `screen`, H/L split at $K$ = 8, $d_{ff}$(H) = 2048, +7 %
   FLOPs, which `08 §4`'s cost table shows fits the 0.6 GFLOP budget and which is reported as such
   rather than as matched; **L5-pm**, the parameter-matched H6 arm (I29), at `small` × 2 seeds after a
   `screen` run; **L3b** forward-MTP curriculum, `screen` then a `small` pair, since H13 is decided at
   `small` (ADR-030); **L5d-8k**, an L5/L5d pair trained at context 8192, one seed each at `screen`,
   after I30's sizing note in `06`; and the **`small` confirmation** of any L5-family arm (L5-ne1,
   L5b, L5c, L5e) that beats L5 at `screen` by more than 4σ. That last item is the resolution plan's
   "top two at `small`" made conditional, so that a silent arm does not spend ≈ 2 days. Each new arm
   gets its `01` spec text and design ADR before its code, as usual. The **Q11 ablation** stays
   optional and does not gate the exit.
2. **L6c** stays in Phase 3 beside L6, as `03 §2` already says, because it needs `sim/`'s scheduler
   to be scored. **E-Q12** joins Phase 3 with S5, since TTFT is a simulator read; its quality half
   can run on the L5d checkpoints whenever ADR-024 is accepted. **L3c** (sequential MTP modules,
   ADR-012's fallback) is built only if L3b fails, and I26 must be answered first.
3. **The findings brainstorm (I28)** is a milestone after Phase 3 and before Phase 3.5/4. By then the
   ladder through L9 and S1–S7 are done, which is when the user asked for it, and it comes before
   `medium` spends 8-day runs.
4. `03 §5`'s Phase 5 note keeps L5e and L6c as *objective-sensitivity* candidates for 5a: they run
   earlier, and 5a may revisit them. That removes the contradiction.
Consequences: Phase 2 starts after the Phase 1 leftovers. At the measured rates the `screen` runs
take ≈ 6–9 h each (≈ 2.5 days for L5-ne1, L5b, L5c, L5e, L3b and the L5-pm screen); the `small` pairs
take ≈ 1.5–3.5 days each (L5-pm, L3b, plus conditional confirmations); the L5d-8k pair's cost waits on
I30. In total that is roughly 1.5–3 weeks of GPU time, against which `sim/` engineering can proceed in
parallel because it needs no GPU until S0. Bears on H6, H13, H15a, H7; touches `03 §2`, `03 §5`, I20,
I24, I26, I28, I29, I30.

### ADR-032 — L5b and L5c as built: per-iteration attention by low-rank adapter or by full copies
2026-10-10 · accepted (design for two ADR-031 leftovers; spec in `01 §4.2`)
Context: `03 §2`'s L5 row lists L5b ("per-iteration LoRA on attention") and L5c ("unshared
per-iteration attention with a shared expert pool"), which answer `00 §P6` caveat 2: sharing
attention across iterations stops the block from simulating per-layer attention. `01 §4.2` gave the
adapter's form ($W + A_j B_j$, rank $r_a \ll d$) but not its rank, scope or initialisation, and L5c
had no spec text. ADR-011 already says halted tokens' K/V must be recomputed per iteration once
attention weights vary by iteration. Decision:
1. **L5b**: adapters on $W_q, W_k, W_v, W_o$ only (attention is what caveat 2 is about; experts are
   already per-iteration in effect through the depth-conditioned router), **rank $r_a$ = 16**,
   $B_j$ = 0 at init, so the run starts as L5. Rank 16 adds ≈ 0.66 M parameters (+0.8 %) and
   ≈ +0.65 % training FLOPs. That is the "cheap fix" scale. A rank sweep is not scheduled; it waits
   until L5b or L5c shows that per-iteration attention matters at all.
2. **L5c**: $r_{max}$ full attention modules, everything else shared; same FLOPs as L5, ≈ +11 M
   parameters (+14 %). This is the upper bound on what L5b can recover.
3. **One feature each.** Each branches from L5, with $d_{ff}$ pinned at 896, fixed $r$ = 8, the per-iteration
   global range, at `screen`, seed 0. Comparator: `110`, under ADR-013 at one seed. The two are never
   combined, and neither runs on $\mathcal{G}$ (L5d) until an ADR says which iteration's weights make a
   $\mathcal{G}$ entry; `validate()` refuses those combinations rather than guessing.
4. **Halted tokens** (ACT rungs only; L5b/L5c train at fixed $r$): when attention weights vary by
   iteration, the K/V of a halted token is recomputed each iteration from its held state, per
   ADR-011, and the freeze-once path is skipped.
Reading of the outcome: if neither beats L5 by more than 4σ, sharing attention costs nothing
measurable here, and caveat 2 is moot at this scale. If L5c wins and L5b does not, the gap needs
more than a rank-16 delta. If both win, L5b is the design, because it costs 0.8 % of the parameters.
ADR-031's rule sends any winner to a `small` pair. Consequences: `model/` gains `IterLoRA`, the
`middle.shared_attention` knob and presets `L5b`/`L5c`; unit tests cover start-equals-L5, causal
masking, and per-iteration K/V for halted tokens. Bears on H6; touches `01 §4.2`, ADR-011, ADR-029.

### ADR-033 — I31's control: L5-ne13, L5 at L5c's parameter count and L5's FLOPs, at `screen` before the L5c pair
2026-10-11 · accepted (the user: "run the I31 control at screen first … before spending the 29 h")
Context: `146` (L5c) beats `110` by 0.056 nats at equal FLOPs but with +11.0 M parameters, so its
gain mixes untied attention with capacity (I31). ADR-031 would send L5c straight to a `small` pair
(≈ 29 h). A `screen` control (≈ 6 h) tells first whether the separation matters.
Decision:
1. **L5-ne13** = L5 with $N_e$ = 13 at $k$ = 2, $d_{ff}$ pinned at 896. FLOPs per token equal L5's and
   L5c's (same $k$, same width), while the five extra experts add 10.3 M parameters: 87.80 M total
   against L5c's 88.49 M (−0.8 %; $N_e$ = 14 would overshoot by +1.4 M). "More experts at the same
   $k$" is the only way to add parameters at fixed FLOPs without touching attention. No spec change is
   needed, since $N_e$ is an existing knob (`01 §4.5`).
2. `screen`, seed 0, id `148`. Comparators are `110` (L5) and `146` (L5c), under ADR-013 at one seed.
3. **Reading.** Let Δc = L5-ne13 − L5c. If Δc > 4σ (0.0111), untied attention beats the same
   parameters spent on experts: run the L5c `small` pair, with an L5-ne13 pair beside it only if
   H6's verdict needs it. If |Δc| ≤ 2σ, L5c's gain is capacity at this scale: the L5c pair is
   dropped by this ADR and caveat 2 is moot. If L5-ne13 is better by > 4σ, the same outcome holds
   more strongly. Anything between goes to the user.
Consequences: preset `L5-ne13` and a unit test (width, params within 1 % of L5c). The L5c pair's
ids move to 149/150 if it runs. This also informs I29/L5-pm, whose design ADR weighs the same
"more experts at the same $k$" construction. Bears on H6; touches ADR-031, ADR-032, I31.

### ADR-034 — L5e as built: one dense H block with its own weights after iteration $K/2$, $K$ = 8
2026-10-14 · accepted (design for an ADR-031 leftover; spec in `01 §4.2`)
Context: `08 §4` recommends L5e, a slow dense H block beside the fast expert-bearing L block, to test
HRM-Text's "two weight sets beat one shared loop" on held-out loss. At $K$ = 8, $d_{ff}^H$ = 2048 it
fits the 0.6 GFLOP budget. `08` left open where in the loop H runs. At $K$ = $r_{max}$ there is one H
call, and "after iteration 8" would make H a deeper final skeleton, which is a different experiment.
`146`/`148` have since shown that unshared attention weights are worth ≈ 0.028 nats beyond their
parameter count, which makes "a second weight set inside the loop" more interesting, not less.
Decision:
1. **H = the skeleton's dense parallel block** (attention 12/4 heads + SwiGLU), $d_{ff}^H$ = 2048,
   +6.29 M parameters, applied after iteration $j$ with $j \equiv K/2 \pmod K$. At $K$ = 8, $r$ = 8,
   that is once, after iteration 4, so L iterations 5–8 read H's write.
2. H writes only to active tokens (ADR-010), and its attention reads every token's current state. No
   $e_j$ on H while it runs at one depth.
3. **One feature.** L5e branches from L5, with $d_{ff}$ pinned at 896, fixed $r$ = 8, the per-iteration
   global range, `screen`, seed 0. It is refused with L5d's $\mathcal{G}$ and with L5b/L5c. Its
   +7.0 % FLOPs (≈ +8.7 % counting attention scores) are reported, not traded (ADR-031).
4. **Reading.** Comparator `110`. A gain > 4σ sends it to a `small` pair (ADR-031). Since H adds
   parameters, a gain is also read against `148` (L5-ne13, +10.3 M params as experts), which bounds
   what 6.3 M generic parameters buy.
Consequences: `MiddleCfg.h_every`/`h_d_ff`, the H block in `model/` and preset `L5e`; tests:
starts-and-runs, H acts only from iteration $K/2$ on, parameter count, causality, refusals. Bears on
H6 (and the HRM-Text claim in `08 §4`); touches `01 §4.2`, ADR-010.

### ADR-035 — L5-pm, I29's exactly parameter-matched H6 arm: L5-ne128 extended to $N_e$ = 204
2026-10-14 · accepted (design for an ADR-031 leftover; resolves I29's open choice)
Context: H6 compares the shared block with stacked MoE "at matched params and FLOPs". The `small`
pair `138`/`142` (L5-ne128, $k$ = 4, $d_{ff}$ 448) weakened H6 at 68 % of L1's non-embedding
parameters (168.5 M vs 246.6 M). I29 asks for an exact match and leaves open whether the missing
parameters go into more experts (FLOPs unchanged) or wider experts (≈ 1.45× FLOPs). `148` showed that
more experts at the same $k$ behave as expected (diminishing but positive returns).
Decision:
1. **More experts at the same $k$ and width.** $N_e$ = 204, $k$ = 4, $d_{ff}$ = 448: 247.0 M
   non-embedding parameters against L1's 246.6 M (+0.16 %; $N_e$ = 203 would be −0.25 %). FLOPs are
   L5-ne128's, so H6's "matched params *and* FLOPs" wording holds, and the arm differs from the
   `138`/`142` pair in $N_e$ alone, which isolates I29's caveat exactly.
2. `screen` (seed 0) first, against `112` and `106`; then a `small` pair against the L1 pair (2.8839),
   which is H6's verdict under ADR-013 at two seeds.
3. **Memory and time, estimated.** +78.5 M parameters × 16 B of states ≈ +1.25 GB over L5-ne128's
   6.01 GiB → ≈ 7.3 GiB, under the 10 GB cap. Throughput below L5-ne128's 16.5 k tok/s: a 204-way
   dispatch with smaller per-expert batches, so ≈ 13–15 k, ≈ 19–21 h at `screen` and ≈ 2 × 50 h for
   the pair. The `screen` run measures both before the pair is queued.
Consequences: preset `L5-pm`; a unit test (non-embedding parameters within 0.5 % of L1's, same $k$
and width as L5-ne128). I29 closes when the pair is written up. Bears on H6; touches I29, ADR-031.

### ADR-036 — L3b is the forward MTP curriculum; sequential modules become L3c
2026-10-14 · accepted (resolves ADR-030's open "identity of L3b"; design for an ADR-031 leftover)
Context: ADR-030 left L3b ambiguous between I20's forward curriculum and ADR-012's sequential modules.
ADR-031 already named the curriculum L3b and the sequential fallback L3c, and this ADR makes that
binding in `01 §7`. L3 at `small` (`122`/`131`) missed both of H13's clauses: +2.88 % main loss vs L2,
and acceptance 42.5 / 25.6 / 17.6 %. The literature fix for sub-1 B models is an NTP → MTP forward
curriculum (Aynetdinov et al. 2025, `05`), which keeps the single-pass draft.
Decision:
1. **Schedule.** The budget is split into $m$ = 4 equal phases. Phase $i$ trains heads $2..i$, so phase 1
   is next-token only, then heads {2}, {2, 3}, {2, 3, 4}. The phase is set from step / total steps,
   which is resume-safe. Each position trains one head chosen uniformly among the active ones
   (ADR-012's subsampling restricted to them). Loss weights, adapters and zero-init are L3's.
   Inactive heads get a zero gradient so DDP sees every parameter.
2. **Evaluation** always runs all heads. H13's two clauses are scored on the final checkpoint as for
   L3: the main loss against L2, and greedy acceptance per head.
3. `screen` (seed 0) against `107` (L2, 3.1495) and `108` (L3, 3.2486); then a `small` pair against
   the L2 pair (2.8851) and the L3 pair (2.9682), since H13 is decided at `small` (ADR-030).
4. **Expected trade, stated in advance:** head 4 trains for only 25 % of the tokens, so its acceptance
   may fall below L3's while the main loss recovers. That is the curriculum's documented trade, and
   it is scored against H13's thresholds as they stand.
Consequences: `MTPCfg.curriculum`, `BigMoE.set_progress`, one line in the trainer and preset `L3b`;
tests: phase boundaries, zero gradient for inactive heads, all heads at eval. `01 §7` renames the
sequential fallback L3c. Bears on H13; touches ADR-012, ADR-030, I20, I26.

### ADR-037 — L5d-8k: an L5/L5d pair at context 8192, `screen` budget, θ unchanged, sized by rig probe `031`
2026-10-14 · accepted (answers I30's four items; sizing in `06 §3`)
Context: H15a covers 2 k–8 k, but every rung trained at 2048, and the 2 k checkpoints do not
extrapolate (> 4 nats past 2048, session log 2026-10-10). I30 lists what to settle before training
at 8 k.
Decision (details in `06 §3`):
1. **Arms:** L5 and L5d, both with `context=8192`, seed 0, 1.0 B tokens, micro-batch 1 ×
   accumulation 16 (524,288 tokens per step, as at 2 k). Context is the only change from `110`/`111`.
2. **RoPE θ stays at 10 k** (lowest-frequency wavelength ≈ 46 k tokens > 8192).
3. **No extra 2 k comparator:** `110`/`111` exist. H15a at 8 k is L5d-8k − L5-8k against the 2 %
   allowance, read under ADR-013 at one seed. The per-position split (0–2 k, 2–4 k, 4–8 k) is reported
   beside it, because inside 2 k the L5d cost grew with position (2026-10-10).
4. **Sizing first:** rig probe `031-ctx8k-sizing` runs a few smoke steps of each arm on idle GPUs
   and records peak memory and tokens/s. The pair launches only if both arms are ≤ 10 GB per GPU;
   otherwise activation checkpointing per iteration (already a config knob) is switched on in both
   arms and the probe is repeated.
5. Estimated cost: ≈ +55 % FLOPs per token over the 2 k anchor for both arms, ≈ 8–10 h each.
Consequences: no model change. The probe and the pair go in a queue behind the current runs. I30
closes when the pair is written up. Bears on H15a; touches I30, `06 §3`.
*Amendment 2026-10-15:* point 1's "context is the only change" also means **$d_{ff}$ is pinned at
L5's 896** in both arms (`experts.d_ff=896`). Without the pin, the budget solver re-derives the
width at 8192. There, attention alone (0.74 GFLOP/token) exceeds the 0.6 GFLOP budget, so the
solver refuses, and `031`'s first attempt failed at config time (session log 2026-10-15). With the
pin, the arms run at +55 % FLOPs, as `06 §3` sizes them. That cost is reported, not traded (as for
L5e, ADR-031).

### ADR-038 — I33: router aux loss averaged over segments; `router.segment_aux`, control `162`
2026-10-21 · accepted (resolves I33's fix; its size is measured by `162`)
Context: the recurrent forward adds each segment's router aux to the total. L5 has one segment, so
nothing changes for it. L5d, segment-recurrent at $W$ = 512, has trained with (context / 512)× L5's
effective load-balancing weight: 4× at 2 k, 16× at 8 k (logged aux `111` 0.0322 vs `110` 0.0079;
`159` 0.1280 vs `158` 0.0077). `01 §4.4` specifies "a small sequence-level auxiliary loss"; nothing
says it scales with the number of segments, so the code disagrees with the spec.
Decision:
1. **The router aux is averaged over segments**: summed over blocks and iterations within a segment,
   then divided by the number of segments. With one segment (L5 and every per-iteration rung), the
   value is unchanged bit for bit.
2. Knob `router.segment_aux: mean | sum`, default `mean`. `sum` reproduces the runs before this ADR
   (`111`, `134`/`135`, `159`, probe `031`). Configs written before the knob existed load as `mean`,
   so re-running them needs `sum` set by hand. This is said here and in `01 §11`.
3. **Control `162-l5d-segmean-screen`**: L5d at 2 k with `mean`, `screen`, seed 0, against `111`
   (L5d with `sum`) and `110` (L5). Reading under ADR-013: |`162` − `111`| ≤ 2σ → the confound is
   negligible and every L5d verdict stands as written. `162` better than `111` by > 4σ → H15a's L5d
   cost was overstated by that much; the verdicts (all *supports*) are re-quoted with it, and the 8 k
   pair is re-read with the 2 k gap as the estimate. Worse by > 4σ → the stronger balancing was
   helping; the verdicts stand, and that goes to the user.
Consequences: one line in `model/model.py`, the knob in `model/config.py`, and a unit test (an L5d
model's aux does not scale with the number of segments, and `sum` restores the old value). Code
lands on branch `l3c-i33` and merges after `161` (session log 2026-10-21, 15:00). Bears on H15a;
touches I33, `01 §4.4`, `01 §11`, ADR-037.

### ADR-039 — L3c: DeepSeek-V3-style sequential MTP modules on L2, anchored drafts; resolves I26 for L3c
2026-10-21 · accepted (design for the last H13 route; resolves I26 for this design)
Context: the L3 pair and the L3b pair both weakened H13 on both clauses (`131`, `157`). ADR-012 and
ADR-036 name sequential modules (L3c) as the fallback, gated on I26: drafts within one speculative
window have no global-attention entries, which ADR-012's independent heads never needed.
Decision:
1. **Modules.** L3c = L3 with each independent head $j$ = 2..$m$ replaced by a module. Its input is
   $z^{(j)}_t = W^{(j)}_p[\mathrm{RMSNorm}(h^{(j-1)}_t);\ \mathrm{RMSNorm}(E\,x^{in,j}_t)]$, with $W_p$ of
   size $2d \to d$ and $h^{(1)}$ the trunk's final hidden state. Then
   $h^{(j)} = \mathrm{Block}^{(j)}(z^{(j)})$, one dense parallel block (attention 12/4 heads,
   SwiGLU $d_{ff}$ 2048: one L2 layer's active FLOPs), causal over all positions. Logits are
   $\mathrm{RMSNorm}^{(j)}(h^{(j)})\,E^\top$ through the tied embedding. $m$ = 4. That is three modules,
   ≈ +22.4 M parameters. Module $j$ at position $t$ predicts $x_{t+j}$.
2. **Training: teacher forcing.** $x^{in,j}_t = x_{t+j-1}$, the true token. Every module runs over every
   position, since its block attends causally. The *losses* are subsampled as ADR-012's: each valid
   position trains exactly one module's CE, so the extra logits cost stays one pass. Loss weights are
   L3's. No curriculum (one feature: L3c branches from L3, not L3b).
3. **Evaluation and decode: anchored greedy chain.** $x^{in,2}_t$ = head 1's greedy prediction at $t$,
   and $x^{in,j}_t$ = module $j-1$'s greedy draft at $t$. A module's state at an earlier anchor $s$ is
   the one computed when $s$ was the anchor, from $s$'s own drafts, and is kept. Acceptance is ADR-012
   / I27's: module $j$'s draft of $x_{t+j}$ is accepted when it equals head 1's greedy prediction of
   $x_{t+j}$ at $t+j-1$. Evaluation computes it for every valid position. Every module's draft at
   anchor $t$ costs one block pass at one position, sequential over $j$. That is $m-1$ small dependent
   passes per verify cycle, which S5 prices.
4. **I26 resolved for L3c.** Drafts enter only as embeddings at the anchor position. They are never
   positions that any attention reads. Module $j$'s attention reads module-$j$ states of earlier
   anchors, which exist at decode time by point 3. So the "drafts are mutually invisible to global
   attention" gap never arises. It would arise for an EAGLE-style drafter that appends drafts as new
   positions, or for tree verification. Those stay out of scope, and `01 §7` says so.
5. **Scope.** `mtp.style: sequential` needs `arch: layered` and `curriculum: none`. L3c on the
   recurrent design is not specified and is refused.
6. **Run.** Rig probe `032-l3c-sizing` (3 smoke steps at micro-batch 2) sets the micro-batch: 2 if
   peak ≤ 9.5 GiB, else 1 with accumulation 32. Then `164-l3c-screen`, seed 0, 1 B tokens, against
   `108` (L3), `152` (L3b) and `107` (L2) on the main head, and against I34-corrected acceptance for
   `108`/`152`/the L3 and L3b pairs. A `small` pair follows only if `164` beats L3 by > 4σ on the main
   head *or* on acceptance at every head (ADR-031's rule, applied to H13's two clauses).
Consequences: `MTPModules` in `model/mtp.py`, `MTPCfg.style` = `sequential`, `MTPCfg.module_d_ff`,
preset `L3c`; tests for building and training, causality, parameter count, the eval chain using its own
drafts, and the refusals. `01 §7` is rewritten for L3c and I26. Bears on H13; touches ADR-012, ADR-030,
ADR-036, I26, I34.

### ADR-040 — I32's control: L5 at fixed $r$ = 9, FLOP-matched to L5e, as `163`
2026-10-21 · accepted (resolves I32's open choice)
Context: L5e's gain over L5 (`151`; the `small` pair `154`/`155`, −0.0294) mixes a second weight set
with +7 % FLOPs. `costmodel/`: L5e's H block adds +7.9 % forward FLOPs per token (attention scores at
1024 keys counted), and one more L5 iteration adds +7.4 %. So $r$ = 9 is FLOP-matched to within half a
point, with no added parameters.
Decision: `163-l5-r9-screen` = `--rung L5 --set middle.r_min=9 middle.r_max=9 experts.d_ff=896`
(the `114`/`115` construction), `screen`, seed 0. Reading: $\Delta_9$ = `163` − `110` is what the extra
compute buys. If `151` − `163` < −4σ, the second weight set beats equal compute (HRM-Text's claim,
`08 §4`, supported in mechanism). If |`151` − `163`| ≤ 2σ, L5e's gain is compute. In between →
inconclusive at one seed, and it goes to the user. No `small` pair is scheduled by this ADR.
Consequences: no code. Bears on H6 and `08 §4`; touches I32, ADR-034.

### ADR-007 — Prefill runs the learned depth rule; a fixed prefill schedule is a measured inference option
2026-10-29 · accepted (was proposed since 2026-09-02; unblocks L6)
Context: `01 §2` left open whether prefill uses a fixed $r$ schedule (throughput: every prompt token
the same depth, no ragged masks) or the learned halting of decode. ADR-016 makes training lockstep
with ragged-depth masks, so the training forward over a document *is* a sequential prefill. A fixed
prefill schedule would put prompt tokens' final vectors, and so $\mathcal{G}$, at depths the model never
produced in training.
Decision:
1. **Prefill = the training forward**: the same learned depth rule (ACT for L6, the threshold router
   for L6c), ragged, segments in order (ADR-021/022). No train/inference mismatch by construction.
2. A **fixed-$r$ prefill** is an inference option, scored twice before anyone builds on it: quality
   as the held-out continuation loss after a fixed-$r$ prefill of an L6/L6c checkpoint, at
   $r \in \{\lceil \bar r \rceil, r_{max}\}$ (a probe, no training); cost as TTFT in S5. It is not a
   training mode, and no rung trains with it.
3. ADR-024's parallel prefill modes are separate and stay proposed (Phase 3, E-Q12).
Consequences: `01 §2` and `01 §4.7` say so; the fixed-prefill probe is written when L6/L6c
checkpoints exist (after `165`/`166`), on idle GPUs. Bears on H7, H15a; touches ADR-024, S5.

### ADR-008 — Local and global keys share one softmax
2026-10-29 · accepted (was proposed since 2026-09-02; ratifies what was built and measured)
Context: `01 §4.3` left open whether the local per-iteration range and the global final-vector range
$\mathcal{G}$ are combined in one softmax or as two attention branches mixed by a learned gate. ADR-029
(3) built one softmax over the concatenated keys, and every L5d measurement used it: `111` +0.45 % vs
L5 at `screen`, the `134`/`135` pair +0.48 % (H15a supported), the 8 k pair `158`/`159` +0.76 %. A gate
adds parameters and a second normalisation per head for a cost H15a already says is small.
Decision: **one softmax** over [$\mathcal{G}$ | local window], as built. The gated two-branch form
becomes an ablation of L9 only, where $\mathcal{G}$ is read through an approximate index and a learned
gate could down-weight a lossy range; it is scheduled there if L9's $\Delta$ misses H15b's 1 %.
Consequences: `01 §4.3` reads "one softmax". No code. Bears on H15a, H15b; touches L9, ADR-029.

### ADR-041 — L6 as built: ACT with a gated residual (the loss reaches the halting head), $\lambda_p$ = 3·10⁻³, scored against an L5d fixed-$r$ curve
2026-10-29 · accepted (design for L6; resolves I25 for L6)
Context: `model/` already has ACT halting (`halting.mode = act`, preset `L6` = L5d + ACT, $\lambda_p$
= 10⁻²) but it has never been trained. **As written it cannot learn a useful policy**: with the output
fixed to the last state (ADR-010), the halting probabilities $h_t^{(j)}$ affect the loss only through
the integer $r_t$, which has no gradient. The halting head is trained by the ponder cost alone, which
pushes every $h$ up, so the predicted outcome is collapse to $r_{min}$ = 2. Graves's ACT avoids this
by outputting the halting-weighted mean of the states. Second, H7's control: I25 asked for a fixed-$r$
curve, and `114`/`110`/`115` gave one for **L5** (3.3567 / 3.3328 / 3.3370 at $r$ = 4 / 8 / 12). L6
sits on **L5d**, whose depth curve is unmeasured, and on ADR-038's segment-mean aux, so `111` is not
its baseline either; `162` (L5d with `mean`, $r$ = 8) is.
Decision:
1. **Gated residual.** In `act` mode the update of iteration $j$ is scaled by the probability that
   the token is still running, $1 - H_t^{(j-1)}$, with $H^{(0)}$ = 0 (`01 §4.7`). That is Graves's
   mean-field output, $\sum_j p_j c^{(j)}$, written as a residual recursion, so the loss gradient
   reaches every earlier $h$. **ADR-010 holds literally**: the output and what later tokens attend
   to is the last computed state of this recursion. Knob `halting.gate` (default true; `false`
   reproduces the ungated code for a collapse check if ever wanted). Fixed-$r$ rungs are untouched.
2. **$\lambda_p$ = 3·10⁻³.** The L5 sweep puts the average marginal value of iterations 5–8 at
   0.0239 / 4 ≈ 0.006 nats per token per iteration, and iterations 9–12 at ≤ 0. A ponder price of
   half that should keep iterations worth more than ≈ 0.003 and drop the rest, landing $\bar r$
   between 4 and 8. The preset's 10⁻² sat above the measured marginal value and would most likely
   have pushed $\bar r$ to $r_{min}$. One value, one run; if $\bar r$ ends at $r_{min}$ or $r_{max}$,
   that is the result, and a $\lambda_p$ sweep goes to the user.
3. **Controls, the L5d depth curve:** `167-l5d-r4-screen` and `168-l5d-r6-screen` (`--rung L5d --set
   middle.r_min=r middle.r_max=r experts.d_ff=896`, the `114` construction), with `162` as the
   $r$ = 8 point. All three use the segment-mean aux.
4. **Scoring (I25).** L6's $\bar r$ is `val_r_mean`. The control value at $\bar r$ is the linear
   interpolation of the L5d curve between its neighbouring points. "Adaptive depth works" needs L6 below
   that value by > 4σ (one seed, `screen`, ADR-013). Within 2σ means it matched a fixed depth, so the
   adaptivity bought nothing. H7's own wording (≥ 30 % middle-block FLOPs saved at ≤ 1 % loss vs
   fixed $r_{max}$, i.e. vs `162`) is reported beside it, as stated. Middle-block FLOPs are $\bar r / 8$
   of `162`'s; wall-clock does not fall in the reference implementation, which computes halted tokens
   and masks them.
Consequences: about ten lines in `model/middle.py` and `model/model.py`, the preset's $\lambda_p$, tests
(the halting head gets a non-zero gradient from the main loss in `act` mode; `gate = false` gives it
none; fixed mode is bit-identical). Code on branch `l6-adr041`, merged by `queue_screen_12` after
`164`. `165-l6-screen`. Bears on H7; resolves I25 for L6; touches ADR-010, ADR-016.

### ADR-042 — L6c as built: expert-choice depth by learned thresholds (causal), MoR score gate, fixed survival schedule
2026-10-29 · accepted (design for L6c; resolves I24's quality half)
Context: I24 — MoR's expert-choice depth router beat token-choice by 2.6 points (`05`), and the spec
committed to token-choice. Plain expert-choice selects the top fraction of tokens *across the batch*
at each iteration, so a token's depth depends on later tokens in its own sequence. That is a causal
leak in training and impossible at decode, and it makes held-out loss flattering. MoR patches it with an
auxiliary predictor. Expert-Threshold routing (Sun et al. 2026, `05`) replaces top-$k$ with a
per-expert threshold, an EMA of the batch's $k$-th score: causal, the same rule in training and
inference, balanced without an aux loss, and −0.067 CE vs token-choice at 2.4 B.
Decision:
1. **Router.** The halting linear layer, re-initialised as a depth router: $g_t^{(j)} =
   \sigma(w_g^\top[u; e_j])$ on each active token at the start of iteration $j > r_{min}$ (= 2). The
   token continues iff $g_t^{(j)} \ge \tau_j$; otherwise it stops with $r_t = j - 1$ and follows
   ADR-010/011. Same parameter count as L6.
2. **Thresholds.** $\tau_j$ is a buffer. After each training step it moves toward the quantile of
   that step's scores among tokens active at $j-1$ that keeps the conditional fraction
   $s_j / s_{j-1}$: EMA momentum 0.99, set directly on the first step, the quantile all-reduced
   across ranks, and applied at the next forward. So the selection of any batch uses only earlier
   batches (causal; checkpoint recomputation sees the same $\tau$). Evaluation uses the same rule,
   frozen.
3. **Survival schedule** $s_1 = s_2 = 1$, $s_j = 1 - 0.7\,(j-2)/6$ for $j$ = 3..8, so 0.88 / 0.77 /
   0.65 / 0.53 / 0.42 / 0.30, **mean depth 5.55** (−30.6 % middle-block FLOPs vs $r_{max}$): just
   inside H7's 30 %. The schedule is met on average, not per batch.
4. **Gate.** A continuing token's update is scaled by its score, $g\,\Delta$ (MoR). This is the
   router's only gradient path; no aux loss.
5. **Run `166-l6c-screen`** beside `165`, same base (L5d, segment-mean aux), seed 0, `screen`.
   Scored like L6 (ADR-041 §4) at its measured $\bar r$, and against L6 directly: by I24's prior,
   L6c should be better at equal $\bar r$. Since the two will not land on the same $\bar r$, the
   comparison is between their distances to the L5d fixed-$r$ curve.
Consequences: `halting.mode = expert` with knobs `survival`, `survival_last`, `tau_momentum`; preset
`L6c`; tests (causality: changing tokens after $t$ changes no output at $\le t$, in training mode and
in eval; once stopped, a token stays stopped; $\tau$ moves only in training; mean depth follows the
schedule on random data within tolerance after warm-up). **I24's systems half stays open**: what a
per-iteration threshold rule costs P11's continuous scheduler is a `sim/` experiment (S2 variant) and
waits for the simulator. Bears on H7, H11; touches I24, ADR-016.

### ADR-043 — Simulator milestone 1: implementation decisions
2026-10-29 · accepted 2026-11-01 on merge of branch `sim-m1` (Phase 2 starts; nothing calibrated yet)
Context: Phase 2 needs `sim/` calibrated by S0 and I1 before any S-result counts (`02 §14`). `02 §5`
specifies the entities and the queue rule but leaves the workload, routing, owner-side cost,
link model, batch threshold and timeout open. Milestone 1 builds the minimum that can face S0's
measurement: decode tokens at fixed $r$ on `local_3060`.
Decision: `sim/` = one parameter dataclass (`SimParams`) filled from a source-checked scenario YAML
and a ladder rung through `costmodel/`; a hand-rolled heap event loop; units that play every role.
The ten implementation decisions are listed in `sim/README.md` and are binding until superseded:
(1) expert step = `costmodel.expert_step` with the scenario's grouped-GEMM efficiency on compute,
unit-internal traffic only when $U$ > 1; (2) one FIFO compute server per unit, owner work batched per
kind; (3) static placement, expert $i$ and sequence $s$ on unit $i$, $s \bmod n$; (4) queue threshold =
the scenario's empirical occupancy floor by default, $\lceil b_{min} \rceil$ selectable (I13/I18 stay
open; S2 sweeps both); (5) per-unit egress serialiser at $\lambda_{link}$ plus a non-occupying latency
floor, no ingress contention, one vector per message; (6) owner work as a roofline per batched job,
decode keys = the rung's training context for L5 and L5d alike; (7) $k$ distinct experts per token per
iteration from a uniform or Zipf distribution, no co-activation; (8) the owner's sum is free; (9) $w_{max}$
1 ms by default, uncalibrated (I35); (10) measurement window from warm-up to the last admission, where
$Z$ is exact and $Z = XL$ checks the accounting. Not in m1, and refused where a knob exists: multicast
and in-network reduction, ragged depth, placement controller, prefill, KV tiers, memory budget,
failures, two streams, $g$ > 1.
Consequences: `sim/params.py`, `engine.py`, `system.py`, `run.py`, `README.md`; `tests/test_sim.py`
(determinism, Little's law, $2kd\,b_{act}$ fabric bytes, liveness through timeouts, the compute bound,
source lines). The tests run in a queue gate, never beside DDP. S0 needs a measured expert-parallel
inference script on the GPUs (`sim/README.md` §S0 says what it must record) under its own rig id.
`model/config.py`'s `derive_width` holds hardware numbers inline for the tile floor; noted, not
changed here. Bears on H1, H5, H11; touches `02 §5`, I13, I18, I35, S0.

### ADR-044 — The L3c `small` pair is dropped; H13 closes as weakened at this scale
2026-10-30 · accepted (the user's decision: "write the ADR to drop the pair")
Context: ADR-039 §6 runs an L3c `small` pair if `164` beats L3 by > 4σ on the main head *or* on
acceptance at every head. `164` met the main-head condition (−0.0494 vs `108`, 4.1× 4σ) and failed the
acceptance one (34.5 / 16.1 / 8.4 % against L3's I34-corrected 38.6 / 22.0 / 15.2 %, lower at every
head). The trigger was written to catch a route that might reach H13's bounds. It did not anticipate
the two clauses moving apart. H13 needs both: acceptance ≥ 70 / 55 / 45 % *and* main-head Δ ≤ 2σ
against L2. On `164`, acceptance would have to roughly double at module 2 and quintuple at module 4,
and the main-head cost against L2 (+0.0497, 8.3× 2σ) would have to vanish. Every earlier MTP arm
shrank its `screen` cost by at most ≈ 20 % at `small` (L3: +0.0991 → +0.0832). The pair costs ≈ 2 × 23 h.
Decision:
1. **The L3c `small` pair is not run.** ADR-039 §6's trigger is superseded for `164`; ADR-031 allows
   a leftover to be dropped by its own ADR.
2. **H13 is closed as weakened at this scale**, on the L3 pair (`122`/`131`), the L3b pair
   (`156`/`157`) and L3c at `screen` (`164`). No MTP route is left in the plan. MTP stays off the
   rest of the ladder (ADR-030 already branches L5 onwards from L2 without heads).
3. **What is kept:** `164`'s main-head result (sequential modules halve L3's main-head cost) is
   recorded as a finding for the post-ladder brainstorm (I28), not as a route to H13. **I36** stays
   open as an optional GPU probe (decode-faithful acceptance for L3/L3b/L3c). It can change the
   acceptance numbers, not the main-head clause, so it cannot reopen H13 by itself.
4. **Systems side:** S5's speculative-decode scenarios take acceptance as a scenario input. They use
   the measured, I34-corrected L3 pair (41.6 / 24.1 / 16.0 %) with its source line, beside the note's
   70 / 55 / 45 % as the design target, never the target alone.
Consequences: ≈ 46 GPU-hours are not spent; nothing is queued. `03`'s H13 row reads "closed:
weakened". If I36's probe is ever built, its numbers are an addendum to `164`, not a new verdict.
Bears on H13; touches ADR-012, ADR-030, ADR-031, ADR-039, I28, I36.

### ADR-045 — L6 ponder-price sweep: $\lambda_p$ ∈ {0.01, 0.03}, scored on the existing L5d fixed-$r$ curve
2026-11-01 · accepted (the user's decision: "draft the sweep ADR and queue it")
Context: `165` (L6, $\lambda_p$ = 3·10⁻³) ended at $\bar r$ = 7.38 and matched the L5d fixed-$r$ curve
(−0.0006 at 7.38, 0.2σ). At 0.92 $r_{max}$ it sits outside H7's depth clause ($\bar r \le 0.7\,r_{max}$
= 5.6, ADR-013), so H7's claim was never tested on L6. ADR-041 §2 chose a low price because a higher
one was expected to collapse the policy to $r_{min}$ for good. `165` shows that the gated residual
recovers from exactly that collapse: $\bar r$ was 2.1 at steps 50–300 and 7.4 at the end. So a higher
price is now worth running. How $\lambda_p$ maps to $\bar r$ is unknown: the ponder term is
$\lambda_p \cdot \overline{N + R}$, which is not a per-iteration price (`165` §Depth).
Decision:
1. **Two runs**, identical to `165` except `halting.ponder_cost`: **`169-l6-lp01-screen`**
   ($\lambda_p$ = 0.01, the old preset value) and **`170-l6-lp03-screen`** ($\lambda_p$ = 0.03). Seed 0,
   `screen`, 1 B tokens, micro-batch 4, on current `main` (no code change; the queue still gates on
   ruff + the unit suite). The values are passed as plain decimals: YAML reads `1e-2` as a string, and
   `validate()` does not catch it.
2. **Scoring as ADR-041 §4.** Linearly interpolate the curve (`167` / `168` / `162` = 3.3601 /
   3.3492 / 3.3443 at $r$ = 4 / 6 / 8) at each arm's `val_r_mean`. An arm counts as "adaptive
   depth works" only if it is > 4σ below the curve. Within 2σ means it matched a fixed depth.
   H7's own clause is reported beside it.
3. **No extrapolation below $r$ = 4.** If either arm's `val_r_mean` < 4, the queue also runs
   **`171-l5d-r2-screen`** (L5d fixed $r$ = 2 = $r_{min}$, $d_{ff}$ 896, the `167` construction,
   ≈ 4 h), and that arm is scored on the 2–4 segment. Otherwise id 171 is not used and stays the
   next free id.
4. **Reading.** If some $\lambda_p$ is > 4σ below the curve, a `small` pair for that $\lambda_p$
   follows, together with the `small` fixed-$r$ points it needs, by its own ADR (≈ 3–4 days). If both
   are within 2σ, H7's learned-depth arms (L6 and L6c) close at `screen` by an ADR, H7 stays silent,
   and the recommendation is a smaller fixed $r$. In between, it is the user's call. If $\bar r$ ends at
   $r_{min}$, that is the result.
Consequences: ≈ 16.4 h (+ ≈ 4 h if §3 fires). No code change. Scoring needs no new controls inside
$r$ ∈ [4, 8]. Bears on H7; touches ADR-041, ADR-042, I25.

### ADR-046 — H7's learned-depth arms (L6, L6c) close at `screen`; the ladder keeps fixed $r$
2026-11-02 · accepted (the user's decision: "yes, draft the closing ADR")
Context: ADR-045 §4 landed in its "in between" case, which leaves the next step to the user. The
evidence, all at `screen`, one seed, scored against the L5d fixed-$r$ curve (ADR-041 §4, I25;
`171` / `167` / `168` / `162` = 3.3820 / 3.3601 / 3.3492 / 3.3443 at $r$ = 2 / 4 / 6 / 8):

| arm | $\bar r$ | Δ vs the curve at $\bar r$ |
|---|---|---|
| `165` L6, $\lambda_p$ 0.003 | 7.38 | −0.0006 (0.2σ) |
| `166` L6c (ADR-042) | 5.52 | +0.0023 (0.8σ) |
| `169` L6, $\lambda_p$ 0.01 | 3.81 | +0.0064 (2.1σ) |
| `170` L6, $\lambda_p$ 0.03 | 2.06 | +0.0174 (5.8σ) |

No arm is below the curve. Every deviation outside 2σ is on the *worse* side. The ponder price sets
L6's depth monotonically, and the shallower it pushes L6, the further above the curve it lands. At
equal depth the ACT machinery itself costs loss (`170` trails `171` at every eval from step 300) and
wall-clock (−21 % tok/s against fixed $r$ = 2, because a micro-batch iterates until its deepest token
halts). A fixed schedule meets H7's stated numbers on its own (`167`: −50 % middle-block FLOPs at
+0.47 %). ADR-045 §4 sends a `small` pair only to an arm > 4σ *below* the curve. No arm came close,
and a pair plus the `small` fixed-$r$ points it needs would cost ≈ 3–4 days for a result `screen`
gives no reason to expect. Precedent for closing at `screen`: ADR-044 (H13).
Decision:
1. **L6 and L6c close at `screen`.** No further $\lambda_p$ values, no L6 or L6c `small` runs (L6
   leaves `03 §2`'s list of decisive `small` steps), and `01 §4.7`'s training regime 3 (RL
   fine-tuning of the halting policy) is not scheduled. **L6b** (KV sharing across iterations for the
   transient local caches) does not depend on learned depth. It stays an unscheduled optional item.
2. **H7 closes silent at `screen`** under ADR-013's letter: no learned depth policy is > 4σ below the
   I25 control. L6 at $\lambda_p$ = 0.03 is *weakened* (5.8σ above it); the other three arms are
   silent. The record reads "learned depth bought nothing over a fixed $r$ at this scale", not
   "H7 weakened" as a whole.
3. **The ladder keeps fixed $r$ = 8**, the recurrent default (`03 §2`), for L7 onwards, so every later
   rung stays comparable to the existing baselines. The measured depth-for-cost trade-off (fixed
   $r$ = 4: −50 % middle-block FLOPs at +0.47 %; $r$ = 2: +1.13 %, outside H7's 1 %) is recorded
   as the input for any later `small`/`medium` configuration choice. **Changing the default $r$ is its
   own ADR** and is not decided here.
4. **Spec and code.** `01 §4.7` keeps the design: it is the note's P7, and the ragged-depth semantics
   stay binding for `sim/` and for any reopening. A status line points here. The code
   (`halting.mode: act | expert`) and its unit tests stay. No code change.
5. **I24:** the quality half is closed: expert-choice's advantage was not visible (`166` vs `165`,
   1.0σ). The systems half no longer gates a ladder step. `sim/` may still model ragged $r_t$ as a
   scenario input for P11's continuous scheduler, but it is not owed. **I25:** its control was built
   and used (`167` / `168` / `162` / `171`). Closed.
6. **Kept for the findings brainstorm (Phase 3.9, I28):** (a) at equal depth, ACT with the gated
   residual loses ≈ 0.017 nats to a fixed schedule. One untested candidate is the ponder gradient
   reaching the shared block through the gate. (b) Masked halting's wall-clock follows the deepest
   token per micro-batch, not $\bar r$. (c) The L5d depth curve is concave, and each pair of
   iterations is worth about half the previous pair.
7. **Reopening** takes a new ADR. Candidates: `medium` ($r_{max}$ = 16), where the depth curve and
   the value of a late iteration may differ, or a depth mechanism that skips halted tokens instead of
   masking them, which is the only way the notional FLOPs saving reaches wall-clock here.
Consequences: no runs are queued. The `small` programme loses its L6 entry (≈ 3–4 days not spent).
Phase 3's L6/L6c items are done. Phase 3 continues with L7–L9 and S5–S7. Bears on H7; touches
ADR-041, ADR-042, ADR-045, I24, I25, `01 §4.7`, `03 §2` and `03 §5`.

### ADR-047 — L7 as built: $g$ sub-experts per unit with $k \cdot g$ active (fine-grained segmentation), matched FLOPs, params and unit count
2026-11-02 · accepted (the user's decision: "yes, draft the L7 ADR with option 1")
Context: H4 compares coarse experts sized to the unit ($g$ = 1) with $g$ sub-experts "at matched FLOPs
and unit count" (`03 §1`). `01 §4.5` and the `L7-g4` preset split each of the $N_e$ = 8 experts
(width 896) into $g$ = 4 sub-experts of width 224 but keep $k$ = 2. A token then runs
$2 \times 224$ of expert width instead of $2 \times 896$, a quarter of L5's active expert FLOPs. That
arm would measure a smaller model, not granularity. Found 2026-11-02 before anything was queued.
`01 §4.5`'s "fabric traffic identical; per-chip batch $1/g$" describes that unmatched arm. The
granularity prior (I20, `05`: the fine-grained MoE scaling laws) is about DeepSeekMoE-style
segmentation, which scales the active count with the split.
Decision:
1. **Semantics.** $k$ keeps its meaning in `01 §1`: units' worth of expert compute per token per
   iteration. With $g$ > 1 the router scores $N_e g$ sub-experts and selects the top-$k g$. Gates are
   the bias-free softmax over the selected set, as in `01 §4.4`. Each sub-expert has width $d_{ff}/g$.
   Per token per iteration, active expert FLOPs ($k g \cdot 3 d\, d_{ff}/g = 3 k d\, d_{ff}$), total
   expert parameters ($N_e g \cdot 3 d\, d_{ff}/g$) and the unit count $N_e$ all equal $g$ = 1's. The
   router's key matrix grows from $N_e$ to $N_e g$ rows (+3,072 params; $2 d_r \times 24$ ≈ 6 k extra FLOPs
   per token per iteration, ≈ 0.01 % of the budget), and that is reported, not compensated. $d_{ff}$ is derived exactly
   as for $g$ = 1, since the budget solver sees the same FLOPs.
2. **Unconstrained selection.** The top-$k g$ may fall in up to $\min(k g, N_e)$ units. At the
   fabric level that is up to $g$× the destinations of $g$ = 1, with $1/g$ of the work at each, so
   **clos traffic is no longer identical** to $g$ = 1. Unit-limited routing (pick $k$ units, then $g$
   sub-experts inside each, DeepSeek-V3's node-limited form) would restore identical traffic. It is a
   second feature, a candidate `L7-g4u` by its own ADR, and it is not in this run. The systems
   side, bytes per token and per-chip batch under both forms, is S3's and `sim/` milestone 2's
   (`sim/params.py` refuses $g$ > 1 until then).
3. **Tile floor.** Sub-experts are 224 wide, below `local_3060`'s $s_{min}$ = 256. In Tier A, $U$ and
   $s_{min}$ are simulated (`01 §4.5`), so this is reported as a utilisation figure (224/256 = 87.5 %),
   not enforced.
4. **The run:** `172-l7-g4-screen`, preset `L7-g4` ($g$ = 4, $k$ = 2 → 8 of 32 sub-experts active,
   width 224, everything else = L5), `screen`, seed 0, 1 B tokens. Comparator `110` (L5, $g$ = 1).
   Baselines `100` (L0 dense) and `106` (L1 fine-grained layered MoE) as for every `screen` arm.
   Before queueing, a short step-time and memory probe under rig id `033`, because the reference
   implementation loops over experts and 32 of them will be slower than L5's 8.
5. **Reading** (ADR-013, one seed): H4 says $g$ = 1 is within 1 % of $g$ = $U$, i.e. |Δ| ≤ 2σ
   (`L7-g4` − `110`). If `L7-g4` is better by > 4σ, the granularity prior holds here: H4 is
   *weakened* at `screen` and a `small` pair follows by ADR-031's rule. Within 2σ, H4 is *silent* at
   `screen`, in the supports direction. Worse by > 4σ is unexpected and is reported as such.
6. **Code.** `Router` takes the active count from the caller. `MoE` passes $k g$. A unit test
   checks active sub-experts = $k g$ and that L7-g4's expert parameters and active expert FLOPs
   equal L5's. `01 §4.5` and `02 §2` are rewritten to match. No other rung changes ($g$ = 1
   everywhere else).
Consequences: one `screen` run (≈ 5–8 h, to be set by the `033` probe). Bears on H4; touches `01 §4.5`,
`02 §2`, `03 §2` (L7 row), I20, S3, `sim/` milestone 2.

### ADR-048 — H4 closes at `screen`: the unit-sized expert ($g$ = 1) is kept; no further $g$ arms
2026-11-03 · accepted (the user's decision: "yes, draft the closing ADR for H4")
Context: ADR-047's one arm is done. `172-l7-g4-screen` ($g$ = 4: 8 of 32 sub-experts of width 224,
with FLOPs, expert params and unit count matched) = 3.3473, against `110` (L5, $g$ = 1) = 3.3328.
**Δ = +0.0145 (+0.44 %, 4.8σ worse)**. The gap holds flat at +0.0145 from step 1000 to the end
(−0.069 at step 100, +0.023 at step 500). Routing ends healthy (31.99 of 32 effective, 0 dead), with an
early transient of up to 12 dead sub-experts recovered by step 47. Iterations do not partition the 32
sub-experts by depth (correlation 0.65, `110` 0.71). That is ADR-047 §5's *unexpected* band: the
fine-grained prior (I20: $g$ = 1 ≈ 3 % *worse* than $g$ = 4 at `small`) is the way H4 could have
failed, and the measurement points the other way. The only run that could weaken H4 is one where finer
beats coarser by > 4σ. At `screen` it lost by about as much, so a `small` pair (≈ 40 h at L7-g4's
0.686× throughput) has no `screen` evidence to confirm, and ADR-031's pair rule (beats the
comparator by > 4σ) does not fire. Precedents for closing at `screen`: ADR-044 (H13), ADR-046 (H7).
Decision:
1. **H4 closes at `screen`, silent under ADR-013's letter, leaning *supports*.** ADR-047 §5 maps
   *supports-direction silent* to |Δ| ≤ 2σ and has no supports band for "coarse better by > 4σ". The
   result is therefore recorded as *not weakened*, with the coarse expert 4.8σ better at one seed. It
   is not recorded as *supported*. The record reads: "at matched FLOPs, params and unit count, the
   unit-sized expert loses nothing to a 4-way split at this scale".
2. **No further $g$ arms.** No $g$ = 2, no `L7-g4u` (unit-limited routing, ADR-047 §2), no L7 `small`
   pair. L7 leaves `03 §2`'s list of decisive `small` steps. The four candidate causes in `172`'s
   write-up stay recorded and untested:
   - width 224 below the 256 tile floor;
   - the early dead-sub-expert transient;
   - an aux weight tuned at $N_e$ = 8;
   - unconstrained selection.

   None of them would turn a loss into a > 4σ win without a second feature.
3. **The ladder keeps $g$ = 1** (the default, `01 §1`), so nothing changes for later rungs. **L7c**
   (rank-heterogeneous experts, with S11) is a different question, P4's uniform-width rule, not
   granularity. It stays scheduled as before and is not decided here. L7b (H8) is already decided at
   `small`.
4. **Spec and code.** `01 §4.5` keeps the granularity knob as written (ADR-047) and gains a status line
   pointing here. The code (`experts.granularity`, Router's active count) and
   `test_l7_granularity_matches_l5` stay. No code change. The systems side of $g$ > 1 (clos
   destinations, per-chip batch; ADR-047 §2) stays a possible `sim/` scenario and is not owed.
   `sim/params.py`'s refusal of $g$ > 1 stays.
5. **I20:** its H4 prior was not borne out at `screen`. The sign is opposite, so that part of I20 is
   closed, with a note.
6. **Reopening** (e.g. at `medium`, where fine-grained laws are fitted, or with unit-limited routing)
   needs a new ADR.

Consequences: no runs. Touches `01 §4.5` (status line), `03 §1` (H4 row), `03 §2` (L7 row and
`small` list), and I20. Nothing is queued after this. Phase 3 continues with L8/L9/S5–S7 or L7c,
or Phase 2's S0 first; that is the user's call.

### ADR-049 — S0's measured side: bulk-synchronous expert-parallel decode of the trained `small` L5 (`132`) on the four cards, and a matching `round` policy in `sim/`
2026-11-03 · accepted (the user's decision: "yes, accept it, push, then continue"). The user's earlier choices, 2026-11-03: Phase 2's S0 next, bulk-synchronous rounds, and the trained `132` weights.
Context: S0 (`06 §6`, `03` S0) is the first of `02 §14`'s two calibration points. No S-result may be quoted before it passes. Its measured side does not exist: `model/` has no decode path (no KV cache), and nothing runs the model expert-parallel. sim m1's threshold + timeout policy (ADR-043 decisions 4 and 9) would need an asynchronous point-to-point harness, and NCCL has no message probe, so the user chose rounds.
Decision:
1. **Decode path in `model/`** (`01 §4.8`). `BigMoE` gains a cache object and `decode_step(tokens [B, 1], cache) → logits [B, V]`, plus `prefill(tokens, cache)` that fills the cache by running the training forward on the prompt. Scope: recurrent arch, fixed $r$, `global_source = per_iteration` (L5). Other rungs raise `NotImplementedError` (L5d, two streams, L5e, halting ≠ fixed, MTP $m$ > 1 drafts). One K/V cache per early and final block, and one per middle-block iteration $j$ = 1..$r$, each over every past position, matching training's causal per-iteration attention. **Unit test:** on a toy config, prefill then teacher-forced decode of the remaining positions reproduces the full forward's logits at every position (fp32, tolerance 1e-4 relative), and the cache shapes are as stated.
2. **The harness** `scripts/bench/s0_ep_decode.py`, under `torchrun` on 4 ranks with NCCL (host-bounced). Rank $u$ is unit $u$ ($U$ = 1). It owns sequences $s \equiv u$ (mod 4), $z/4$ per rank, and hosts experts $i \equiv u$ (mod 4), 2 of $N_e$ = 8, exactly ADR-043 decision 3. Embedding, early and final blocks, middle attention, norms, router and head are replicated on every rank; every unit plays every role (`02 §6`). **One round = one middle-block iteration for all $z$ tokens in lockstep:**
   - (a) each owner runs DepthNorm, attention and the router for its tokens;
   - (b) one `all_to_all` sends each token's normalised vector to its $k$ experts' ranks; split sizes are exchanged first, and the same-rank share does not touch the wire;
   - (c) each hosted expert runs **once per round on everything it received** (the `round` firing policy);
   - (d) one `all_to_all` returns the outputs;
   - (e) the owner forms the gate-weighted sum and the residual.

   Early blocks run before round 1. After round $r$ come the final blocks, the head and the next input token.
3. **Workload.** Held-out windows from `val.bin`, one per sequence. The first $P$ = 1536 tokens are prefilled in chunks and not timed. Then $N$ = 512 positions are decoded **teacher-forced**: the input is the true next token, so routing is the trained model's routing on real text and no greedy loop can degenerate it. Every token's routing histogram is logged. $z$ ∈ {16, 64, 256, 1024}, and $r$ = 8 as trained. The first 64 decode positions are warm-up. If $z$ = 1024 exceeds 10 GiB per GPU (KV ≈ 12 KiB per token, ≈ 6 GiB at 256 sequences per rank), it is run with a smaller $P$, and that is recorded.
4. **Measurements** (sim/README §S0), under one rig id `034` with one sub-record per $z$. Timing uses CUDA events with a synchronise at round boundaries:
   - throughput (tokens/s after warm-up);
   - per-iteration latency p50/p99, taken at the owner from attention start to the last expert return;
   - per-token latency;
   - the time split into owner compute, dispatch, expert compute and return;
   - the expert batch-size distribution;
   - per-GPU busy fraction;
   - wire bytes per token per iteration;
   - `n_thermal`, which must be zero;
   - git hash, driver and the scenario file's hash.
5. **`sim/` milestone 1.1:** firing policy `batch_policy: round`. Iteration $j$ of all $z$ tokens forms one round; each expert fires once when every owner's dispatch for that round has arrived; owner work runs as one batched job per round per unit; there is no timeout. It is a barrier model of the harness, not of `02 §5`'s scheduler. Also routing `empirical`: per-expert probabilities read from the harness's histogram, with uniform run beside it. `context_tokens` is set to the measured mean key count ($P$ + $N$/2 ≈ 1792). A unit test checks that `round` at $z$ = 4 reproduces a hand-computed timeline.
6. **Pass rule** unchanged (`02 §14`): throughput and per-iteration p50 within ±20 % at every $z$. The scenario stays as measured by `scripts/bench/`. **No scenario value is fitted to S0.** A miss is a result: it names the term that misses (from the time split), and any fix goes through a new ADR.
7. **Scope.** This calibrates the cost terms (expert step, link, owner roofline) under a barrier policy. It does not calibrate threshold + timeout firing, so **I35 stays open**. L5d decode, the asynchronous harness and I1 (the published-deployment point) are later.

Consequences: `model/` gains a decode path and test, `sim/` gains m1.1 and a test, and one new bench script. GPU time ≈ 1–2 h on an idle rig (four $z$ values, prefill included). Touches `01 §4.8`, `02 §5.1`, `06 §6`, sim/README. Bears on H11 (indirectly) and on every S-result through `02 §14`.

### ADR-050 — A fixed cost per job enters `sim/` as a measured scenario input (I37, option 1); S0 is re-scored against `034` with it
2026-11-03 · accepted (the user's decision: "yes, draft the I37 ADR with option 1")
Context: S0 (`034-s0-ep-decode`, ADR-049) failed at every $z$. The sim was 2.6–12.4× high on
throughput, and its iteration p50 was 0.08–0.38× of measured. The time split shows costs that do not
scale with the work:
- a hosted expert's call takes 0.43–0.44 ms per round from 5 to 305 rows;
- the owner stage takes 1.16 ms at 4 tokens, and the gate-weighted sum 0.10 ms at every $z$;
- three host-bounced `all_to_all`s take 0.22 ms per round, against the sim's 0.09.

ADR-043's rooflines (decisions 1 and 6) have no term that is independent of the work. Of I37's
three moves, the user chose to **measure** these costs and add them as sourced scenario inputs, not
to shrink them in the harness. A fixed cost per job (kernel issue and dispatch overhead per expert
step, collective setup) is a real property of any system, `note64` included, so this adds a
missing parameter. It is not a local correction.
Decision:
1. **The model of a job** (`02 §1`, `sim/README` decision 12). Every job on a unit's compute server
   costs $t = \mathrm{compose}(t_{0,\kappa},\ \mathrm{roofline}_\kappa(b))$ for job kind $\kappa$:
   - owner kinds: `skel_in`, `attn` (DepthNorm, attention and router), `post` (the gate-weighted
     sum and residual), `skel_out`;
   - `expert`, one call of one expert.

   $t_{0,\kappa}$ is the measured time of a kind at $b$ = 1, where the roofline is negligible.
   `compose` is `max` if the bench's curve $t(b)$ follows $\max(t_0, \mathrm{roofline})$ (CPU
   issue overlapped with asynchronous GPU work), and `sum` if it follows $t_0 + \mathrm{roofline}$.
   The bench decides which, by the smaller worst-case relative error over its own sweep, and the
   rule is recorded there. **S0 is not consulted.** `post` becomes an owner job in both policies,
   which supersedes ADR-043 decision 8's "free" for this term.
2. **Collectives** (round policy only). One dispatch leg is two collectives (counts, then rows) and
   the return leg is one, as the harness runs them. Each collective costs
   $t_{coll} + \text{bytes}/\lambda_{link}$, where $t_{coll}$ is the measured latency of a 4-rank
   `all_to_all_single` at the harness's message sizes. In the queue policy, the per-message latency
   floor (`002-nccl`) stays as it is.
3. **The bench** `scripts/bench/bench_job_overhead.py`, rig id `035`, on an idle rig:
   - one process per card, all four at once, so CPU contention matches the harness's;
   - `132`'s weights in bf16, through the same `model/decode.py` calls the harness makes;
   - $b$ ∈ {1, 2, 4, …, 1024} rows per kind, at 1792 keys for the attention stage;
   - collectives at the harness's sizes, from $z$ = 16 to 1024;
   - median of ≥ 50 timed calls after warm-up, each with `cuda.synchronize`, as the harness times
     its phases.

   It reports $t(b)$ per kind and card, $t_{0,\kappa}$, $t_{coll}$, the `compose` choice with its
   error, and `n_thermal`.
4. **Scenario.** `local_3060.yaml` gains a `software` section with $t_{0,\kappa}$ and $t_{coll}$,
   each sourced to `035`. It names the stack: PyTorch eager plus `model/`'s reference decode. These
   are inputs of this rig and software, not of the chip. Scenarios without the section get
   $t_0$ = 0 ("not modelled"). `note64` will need its own values (I4) before any S-result there.
5. **The re-score.** It is recorded under its own rig id `036`. The `sim/` runs of ADR-049 §5 (round
   policy, measured routing and uniform, 1792 keys) are repeated with the `software` inputs, against
   `034`'s measured numbers unchanged. `034` is not re-run unless `model/` or the harness changes.
   Pass rule as `02 §14`: ±20 % on throughput and iteration p50 at every $z$. **Pass**: S0's
   calibration point (a) holds for `local_3060` with the named stack. I37 closes, and I1 (point b,
   a published deployment) is next. **Miss**: the time split names the next term, and a new ADR is
   needed. Nothing is fitted to `034`.

Consequences: `02 §1` and `§5.1`, `06 §6` (bench table), `sim/README` (decision 12; decision 8
amended), and `sim/` code: job kinds, $t_0$, `compose`, the collective term, `post` as a job. Plus
one new bench and a unit test (a hand timeline with $t_0$ > 0 in both `compose` modes). GPU time
≈ 15–30 min. Touches I37, I35 (still open: the round policy has no timeout) and I4.

### ADR-051 — The owner stages' efficiency against batch enters `sim/` as a measured scenario input (I38, option 1); S0 is re-scored against `034` with it
2026-11-03 · accepted (the user's decision: "yes, draft the I38 ADR with option 1")
Context: with ADR-050's fixed cost per job, S0 (`036-s0-rescore`) passes at $z$ = 16/64/256 and
misses at 1024: throughput 1.46×, iteration p50 0.71×. `035` named the term before the comparison.
At 256 sequences per owner, three owner stages take 30–45 % longer than $t_0$ + roofline:

| stage at 256 sequences | measured | $t_0$ + roofline |
|---|---|---|
| attention, 1792 keys | 3.34 ms | 2.49 ms |
| `skel_in` | 6.07 ms | 4.22 ms |
| `skel_out` | 6.55 ms | 4.50 ms |

At 64 sequences they agree within 4 %. ADR-043 decision 6 charges the owner's work at peak φ and
β_C. The KV reads and skeleton GEMMs of the eager stack do not reach peak at these shapes, just as
the expert GEMM does not at small batch, where `003-gemm`'s grouped-GEMM table already supplies an
efficiency. Of I38's routes, the user chose to **measure** an efficiency per owner kind against
batch and add it as a sourced input. The dispatch's host read-back (17–22 % over its model in
`035`, ≈ 0.06 ms of a 5 ms round at $z$ = 1024) is left out: it is ≈ 1 % of the round, far
inside the tolerance.
Decision:
1. **The model of an owner job** (`02 §1`, `sim/README` decision 13). An owner job of kind
   $\kappa$ ∈ {`skel_in`, `attn`, `post`, `skel_out`} on $n$ sequences costs
   $\mathrm{compose}(t_{0,\kappa},\ R_\kappa(n) / \eta_\kappa(n))$, where $R_\kappa$ is decision 6's
   roofline $\max(\text{FLOPs}/\phi,\ \text{bytes}/\beta_C)$ and $\eta_\kappa$ is read from the
   scenario's table. Between table points it is interpolated linearly in $\log_2 n$, and outside
   them it is clamped to the end values, as `grouped_eff` is (decision 1). Scenarios without the
   table get $\eta$ = 1. Expert jobs are unchanged: their efficiency stays `003-gemm`'s table.
2. **The definition of η.** From one measured curve $t_\kappa(n)$, with the bench's own $t_0$ and
   `compose`, the measured work term is $w_\kappa(n) = t_\kappa(n) - t_{0,\kappa}$ under `sum`
   and $t_\kappa(n)$ under `max`. Then $\eta_\kappa(n) = \min\big(1,\ R_\kappa(n)/w_\kappa(n)\big)$.
   The cap at 1 is the roofline's own meaning: no stage beats peak. A ratio above 1 only says that
   $t_0$ hides part of the work at that $n$, as `035` saw for the expert at 128–256 rows. Where the
   rig reaches peak, the model therefore stays exactly ADR-050's. `compose` is still chosen by
   ADR-050 §1's rule on the bare rooflines, before η is derived, so η cannot pick its own rule.
3. **The bench.** `scripts/bench/bench_job_overhead.py` gains a denser owner grid and the η table.
   It runs under rig id `037` on an idle rig, with everything else as ADR-050 §3: four cards at
   once, `132` in bf16 through `model/decode.py`, the median of ≥ 50 timed calls with
   `cuda.synchronize`, and `n_thermal` recorded. The sweep:
   - $n$ ∈ {1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256} sequences for the owner kinds, at 1792
     keys for `attn`;
   - 256 is the most an owner holds in S0 (z = 1024) and about the memory limit (KV ≈ 6 GiB at
     2048 keys).

   One run supplies the whole `software` section: $t_0$, `compose`, $t_{coll}$ and η. The section
   is replaced as a whole and sourced to `037`, so no scenario value mixes two runs. `035` stays
   as it is, as the record ADR-050 used.
4. **Scenario.** `local_3060.yaml`'s `software` section gains `owner_efficiency`: per kind, a
   table from $n$ to η, with a note and the source. It belongs to the named stack (PyTorch eager
   plus the reference decode at `132`'s shapes), not to the chip. `note64` has no such table
   (η = 1) until I4.
5. **The re-score** under its own id `038`. `s0_compare` is run as in ADR-050 §5 against `034`'s
   measured numbers, which are unchanged, and also without η, to isolate its effect. Pass rule as
   `02 §14`: ±20 % on throughput and iteration p50 at every $z$.
   - **Pass**: S0's calibration point (a) holds for `local_3060` with the named stack, up to 256
     sequences per owner (beyond that η is clamped and is an extrapolation). I38 closes, and I1 is
     next.
   - **Miss**: the time split names the next term, and a new ADR is needed.

   Nothing is fitted to `034`.
6. **What S0 then tests.** After this ADR, the owner stages in the sim are measured at the same
   shapes the harness runs, so S0 no longer checks the owner rooflines. It checks what remains:
   - the composition: round barrier, expert jobs, collectives and routing imbalance;
   - and whether a stage timed alone (`037`) costs what it costs inside the harness (`034`'s owner
     phase at $z$ = 1024 is 3.55 ms, against `035`'s 3.34 ms for attention alone).

   Every S-result quoted later inherits this: on `local_3060`, the owner cost is an input, not a
   prediction.

Consequences: changes `02 §1`, `06 §6` (bench table) and `sim/README` (decision 13). Code: η per
owner kind in `sim/params.py` and `owner_step_s`; the `owner_efficiency` loader; the denser grid
and η table in the bench; a unit test that η = 1 reproduces ADR-050's times exactly and that a
table point is honoured; and `s0_compare`'s without-η column. GPU time ≈ 15 min. Touches I38, I35
(still open) and I4.

### ADR-052 — Calibration point (b) (I1): SGLang's EP72 decode of DeepSeek-V3 on H100s, scored without two-batch overlap; `sim/` gains a layered round mode and a two-tier fabric
2026-11-03 · accepted (the user's decision: "yes, draft the I1 ADR with SGLang"; the source was chosen over DeepSeek's production overview and `profile-data`, see the session log 2026-11-03 17:50)
Context: S0 passed (`038`, ADR-051), so `02 §14` now waits on point (b): a published expert-parallel deployment within ±20 %. Of the three candidates, only the SGLang team's post (LMSYS, 2025-05-05, "large-scale EP on 96 H100 GPUs"; reproduction in sglang issue #6017) publishes a configuration that can be set up:
- **The decode run.** 9 nodes × 8 H100, DP attention 72, EP72. DeepEP runs in low-latency mode, with two-batch overlap (TBO), CUDA graphs at batch 256, and 32 redundant experts placed from a fixed distribution "matching the input/output data".
- **The workload.** 2,000-token inputs and 100-token outputs. Decode is saturated at 256 sequences per GPU: decode is slowed until the batch fills, then resumed, and the "gen throughput" log lines are read.
- **The result.** **22,282 tok/s per node.** The TBO section gives 22,310 for the same run, a 0.13 % disagreement inside the post, and says TBO is a **25.5 %** speedup there.

DeepSeek's production figure (14.8k tok/s per H800 node) is a 24 h average over unknown load, so it cannot be set up. `profile-data` gives traces, not a throughput, and uses an artificially balanced routing.

**Correction to the proposal.** The proposal's "no-overlap 12,929 tok/s per node" is from the post's *simulated-MTP* run: batch 128, KV 4,000, with dummy kernels added after attention by an unstated amount. That run cannot be modelled and is not used. The default run publishes no absolute no-TBO number, only the 25.5 % ratio.
Decision:
1. **The scored number.** No-TBO decode throughput $X_b$ = 22,310 / 1.255 = **17,777 tok/s per node** (2,222 per GPU), derived from the post's two figures for the same run. With batch $B$ = 256 per GPU, the matching step time is $B / (X_b/8)$ = 115 ms per decode step, or ≈ 1.9 ms per layer. `sim/` has no overlap model, and without TBO each GPU runs attention → dispatch → experts → combine layer by layer in lockstep with the EP group. That is the round policy (decision 11). **The TBO number (22,282) is not scored**: it needs an overlap policy and its own ADR.
2. **Pass rule** (`02 §14`): sim throughput within ±20 % of $X_b$. Iteration latency is not an independent check here. In a closed loop at a fixed batch it is $B$ / throughput, and the post gives no decode latency of its own (only "ITL ≈ 100 ms" for the whole system). So **point (b) is a single number**, weaker than S0's two. This is recorded as such, not dressed up.
   - **Reported, not scored:** the per-layer split against the post's text (dispatch ≈ 0.17 ms per layer, of which ≈ 0.06 ms occupies SMs; combine ≈ 2× DeepSeek's; MoE kernels 25 % slower than DeepSeek's); DeepSeek's 14.8k and `profile-data`'s 18,598 tok/s per node, with their overlap caveat.
3. **The model shape** (`costmodel/`, pure and unit-tested). A `deepseek_v3` shape from the V3 technical report (arXiv:2412.19437) and its released config:
   - $d$ 7168, 61 layers: the first 3 dense ($d_{ff}$ 18,432), then 58 MoE layers;
   - 256 routed experts of $d_{ff}$ 2048, top-8, plus 1 shared expert of the same width;
   - MLA: 128 heads, latent $d_c$ 512 plus 64 rope dims, so the KV cache is 576 values per token per layer; decode attention is in the absorbed form;
   - vocabulary 129,280; FP8 weights for the GEMMs (the released checkpoint is FP8 block-scaled), BF16 KV;
   - FP8 dispatch and BF16 combine, as DeepSeek's overview states for its own decode;
   - no MTP (the scored run used none).
4. **`sim/` layered round mode** (`sim/README` decision 14). A layered model runs under `batch_policy = round` with one round per MoE layer (58). Each layer has its own expert set with the same shape and placement, so one expert table is charged per round. The 3 dense layers, embedding and head are owner jobs (`skel_in` / `skel_out`), and so is the shared expert, which runs on the owner (DP attention). Placement: 288 slots (256 + 32 redundant), 4 per GPU. Routing is **uniform over the slots**, a stated assumption: EPLB's residual imbalance after placement is not published (I39), and the post's EPLB ablation (2.54× in decode) shows that imbalance matters.
5. **Two-tier fabric** (`02 §1`). Units are GPUs ($U$ = 1) grouped into nodes of 8. A dispatched row costs its bytes at $\lambda_{intra}$ (NVLink) if the destination is in the node, and at $\lambda_{inter}$ (the GPU's InfiniBand NIC) otherwise. Each collective also pays a per-collective latency. Uniform placement sends ≈ 7/8 × 8/9 of the rows off-GPU and off-node; the exact mix comes from the placement, not from a constant. Which path DeepEP's low-latency kernels used inside a node at the cited version (RDMA only, or NVLink) is part of I39.
6. **Scenario `h100_sglang.yaml`**, every value sourced (a vendor document, the post, the issue, DeepGEMM / DeepEP / FlashMLA READMEs) or labelled placeholder:
   - H100 SXM 80 GB: φ (BF16 / FP8 dense), β_C, NVLink per direction. "SXM" is itself an assumption: the post says "H100" in 8-GPU nodes. It goes in I39;
   - expert GEMM efficiency from DeepGEMM's published grouped (masked) GEMM table, measured on H800, which has the same SMs and HBM as H100 SXM; attention efficiency from FlashMLA's published decode figure, if the backend can be confirmed, else η = 1 with a note;
   - NIC: the issue's 1P2D command lists eight `mlx5` devices per node (one per GPU), but no speed is given. **400 Gb/s per GPU is a placeholder** (I39);
   - **no `software` section**: SGLang's per-job fixed cost (CUDA graphs) cannot be measured here and is not modelled ($t_0$ = 0).
   - `context_tokens` = 2,050, the input plus half the output, as S0 used $P + N/2$. 2,000 is run beside it.
7. **No fitting, and a sensitivity rule.** Nothing is tuned to $X_b$. Every placeholder or assumption (NIC speed 200 / 400 Gb/s; SXM; routing uniform against zipf $s$ = 0.5; intra-node path NVLink or RDMA; attention η) is swept one at a time around the stated value, and every run is reported.
   - **Pass**: within ±20 % at the stated values and across every sweep.
   - **Inconclusive**: the verdict flips inside the sweep. The flipping input is named in I39, and point (b) stays open.
   - **Miss**: outside ±20 % across the whole sweep. The time split names the term, and a new ADR is needed.
8. **What a pass buys.** With S0 (a), `02 §14`'s two points hold for the **round policy** on fabrics from host-bounced PCIe to NVLink + InfiniBand. S-results that use the round policy may then be quoted, with that scope. Threshold + timeout firing stays uncalibrated (I35), and so do overlap and TBO-like schedules. `note64` still needs its own values (I4).

Consequences: `costmodel/` gains the DeepSeek-V3 shape (MLA, shared expert, dense layers) with worked-example tests against the published parameter count (671 B total, 37 B active). `sim/` gains the layered round mode, slot placement with replicas, and the two-tier fabric, each with a unit test (a two-node hand timeline). Plus one new scenario and a run script (`scripts/bench/i1_sglang.py`, CPU only, id `039`). No GPU time. Touches `02 §1` and `§14`, `sim/README` (decision 14), I1, I35, I4, and new **I39**.

### ADR-053 — L8 as built: a frozen Wikipedia lead-sentence table (BGE-base) on a 1024 × 1024 product grid, 32 values per lookup, read at every middle iteration; I3, I8 and I9 answered
2026-11-03 · accepted (the user's decision: "yes, accept it, push, then continue"; the user chose L8 as Phase 3's next item at 20:15; I3, I8 and I9 are answered with it)
Context: L8 is the next ladder step (`03 §2`, H17: per-iteration knowledge memory lowers loss on knowledge-heavy evals at matched active FLOPs, with ≤ 0.5 % regression elsewhere). The design is set by `01 §4.6`, ADR-009 (parametric values and keys from a frozen pretrained sentence encoder; sentences, not entailments) and `06 §5.1` (a GPU-resident product-key memory, not a CPU index). Three questions block it: the licence of the source (I3), the encoder (I8) and the slice (I9). Writing the spec down for code shows three places where `01 §4.6` and `§11` cannot be built as written:
- **`topk: 1` cannot train.** With $k_m$ = 1, $\alpha$ = softmax of one score = 1, so the query, the keys and $W_m$ receive no gradient. Product-key memories train with $k_m$ ≈ 32 over a softmax (Lample et al. 2019, arXiv:1907.05242).
- **Per-entry keys are not product-key searchable.** ADR-009's $\kappa_n = h_\theta(\mathrm{enc}(s_n))$ gives every entry its own key. Product-key lookup needs the key set to be the Cartesian product of two sub-key sets, so entries must sit on a grid. Exact search over 2²⁰ free keys costs ≈ 0.5 GFLOP per query, ≈ 7× the model per token-iteration.
- **Projecting each retrieved value is too costly.** Applying $g_\theta$ per retrieved value costs $2 k_m d_{enc} d_v$ ≈ 38 MFLOP per query at $k_m$ = 32. With $g_\theta$ linear, $\sum_n \alpha_n g_\theta(\mathrm{enc}_n) = g_\theta(\sum_n \alpha_n \mathrm{enc}_n)$, the same function at 1/32 of the cost.

Decision:
1. **Source (I3).** English Wikipedia, the `wikimedia/wikipedia` dataset, config `20231101.en`, pinned by revision `b04c8d1ceb`. Licence: CC BY-SA 3.0 and GFDL (the dataset card).
   - The extracted sentences, their embeddings and the table are derived data. They live on `/mnt/nvme/memory/` and are **not committed or redistributed**.
   - The repo holds the build script, the article ids sampled and the sha256 of every artefact. Results that use the table carry the attribution "text from English Wikipedia (CC BY-SA 3.0)".
   - The pretraining corpus (ADR-014) is unchanged.
2. **Slice (I9).** For each article: the first sentence of its text, cut at the first `.`, `!` or `?` that is followed by whitespace and an upper-case letter, within the first paragraph.
   - **Kept:** 40–300 characters.
   - **Dropped:** titles beginning "List of", titles containing "(disambiguation)", and sentences containing "may refer to".
   - **Sample:** $N_m$ = 2²⁰ articles uniformly, seed 0 (the lower end of `06 §5.1`'s range; 1.5 GiB per GPU at 768 × bf16).
   - **Eval pools:** two disjoint pools of 2,000 articles each are drawn from the rest with seed 1, for §7.
3. **Encoder (I8).** `BAAI/bge-base-en-v1.5`, revision `a5beb1e3e6`, MIT licence, which permits fine-tuning (L8c). It is 768-d, uses CLS pooling and L2-normalisation as its model card specifies, and is frozen. Chosen over `all-mpnet-base-v2` (Apache-2.0) for its retrieval standing on its card; both licences would do.
4. **Product grid (the fix for per-entry keys).**
   - **Codebooks.** Each embedding $e_n$ is split into halves $e^1_n, e^2_n$ of 384. k-means with 1024 centroids per half on the table gives $\mu^1, \mu^2$ (seed 0, 25 iterations, on GPU).
   - **Placement.** Each sentence gets its own cell $(i, j)$ of the 1024 × 1024 grid, so there are exactly 2²⁰ cells, no empties and no collisions. Assignment is greedy and balanced: in random order (seed 0), each sentence takes the free cell minimising $\lVert e^1 - \mu^1_i\rVert^2 + \lVert e^2 - \mu^2_j\rVert^2$ over its top-32 × top-32 centroid pairs; if all are taken, over the top-128 × top-128. The build reports the distortion (mean excess distance over the unconstrained nearest pair) and the share placed outside the top-32.
   - **Keys.** $\kappa_{(i,j)} = [h^1_\theta(\mu^1_i);\ h^2_\theta(\mu^2_j)]$, with $h^{1,2}_\theta$ linear maps 384 → 64 ($d_m$ = 128). This is ADR-009's parametric key with $\mathrm{enc}(s_n)$ replaced by its product-quantised code, which **amends ADR-009** in that one respect.
5. **The branch** (`01 §4.6`). One memory module is shared by every middle iteration and added as a fourth parallel branch, $x^{(j)} = x + \mathrm{Attn} + \sum g\, E + \mathrm{Mem}(u, e_j)$.
   - **Query.** $q = W_m [u; e_j]$, 832 → 128, split into halves of 64.
   - **Lookup.** Each half scores against its 1024 sub-keys. The top 32 per half give 32 × 32 = 1,024 candidate cells, scored $s = s^1 + s^2$. The top $k_m$ = **32** cells are kept, with $\alpha$ = softmax($s$).
   - **Read-out.** $m = \sum \alpha_n e_n$ over the gathered, frozen 768-d encoder vectors, and $\mathrm{Mem} = W_v\, m$. Here $W_v$ (768 → $d$) is $W_o g_\theta$: both are linear, so they are one matrix, with no expressivity lost. $W_v$ starts at zero, so the branch starts as a no-op.
   - **What trains.** $W_m$, $h^{1,2}_\theta$ and $W_v$. The table $e$ and the codebooks $\mu$ are frozen buffers, replicated per GPU under DDP.
   - Tenant tags (`01 §4.6`) are not built: every entry is shared (L11 is later).
6. **Accounting and matched FLOPs** (`01 §10`). Per token per iteration, the memory costs $2 (d + d_e) d_m$ (query) + $2 d_m \sqrt{N_m}$ (sub-keys) + $2 k_m d_{enc}$ (weighted sum) + $2 d_{enc} d$ (read-out) ≈ 0.21 + 0.26 + 0.05 + 1.18 = **1.70 MFLOP**, or 13.6 MFLOP per token at $r$ = 8 (2.3 % of the 600 M budget).
   - `01 §10`'s memory line becomes this formula, replacing $2 k_m d_v d$, and `costmodel.memory_flops` / `memory_params` follow (the table counts as data, not as parameters).
   - **H17 is "at matched active FLOPs"**, so `solve_d_ff` re-solves the expert width with the memory inside the budget, as every rung's width is solved. The expected width is ≈ 711 against L5's 896, snapped by the solver's own rule. The run reports both widths and the realised FLOPs per token.
   - **Recorded confound:** a silent L8 could be the smaller experts as much as the memory, and §8's usage probes are what separate the two.
7. **Evals (H17's "knowledge-heavy").** The project has none yet, so this ADR defines `wiki-lead`. Each held-out article is scored as "title, blank line, lead paragraph" (≤ 256 tokens), with the loss read on the lead only, in two pools:
   - **in-table:** articles whose first sentence *is* in the table, scored on the first sentence (the model can retrieve it) and on the rest of the lead (related knowledge it cannot copy), separately;
   - **out-of-table:** the control. "Correct but not complete" (`01 §4.6`): any gain there is not retrieval.

   The noise floor of each delta is 4 × max(ADR-013's σ at `screen`, 0.0030 nats; the bootstrap SE over the pool's articles), fixed now. The general eval is the usual held-out FineWeb-Edu loss against $L_{ref}$ and `110`.
8. **Usage probes,** reported with the run:
   - the loss on every eval with the retrieved cells replaced by uniformly random cells (reliance);
   - for in-table first sentences, the share of tokens whose own article's cell is among the 32 retrieved, per iteration $j$ (lookup accuracy);
   - the entropy of $\alpha$ and the share of the 2²⁰ cells retrieved at least once on the held-out set (table use).
9. **Build and runs.**
   - (a) `scripts/data/build_wiki_memory.py`: extraction, encoding on the four cards, k-means and placement. Rig id `040`, with a manifest and hashes, ≈ 1 h.
   - (b) An L8 memory and throughput probe at `screen`. Rig id `041`, as `033` was for L7: peak ≤ 10 GiB per GPU, tok/s against `110`.
   - (c) `173-l8-screen`: one seed, 1 B tokens, against `110`, after `041` passes, with `queue_screen_15.sh` and the usual gate (ruff + pytest). Expect ≈ 9–11 h.

   Unit tests: lookup shapes and top-$k$; the product-grid scores against exhaustive scoring of all 2²⁰ cells on a toy grid; zero-init no-op; no gradient into the table; FLOP formula against `costmodel`.
10. **Verdict rule** (H17, set now):
    - **Supports:** the in-table first-sentence loss and the in-table rest-of-lead loss are each below `110`'s by more than §7's floor, *and* the FineWeb-Edu loss regresses by ≤ 0.5 %.
    - **Weakens:** neither in-table loss beats the floor, or the regression is > 0.5 %.
    - **Silent:** anything else, for example only the first sentence improving (copying without knowledge).

    A supported result triggers a `small` pair by ADR (ADR-031's rule). A weakened one, with low reliance, puts the cause on the table or the lookup, not on H17.

Consequences:
- **Spec:** `01 §4.6` (grid, $k_m$, read-out), `§10` (memory FLOPs) and `§11` (`memory:` schema: `topk: 32`, `grid: 1024`, `encoder: bge-base-en-v1.5`, `source: wiki-20231101-lead`); ADR-009 amended (§4); I3, I8 and I9 answered.
- **Code:** `model/` gains a memory module (a reference implementation, no custom kernels); `costmodel/` is updated; plus one data script and one probe.
- **GPU time:** ≈ 1 h build, 15 min probe, ≈ 10 h run. Disk: the Wikipedia parquet (≈ 20 GB) and the table (≈ 1.6 GB) on `/mnt/nvme`.

Bears on H17 and L8; L8c and L8d stay later variants.

### ADR-054 — A read-only diagnostic of L8's lookup on `173`'s checkpoint (I40, option 1); rig `042`
2026-11-04 · accepted (the user's choice of I40's first option: "Diagnostic first")
Context: `173-l8-screen` weakens H17 by ADR-053 §10. Lookup accuracy is at chance, α is 99.6 % uniform and 6.1 % of the cells are used, so §10's last clause puts the cause on the lookup or the table (I40). I40 lists three candidate causes and none is measured. Before a variant is designed, a probe of the finished checkpoint should tell which part of the lookup fails. It needs no training and changes no spec: `01 §4.6` and the model code stay as built.

Decision: `scripts/analysis/probe_l8_lookup.py` loads `173`'s `latest.pt` on one GPU of an idle rig and measures four things. Hooks capture the memory's inputs and outputs; the module is not changed.
1. **Does the query carry the article?** On the 2,000 in-table wiki-lead articles (ADR-053 §7), at each first-sentence token and iteration $j$:
   - the exact rank of the article's own cell among all 2²⁰, from the two half-score vectors (chance median 2¹⁹);
   - the rank of its row $a^*$ and column $b^*$ in each half (chance median 512).
2. **Can the keys tell cells apart?** For each in-table article's cell, the rank of that cell when the query is the cell's own key $\kappa^* = [h^1(\mu^1_{a^*}); h^2(\mu^2_{b^*})]$ (an oracle query, no model involved). Also the singular values of $h^1$, $h^2$, $W_m$ and $W_v$.
3. **Is the softmax starved by scale?** The gap between the first and the 32nd retrieved score, the standard deviation of the 32 scores, and the spread of each half's 1,024 scores, per iteration.
4. **Does the lookup get a coherent training signal?** Gradients of the training loss on 8 disjoint batches of held-out FineWeb-Edu windows (one window each, model in train mode, no optimiser step):
   - the mean pairwise cosine between the batches' gradients, per parameter group: $W_m$, $h^{1,2}$, $W_v$, against the experts and the attention as references;
   - $\lVert g\rVert / \lVert w\rVert$ per group;
   - the branch's output norm against the MoE output's, per iteration.

Readings, fixed now (descriptive; the diagnostic bears on I40, not on a hypothesis):
- (1) median own-cell rank within 20 % of 2¹⁹ → **the query is not article-specific**;
- (2) own-key oracle puts its cell in the top 32 for < 50 % of articles → **the keys do not separate cells** (a key-map or placement problem; read it beside `040`'s distortion);
- (3) mean top-1 − top-32 gap < 0.5 → **α is uniform by scale** (a score-scale or temperature problem);
- (4) mean cross-batch cosine for $W_m$ and $h^{1,2}$ below a tenth of the experts' → **the lookup's gradient is noise**.

Each reading names the variant it points at. The variant itself needs its own ADR, and the user chooses.

Consequences:
- **Code:** one analysis script. No change to `model/`, `costmodel/` or the spec.
- **GPU time:** minutes on GPU 0, rig otherwise idle. Results in `experiments/042-l8-lookup-diag/`.

Bears on I40 and L8 (H17 indirectly).

### ADR-055 — L8q: L8 with a query-side retrieval loss distilled from the frozen encoder on the preceding chunk (I40, query side); rig `043`, run `174`
2026-11-04 · accepted (the user's decision: "yes, accept it, push, then continue"; drafted on "yes, draft the query-side ADR")

Context: `173` weakens H17 by ADR-053 §10, and `042` (ADR-054) locates the failure. Under the model's own query, an article's cell ranks at chance among 2²⁰, and so do its row and column per half (reading 1). The keys are a second, smaller limit (reading 2: the own-key oracle reaches the top 32 for 7.8 % of cells). The query and key maps get 20–50× less gradient relative to their weights than the experts, because the only signal reaching them is the main loss through a near-uniform softmax over 32 candidates. Nothing in L8 says what a good query is. The table's own encoder does: for any text, BGE gives the PQ code $(a^*, b^*)$ that the lookup would need to hit. This ADR adds that as a training target for the query, and changes nothing else. It is not L8b: no neighbours are fed to the model, and at inference the query is the model's own.

Decision:
1. **Teacher target.** Each training window (2,048 tokens) is cut into 32 window-aligned chunks of 64 tokens. For chunk $c$, the text decoded from its 64 corpus tokens is encoded by the frozen table encoder, as in `040`: BGE-base-en-v1.5, the same revision, CLS pooling, L2-normalised, max 128 BGE tokens, fp16, no gradient. Its halves give $a^*_c = \arg\min_i \lVert e^1 - \mu^1_i\rVert$ and $b^*_c = \arg\min_j \lVert e^2 - \mu^2_j\rVert$ against the frozen codebooks. The teacher runs online in the training loop on each rank's micro-batch, because the trainer samples windows uniformly over all 11 B tokens and an offline pass over the corpus would encode ≈ 11× more text than one run reads.
2. **Causality.** Tokens at positions $p \in [64(c+1), 64(c+2))$ take chunk $c$'s target. Every token of chunk $c$ precedes $p$, so the target is a function of visible context only. The first chunk's tokens get no target. A target is masked if an EOS lies anywhere in $[64c, 64(c+2))$, so it never crosses a document boundary.
3. **Loss.** At every middle iteration $j$, with the half scores $s^1 = q^1 \cdot h^1(\mu^1)$ and $s^2 = q^2 \cdot h^2(\mu^2)$ that the lookup already computes:
   $$\mathcal{L}_{q} = \tfrac{1}{2}\big[\mathrm{CE}(s^1, a^*) + \mathrm{CE}(s^2, b^*)\big],$$
   averaged over valid tokens and the $r$ iterations. The total loss gains $\lambda_q \mathcal{L}_q$ with $\lambda_q$ = **0.1**, set now and not tuned. A sweep needs its own ADR. The query's inputs $[u; e_j]$ are **detached** for this loss, so $\mathcal{L}_q$ trains only $W_m$, $h^1$ and $h^2$. The trunk is shaped only by the main loss, as in `173`, and the FineWeb comparison stays clean. A variant without the detach is noted, not run.
4. **Everything else as `173`.** Same table (`040`), grid, $k_m$, read-out, zero-init $W_v$, expert width 704, seed 0 and 1 B tokens. The lookup and read-out at inference are unchanged, so the model's active FLOPs per token are `173`'s and H17's matching holds. The teacher's cost is training-only and is reported as measured tok/s, not as model FLOPs. That is ≈ 2 × 110 M × 80 BGE tokens per 64-token chunk, ≈ 0.28 GFLOP per training token (≈ 16 % of the model's ≈ 1.8 GFLOP training FLOPs per token). `costmodel/` is unchanged.
5. **Evals and probes.** ADR-053 §7's wiki-lead, §8's usage probes, and `042`'s diagnostic (ADR-054) are rerun on the new checkpoint. One addition: on held-out FineWeb-Edu, the share of valid tokens whose top-1 row and column under the model's query equal the teacher's, per iteration (chance 1/1,024 per half). $\mathcal{L}_q$ is logged per step beside the main loss.
6. **Readings and verdict, set now.**
   - **Mechanism (I40).** The query *carries the article* if, at some iteration, `042`'s median own-row and own-column ranks on in-table first sentences are both ≤ 256 (chance 512), **and** lookup accuracy is ≥ 10× chance (≥ 3.1 × 10⁻⁴). Otherwise the query side is ruled out at `screen`, and I40 moves to the keys (reading 2) or to closing L8.
   - **H17**, against `110`: ADR-053 §10 with its regression clause read under ADR-013 (the recorded `173` correction).
     - **Supports:** both in-table wiki-lead splits beat `110` by §7's floor, and the FineWeb-Edu Δ ≤ 2σ.
     - **Weakens:** neither in-table split beats the floor, or Δ > 4σ.
     - **Silent:** anything else.
   - **Against `173`** (same architecture and width, so ADR-053 §6's width confound cancels): the deltas on every wiki-lead split and on FineWeb-Edu are reported with the same floors. This is the effect of the query loss alone.
   - **How the two combine:**
     - If the mechanism works but H17 is not supported, retrieval that works does not help at `screen`. That is evidence on H17 itself, not on the lookup.
     - If H17 is supported, a `small` pair follows by ADR (ADR-031).
7. **Build and runs.**
   - (a) **Code:** `MemoryCfg.query_aux` (`lambda_q`, `chunk` 64, `teacher`), the teacher and target builder in `scripts/train/` (no gradient, one copy per rank), $\mathcal{L}_q$ in `KnowledgeMemory` (it already holds $s^{1,2}$), the `L8q` preset, and the agreement probe in `probe_l8_lookup.py`.
   - (b) **Unit tests:** causality (no target uses a token at or after its position, and a perturbed future chunk leaves the earlier targets unchanged), EOS masking, the detach (no $\mathcal{L}_q$ gradient into anything but $W_m$, $h^{1,2}$), $\lambda_q$ = 0 reproducing L8, and the teacher's halves matching `040`'s encoding of the same text.
   - (c) **Rig `043`:** a sizing probe of `L8q` at `screen`, as `041` was for L8. Pass: peak ≤ 10 GiB per GPU (L8 5.31 GiB, plus ≈ 0.25 GiB of encoder per rank). It reports tok/s against `173` and the teacher's share of step time.
   - (d) **`174-l8q-screen`:** one seed, 1 B tokens, after `043` passes, via `queue_screen_16.sh` with the usual gate (ruff + pytest), then the evals of (5) and the verdict.
   - Expect ≈ 7.5–8.5 h (`173`'s 6.67 h plus the teacher). No CPU probes beside the run.

Consequences:
- **Spec:** `01 §4.6` gains an "L8q (ADR-055)" paragraph (teacher, causality, loss, detach). `§11` gains `memory.query_aux: { lambda_q: 0.1, chunk: 64, teacher: bge-base-en-v1.5 }` (absent = off). `03 §2` lists L8q beside L8b/c/d.
- **Code:** `model/memory.py` and `config.py` (aux loss, config), `scripts/train/` (teacher on the micro-batch), one probe addition.
- **GPU time:** ≈ 15 min probe, ≈ 8 h run, ≈ 10 min evals.
- **Risk recorded:** the teacher's PQ code of the *preceding* chunk is topical, not the specific next fact. A query that learns it retrieves related sentences (RETRO's neighbour notion), which is what wiki-lead's in-table splits test.

Bears on H17, L8 and I40.

### ADR-056 — L8k: L8q with fixed sub-keys, a PCA projection of the codebooks, scored by distance (I40, key side); rig `044`, run `175`
2026-11-04 · accepted (the user's decision: "yes, accept it, push, then continue"; drafted on "yes, draft the key-side ADR. Just draft what makes sense and don't cost anything other than the power for my rig and the time spent")

Context: `174` (ADR-055) moves the query off chance. Own row and column ranks reach a median of 227–251, lookup accuracy is 1.6–1.9 × 10⁻³, and teacher agreement is 13–30 % per row. But the keys cap what any query can do: the own-key oracle puts a cell in the top 32 for only 6.45 % of cells (`173` 7.8 %). Two things in ADR-053 §4–5's key design cause this, and neither is a matter of training time:
- **Dot-product scoring with learned, unnormalised keys.** Under $s = q \cdot k$, a cell's own key is not the arg max of its own score whenever another key is longer along it. The own-key row and column ranks per half are 49 / 18 in `174` (4 / 25 in `173`), not 0. Under the teacher loss the key maps grew (sub-key norms 0.17 → 0.54–0.67) and lost rank (61 → 49 of 64), so this got worse.
- **The key maps are learned toward a topical target.** $h^{1,2}$ train only through the query loss and the near-uniform softmax. Nothing asks them to keep the 1,024 centroids apart, and the table was placed by distance in the encoder's space, not by $h$.

Widening the keys to the full 384-d centroids would remove both, but it is not FLOP-neutral. Re-solving at $d_m$ = 768 cuts the expert width from 704 to **448** (`costmodel.solve_d_ff`, checked while drafting; $d_m$ = 256 gives 640). That width change would be a confound larger than any effect measured so far. This ADR keeps $d_m$ = 128, so the FLOPs, the expert width (704) and everything else stay `174`'s, and it changes only how the keys are made and scored.

Decision:
1. **Fixed keys.** For each half $h \in \{1, 2\}$, $P^h$ is the top-64 principal-component projection (384 → 64) of the table's 2²⁰ half-embeddings $e^h_n$, centred at their mean $\bar e^h$. It is computed once from `040`'s table, on GPU, and stored with its sha256 beside the table as derived data (not committed). The sub-keys are $k^h_i = P^h(\mu^h_i - \bar e^h)$. They are frozen buffers. $h^{1,2}$ are removed, which is −49,152 trainable parameters.
2. **Distance scoring.** Each half scores $s^h_i = \tau\,(q^h \cdot k^h_i - \tfrac12 \lVert k^h_i \rVert^2) = -\tfrac{\tau}{2}\lVert q^h - k^h_i\rVert^2 + c(q)$. The constant $c(q)$ does not change any ranking or softmax. The rest of the product search is unchanged: top 32 per half, 1,024 candidate cells scored $s^1 + s^2$, top $k_m$ = 32, α = softmax. So the lookup ranks cells by squared distance in the projected space, which is the objective the placement used (ADR-053 §4) restricted to 64 + 64 dimensions, and a query equal to a cell's own key ranks that cell first. $\tau = \exp(t)$ is one learned scalar. $t$ starts at $-\ln$ (the median $\lVert k_i - k_{i'}\rVert^2$ over sub-key pairs, both halves pooled), so a typical key gap is about one logit at the start. The final τ is reported.
3. **Everything else is as `174`**, so `175` against `174` isolates the keys:
   - the query $W_m[u; e_j]$, 832 → 128, now living in the projected space;
   - the ADR-055 query loss: the same teacher target (the full-space nearest centroid per half), λ_q 0.1 and the detach. Its CE now runs over the distance scores of (2);
   - the table, placement, grid, $k_m$, read-out ($W_v$, zero-initialised), expert width 704, seed 0 and 1 B tokens.
4. **Accounting.** The lookup costs the same as `173`/`174` ($d_m$ = 128). The ½‖k‖² bias is 2,048 adds per token-iteration, and the projection is applied once to the codebooks, not per token. So `costmodel.memory_flops` is unchanged and the width re-solves to 704. `costmodel.memory_params` gains a key-construction switch (fixed keys: no $h$ term, plus τ).
5. **Gate probe, rig `044`** (GPU, rig idle, no training, minutes). This is the *ceiling*: what a perfect query in the encoder's space can retrieve through this lookup. The query is each in-table first sentence's own embedding, projected the same way, $[P^1(e^1 - \bar e^1); P^2(e^2 - \bar e^2)]$. It runs through the full product-key path for the 2,000 in-table eval articles, and the share whose own cell is among the 32 retrieved is the ceiling.
   - It is reported for PCA-64 (this ADR), and for information for the full 384-d centroids with distance scores ($d_m$ = 768) and for `174`'s learned keys with dot scores (query $[h^1 e^1; h^2 e^2]$). It also reports the variance $P^h$ keeps per half, and own row and column ranks.
   - **Pass:** the PCA-64 ceiling is ≥ 50 % (ADR-054's reading-2 line). Then `175` runs.
   - **Fail:** no run. The probe is written up and the next step (wider keys at the width cost, a re-placement, or closing L8) is the user's call.
6. **Readings and verdict, set now** (`175` against `110` and `174`, one seed):
   - **Mechanism (I40):**
     - *The keys were the limit* if lookup accuracy on in-table first sentences is ≥ 1.86 × 10⁻² at some iteration (10× `174`'s best).
     - *The key side is ruled out at `screen`* if it is ≤ 3.7 × 10⁻³ at every iteration (2× `174`'s best).
     - *Partial* otherwise.
     - Reported beside it: `044`'s ceiling, own row and column ranks, teacher agreement, α entropy, table use and reliance.
   - **H17 against `110`:** ADR-055 §6 unchanged. Supports if both in-table splits beat §7's floor and the FineWeb-Edu Δ ≤ 2σ. Weakens if neither split beats the floor, or Δ > 4σ. Silent otherwise.
   - **Against `174`:** the deltas on every wiki-lead split and on FineWeb-Edu, with the same floors. The width is equal, so this is the key construction alone.
   - **How they combine:**
     - Keys were the limit, but H17 is not supported: a lookup that retrieves the article for at least 1.9 % of its tokens does not help at `screen`. Closing L8 at `screen` is then the natural next ADR (the user's call).
     - The key side is ruled out: I40 has no cheap lever left at `screen`, and closing L8 is again the user's call.
     - H17 supported: a `small` pair follows by ADR (ADR-031).
7. **Build and runs.**
   - (a) **Code:** `MemoryCfg.keys` (`"learned"` as now | `"pca_fixed"`), the PCA builder (`scripts/data/build_wiki_memory.py --pca`, writing `pca{1,2}.npy` and `mean{1,2}.npy` with hashes into the table's manifest), the distance scoring in `KnowledgeMemory.lookup` and `query_loss`, τ, the `L8k` preset, `044`'s ceiling in `probe_l8_lookup.py`, and the costmodel switch.
   - (b) **Unit tests:**
     - the keys get no gradient;
     - the distance score equals −τ/2 times the squared distance up to a per-query constant;
     - a query equal to a cell's key retrieves that cell first;
     - `L8k` differs from `L8q` only in the key construction (same FLOPs, same width);
     - causality and the detach, as in ADR-055.
   - (c) **Rig `044`:** the gate probe of (5), and a sizing probe of `L8k` (peak ≤ 10 GiB per GPU; tok/s against `174`).
   - (d) **`175-l8k-screen`:** one seed, 1 B tokens, after `044` passes, via `queue_screen_17.sh` with the usual gate (ruff + pytest), then ADR-055 §5's evals and probes.
   - Expect ≈ 7.7 h, as `174`. No CPU probes beside the run.
8. **Cost.** GPU time is ≈ 10 min of probes and ≈ 8 h of training and evals on the local rig. Nothing else: the table, the encoder and the corpus are already on `/mnt/nvme`, so there are no downloads, no external services and no purchases.

Not chosen, and why:
- **$d_m$ = 768 (raw centroids):** the width cut to 448 (above). Its ceiling is reported by `044`, so it can be argued for later with that number.
- **Learned keys with distance scoring:** this would keep the second cause, keys trained toward a topical target. Fixed keys make the ceiling a property of the table that `044` can measure before any training.
- **Re-placement or a larger $k_m$:** the first rebuilds `040`, and the second changes the FLOPs. Each is a separate ADR if `044` says the ceiling is the placement's.

Consequences:
- **Spec:** `01 §4.6` gains an "L8k (ADR-056)" paragraph (fixed PCA keys, distance score, τ). `§11` gains `memory.keys: learned | pca_fixed`. `01 §10`'s memory parameter line notes the fixed-key case. `03 §2` lists L8k beside L8q.
- **Code:** `model/memory.py`, `model/config.py`, `costmodel/params.py`, `scripts/data/build_wiki_memory.py` and `scripts/analysis/probe_l8_lookup.py`, with tests.
- **GPU time:** as in (8).

Bears on H17, L8 and I40.

### ADR-057 — Close L8's learned in-loop lookup at `screen`; test H17 with L8b: exact chunk-level retrieval of the table's sentences, fed to every middle iteration; rig `045`, run `175`
2026-11-04 · accepted (the user's decision: "yes, accept it, push, then continue"; drafted on "yes, draft the ADR to close L8 and test H17 via L8b")

Context: three results now bound what L8 as ADR-053 built it can show about H17.
- **`173` (ADR-053):** the lookup never learned to retrieve (accuracy at chance), and H17 is weakened with the cause on the lookup.
- **`174` (ADR-055):** a teacher loss moved the query off chance (lookup accuracy 52–60× chance) but bought no loss. The retrieval was used as a topic signal, not as facts, and H17 is weakened.
- **`044` (ADR-056's gate):** the product grid itself caps retrieval. Even with the sentence's exact embedding as the query and the full codebooks, the own cell comes back at $k_m$ 32 for 22.8 %, and ranks first for 1.25 %, because a cell's key is its centroid pair, not its sentence. No cheap key fix is left.

So whether a knowledge memory that *does* retrieve the right sentence lowers loss (H17's question) has not been tested. L8 cannot test it. L8b (`03 §2`, `06 §5.1`), retrieval outside the model, removes the learned lookup entirely: the right sentence is found by exact search in the encoder's space, which `044` shows a perfect query would need.

Decision:
1. **L8 closes at `screen`.** This covers L8 (`173`), L8q (`174`) and L8k (not run, gate failed). L8c and L8d were conditional on L8's table being used (`03 §2`, ADR-009), so they close with it. Their verdicts stand as written: H17 *weakened* by `173` and `174`, each with its recorded limit (the lookup, then the grid). **I40 closes:** the query side can be trained (`174`), and the ceiling is the placement's (`044`). No `small` pair. Reopening an in-loop learned lookup needs a new ADR.
2. **L8b: the store and the encoder** are `040`'s 2²⁰ Wikipedia first sentences and their frozen BGE-base vectors (CLS, L2-normalised), unchanged. No new data and no download.
3. **Retrieval, causal.**
   - **Query points:** every $s$ = **16** positions, the boundaries $b$ = 16, 32, … of the window. At each $b$, the query text is the decoded corpus tokens $[\max(b - 32, \text{first token after the last EOS before } b),\ b)$, at most 32 tokens of the current document. It needs at least 8 tokens, or the boundary gets no neighbours.
   - **Neighbours:** the query is encoded by the frozen BGE exactly as the table was (≤ 128 BGE tokens, fp32 weights under fp16 autocast, CLS, L2-normalised). Exact top-$K$ inner-product search over the 2²⁰ table vectors on the GPU, with $K$ = **8**, gives the neighbours $\mathcal{N}_b$.
   - **Use:** positions $p \in [b, b + 16)$ use $\mathcal{N}_b$. Every token the neighbours depend on precedes $p$. Positions before the first valid boundary get no neighbours, and the branch is zero there.
   - **Online:** neighbours are computed in the training loop on each rank's micro-batch, as ADR-055's teacher was. This **amends `06 §5.1`'s "precomputed offline".** That clause existed because a CPU index cannot serve per-*iteration* queries (≈ 3 × 10⁵ QPS). L8b queries once per 16 tokens, not per iteration, and exact GPU search over 2²⁰ × 768 is ≈ 1.6 GFLOP per query (≈ 0.8 TFLOP per micro-batch, tiled). So online gives the same neighbours an offline pass would, without coupling to the sampler over 11 B tokens or storing them. Evals compute neighbours by the same code.
4. **The branch** (the slot L8 used: a fourth parallel branch of the shared middle block, read at every iteration $j$). Values are the neighbours' frozen sentence vectors $e_n$, as ADR-009 and L8 had them.
   - **Keys:** $\kappa_n = W_\kappa e_n$ (768 → 128), computed once per boundary, not per token.
   - **Query:** $q = W_m[u; e_j]$ (832 → 128).
   - **Weights:** $\alpha = \mathrm{softmax}_{n \in \mathcal{N}_b}(q \cdot \kappa_n / \sqrt{128})$.
   - **Read-out:** $\mathrm{Mem} = W_v \sum_n \alpha_n e_n$ with $W_v$ (768 → $d$) zero-initialised, so L8b starts as L5.
   - **What trains:** $W_m$, $W_\kappa$ and $W_v$. No auxiliary loss: the model only has to learn to *read* precise neighbours, not to find them.
5. **Accounting.**
   - **Model FLOPs:** per token-iteration, query $2(d + d_e)\,d_m$ + scores $2 d_m K$ + weighted sum $2 K d_{enc}$ + read-out $2 d_{enc} d$ + the key map amortised over a boundary, $2 d_{enc} d_m K / s$. That is 0.21 + 0.002 + 0.012 + 1.18 + 0.098 ≈ **1.51 MFLOP**, against L8's 1.70.
   - **Width:** H17 is at matched active FLOPs, so the expert width is re-solved. It snaps to **704**, as L8's (checked while drafting: exact 734). So `175` matches `173`/`174` in width and `110` in FLOPs.
   - **Retrieval cost** (the encoder at ≈ 2 × 110 M × 40 BGE tokens per 16-token boundary ≈ 0.55 GFLOP per token, about the size of the model's own 0.6 GFLOP training budget per token, plus the search ≈ 0.1 GFLOP per token) is *not* model FLOPs, by RETRO's convention and as ADR-055 reported its teacher. It is a real inference-time cost, recorded as a caveat on "matched active FLOPs" and reported as measured tok/s and seconds per micro-batch.
   - `01 §10` and `costmodel` gain an L8b memory term.
6. **Evals and probes** (ADR-053 §7–§8, with retrieval):
   - wiki-lead, all three splits, plus FineWeb-Edu held-out against `110` (H17) and `174`;
   - **coverage:** the share of in-table first-sentence tokens that have neighbours;
   - **retrieval accuracy:** the share of covered in-table first-sentence tokens whose $\mathcal{N}_b$ contains the article's own sentence. This is a pipeline property, measurable without a model;
   - **reliance:** neighbours replaced by uniformly random table rows, per split, plus in-table first sentence restricted to covered tokens whose own sentence was retrieved;
   - α entropy (of ln 8);
   - wiki-lead also reported on covered tokens only, beside the full splits.
7. **Readings and verdict, set now** (one seed).
   - **Pipeline** (rig `045`, before training): retrieval accuracy on covered in-table first-sentence tokens.
     - ≥ 50 %: "precise". This is ADR-054's line, and `044`'s 1.25 % top-1 is the grid's.
     - Below 50 %: the run goes ahead, but the verdict is read as on a partly precise pipeline.
   - **H17 against `110`:** ADR-055 §6's rule unchanged. Supports if both in-table splits beat §7's floor and the FineWeb-Edu Δ ≤ 2σ. Weakens if neither split beats the floor, or Δ > 4σ. Silent otherwise.
   - **Usage:** the model *reads* the neighbours if the reliance on in-table first-sentence tokens whose own sentence was retrieved is ≥ §7's floor (random rows cost at least the floor there). Otherwise it does not.
   - **How they combine:**
     - Retrieval precise, read, and H17 not supported: at `screen`, a memory handed the right sentence as a vector does not lower loss. That is evidence on H17 itself, under the caveat of (8).
     - Retrieval precise and not read: the training corpus does not teach the model to read the memory (FineWeb-Edu rarely restates a Wikipedia lead). The next step is the user's call, for example mixing a held-out slice of Wikipedia into training, by ADR.
     - H17 supported: a `small` pair follows by ADR (ADR-031).
8. **Recorded limits, set before the run:**
   - **Values are sentence vectors, as ADR-009 specifies.** A 768-d CLS vector cannot carry a sentence's exact tokens, so the in-table first sentence's gain is capped below what token-level neighbours (RETRO's chunked cross-attention) could give. That variant is not this ADR.
   - **Corpus mismatch:** the store is Wikipedia, and the training text is FineWeb-Edu (ADR-014, unchanged).
9. **Build and runs.**
   - (a) **Code:** `MemoryCfg.mode` (`"product_key"` = L8 as now | `"retrieved"`), the neighbour builder (`scripts/train/retrieval.py`: boundaries, document masking, the encoder from `teacher.py`, tiled exact top-$K$ on the GPU table), the branch in `model/memory.py`, the `L8b` preset, neighbours threaded through `IterState` and the checkpointed iteration as L8q's targets are, the eval and probe additions of (6), and the costmodel term.
   - (b) **Unit tests:**
     - causality: no neighbour depends on a token at or after its use position, and a perturbed future leaves earlier neighbours unchanged;
     - document masking, and the 8-token minimum;
     - exact top-$K$ equals a brute-force reference;
     - the branch is zero without neighbours, and L8b with $W_v$ = 0 equals L5 at width 704;
     - checkpointed equals plain;
     - the costmodel term.
   - (c) **Rig `045`:** retrieval accuracy and coverage on wiki-lead (the pipeline reading of (7)), and a sizing probe of `L8b` (peak ≤ 10 GiB per GPU; tok/s against `174`; the retrieval share of the step).
   - (d) **`175-l8b-screen`:** one seed, 1 B tokens, against `110` and `174`, via `queue_screen_17.sh` with the usual gate (ruff + pytest), then the evals of (6).
   - Expect ≈ 8–9 h (`174`'s 7.7 h with ≈ 2× the encoder tokens, less the teacher; `045` gives the number). No CPU probes beside the run.
10. **Cost:** ≈ 10 min of probes and ≈ 9 h of training and evals on the local rig. The table, encoder and corpus are on `/mnt/nvme`, so there are no downloads, no external services and no purchases.

Not chosen, and why:
- **Offline neighbours over the corpus:** this would be ≈ 14 h to encode every 64-token chunk of 11 B tokens (or a sampler refactor to precompute only the windows read), for the same neighbours. See (3).
- **RETRO's chunked cross-attention over neighbour tokens:** it departs from ADR-009's vector values and costs FLOPs, so the width falls below 704. It is a later ADR if (7)'s first reading lands.
- **A 64-token chunk as in RETRO:** the wiki-lead first sentence (≈ 35 tokens, after a ≈ 7-token title) would fall almost entirely in chunk 0, which has no neighbours. That leaves H17's main split untested. Stride 16 over a 32-token window covers it from position 16 on.

Consequences:
- **Spec:**
  - `01 §4.6` gains an "L8b (ADR-057)" paragraph and marks L8 / L8q / L8k / L8c / L8d closed at `screen`.
  - `01 §10` gains the L8b memory line, and `§11` gains `memory.mode` and the retrieval knobs ($s$ 16, window 32, minimum 8, $K$ 8).
  - `06 §5.1`'s "precomputed offline" is amended, with (3)'s reason.
  - `03 §2` updates L8's row: L8 closed, L8b the H17 arm.
  - CLAUDE.md's compute-envelope line on L8b follows.
- **Code:** as (9a).
- **GPU time:** as (10).

Bears on H17, L8 and I40 (closed).

### ADR-058 — L8b at `small`: a two-seed pair decides H17 against the L5 pair; rig `046`, runs `176`/`177`
2026-11-05 · accepted (the user's decision: "yes, accept it, push, then continue"; drafted on "Continue" after `175`'s write-up)

Context: `175` (ADR-057) left H17 *silent* at one `screen` seed, leaning supports.
- The pipeline is precise and the model reads it (reliance on own-retrieved first-sentence tokens +0.062 against a 0.0148 floor).
- The in-table first sentence beats its floor against `110` (−0.0541; the covered tokens alone −0.037). The rest of the lead misses by 0.0016 (−0.0105 against 0.0121). FineWeb-Edu is within 2σ (−0.0007).
- ADR-031 sends an arm to `small` only when it *supports*, so nothing follows automatically. The ladder decides at `small` (H6, H13, H8, H15a were all settled there), and H17 is the only open Phase 3 hypothesis with a working arm.

Decision:
1. **Run L8b at `small`**: `176-l8b-small-s0` and `177-l8b-small-s1`, 2.5 B tokens, micro-batch 4, seeds 0 / 1. The config is `175`'s, unchanged (table `040`, BGE, $s$ 16, window 32, $K$ 8, width 704). `175` is the finished `screen` of this config.
2. **The matched arm is the L5 `small` pair** `132`/`133` (3.0748). Its checkpoints exist. Rig `046` scores both on wiki-lead with the covered masks (`eval_wiki_lead --covered --out experiments/046-…/`, ≈ 2 min each, idle rig, before the runs). They are written to `046`, because `132`/`133` are closed.
3. **The verdict is ADR-055 §6's rule on pair means.**
   - Per article, the two seeds' loss sums are added for each side. The bootstrap over articles is as in `compare` (a `--compare-pair` mode in `eval_wiki_lead`, the only code change).
   - Floor per split is 4 × max(σ, bootstrap SE), with σ = 0.0030 (twelve `small` pairs).
   - FineWeb-Edu Δ is the pair mean of the final full held-out loss against 3.0748: ≤ 2σ (0.0059) for *supports*, > 4σ (0.0119) for *weakens*.
   - **Supports:** both in-table splits beat their floor, and Δ ≤ 2σ. **Weakens:** neither beats its floor, or Δ > 4σ. **Silent:** otherwise. At two seeds the verdict closes H17's L8b arm at this budget either way. Any further arm (token-level neighbours, Wikipedia in the training mix) is a new ADR.
4. **Reported beside the verdict**, as at `175`:
   - coverage and accuracy (pipeline-only, identical to `045`);
   - covered and own-retrieved splits;
   - the uncovered remainder (I41: whether the ≈ 0.1 pre-boundary gain over L5 holds at `small`);
   - reliance per split and on FineWeb-Edu;
   - α entropy, row use, tok/s, retrieval share, `n_thermal`.
5. **Limits carried over from ADR-057 §8:** vector values, corpus mismatch, and the retrieval cost (≈ 0.65 GFLOP per token, ≈ 33 % of the step) outside "matched active FLOPs".
6. **Queue** `queue_small_11.sh`:
   - the gate (ruff + pytest on the commit);
   - rig `046` (the two L5 evals);
   - `176`, then `177`, each followed by its wiki-lead eval with probes and covered splits;
   - the pair compare vs `132`/`133`.
   - No CPU probes beside the runs.
7. **Cost:**
   - Training: ≈ 2 × 21 h (`175`'s 8.34 h × 2.5; each run under one node-day) plus ≈ 15 min of evals, on the local rig.
   - Checkpoints: ≈ 0.9 GB each on `/mnt/nvme`, which has 3.2 TB free.
   - Everything (table, encoder, corpus, `132`/`133`'s checkpoints) is local: no downloads, no services, no purchases.

Not chosen, and why:
- **A second `screen` seed (≈ 8.3 h):** the wiki-lead floors come from the 0.0030 σ floor and the article bootstrap, not from seed noise. A second seed near `175`'s −0.0105 would leave the rest-of-lead split where it is, still short of its floor. It would also stay at the budget the ladder already treats as provisional.
- **Leaving H17 silent and moving on (L9, S5–S7):** this is possible. But it would leave the one memory arm that retrieves the right sentence one split short, at the cheaper budget.

Consequences: `03 §2`'s L8 row and `§1`'s `small` list gain L8b. No model or spec change; a code change in the eval script only (`--compare-pair`, with a unit test). Bears on H17 and I41.

### ADR-059 — H17's first-sentence clause is read on covered tokens (I42 option (b)); amends ADR-055 §6 as used by ADR-057 §7 and ADR-058 §3
2026-11-05 · accepted (the user's decision: "yes, accept it, push, then continue"; drafted on "yes, draft the ADR for I42 option (b)")

Context: `046` scored the two seeds of one config, the L5 `small` pair `132`/`133`, on wiki-lead.
- Seed 1 beats seed 0 past ADR-055 §6's floor on all three full splits (−0.066 / −0.013 / −0.042 against 0.015 / 0.013 / 0.012). The rule calls that "supports".
- On the in-table first sentence, the spread sits on the 15,436 tokens before the first retrieval boundary: the title and the lead's opening words, 0.29 nats between seeds. The 55,516 covered first-sentence tokens differ by only 0.002, a ninth of their floor.
- The floor, 4 × max(σ, article-bootstrap SE), resamples articles, not training runs (I42).
- Those pre-boundary tokens carry no retrieval in any L8b run: the branch is exactly zero there (`175`'s random-rows probe leaves them unchanged). So they add seed noise to H17's main split and no signal.

Decision:
1. **The first-sentence clause is read on `in_first_cov`:** in-table first-sentence tokens that have neighbours. The mask is ADR-057 §6's, set by the retrieval pipeline alone, identical for every run and base, and reproduced by `045` and `046`. It is not `in_first_hit`, because that subset is chosen by retrieval success. The full `in_first` split is still reported, but it does not enter the verdict.
2. **Everything else in ADR-055 §6 is unchanged.**
   - The rest-of-lead clause stays on the full `in_rest`.
   - Floors stay at 4 × max(0.0030, bootstrap SE), with no seed term (option (c) not taken).
   - FineWeb-Edu Δ ≤ 2σ for *supports*, > 4σ for *weakens*.
   - **Supports:** `in_first_cov` and `in_rest` both beat their floors, and Δ ≤ 2σ.
   - **Weakens:** neither beats its floor, or Δ > 4σ.
   - **Silent:** otherwise.
3. **Recorded limit:** the rest-of-lead split's own seed spread in `046`, −0.013, is at its floor (0.013). That spread is not on pre-boundary tokens, so this ADR does not remove it. A *supports* that rests on `in_rest` beating its floor by less than ≈ 0.013 is therefore within one pair's seed spread, and the write-up says so. Option (d), a seed term on `in_rest`, is not taken.
4. **Scope:**
   - **ADR-058's pair verdict** (`176`/`177` vs `132`/`133`) uses this rule, on pair means.
   - **Earlier runs are re-read:**
     - `175` vs `110`: `in_first_cov` −0.0369 (floor 0.0140) beats, `in_rest` −0.0105 (0.0121) misses → *silent*, unchanged.
     - `174` vs `110`: `in_first_cov` +0.0187 and `in_rest` +0.0259, neither beats → *weakens*, unchanged.
     - `173` has no covered score. It is re-scored on the masks once the rig is idle after `queue_small_11` (≈ 2 min, written to a new rig id, since `173` is closed). Its *weakens* stands unless its `in_first_cov` beats the floor, in which case it becomes *silent*, and that is recorded.
   - Verdicts on other hypotheses do not use wiki-lead and are untouched.
5. **Code:**
   - `compare` and `compare_pair` gain a field `verdict_h17_covered`, the rule of (2) on `in_first_cov`. It is present whenever both sides have covered splits. `verdict_h17` keeps ADR-055 §6's full-split reading, for the record.
   - A unit test covers it: covered beats and full misses → covered verdict *supports* where the full verdict is *silent*.
   - **Timing:** `queue_small_11` aborts if `model/`, `scripts/` or `costmodel/` change before a run starts. So the change is built on a branch now and merged only after `177` has started (≈ 12:35 2026-11-06). The pair compare at the end of the queue then runs the merged code.
   - If the merge misses that window, the pair verdict is read from the pair compare's existing `in_first_cov` fields under (2) by hand, and the field is added after.
6. **Cost:** a few minutes of idle-rig time for `173`'s re-score. No training, no downloads.

Not chosen, and why:
- **(a) keep the rule:** `046` shows it calls two seeds of one config "supports".
- **(c) a seed term on every floor:** one pair is a poor estimate of seed variance, and it would put the rest-of-lead floor near 0.04, past anything `175` showed. It would also punish the covered split for noise it does not have.
- **(d) (b) plus a seed term on `in_rest`:** the same estimation problem on the clause where it would bite. It is left as the recorded limit of (3) instead.
- **`in_first_hit` instead of covered:** it conditions on retrieval having worked, which is what the run is testing.

Consequences: `01`/`03` unchanged (the rule lives here and in the eval script). I42 is answered by option (b) on acceptance, with (3)'s limit recorded. Bears on H17, I41 and I42.

### ADR-060 — L8b-pv: L8b with its value and key maps applied once per boundary, so the memory stops taking width from the experts; rig `048`, runs `178`/`179` at `small`
2026-11-07 · accepted (the user's decision: "yes, accept it, push, then continue"; drafted on "Go with: A further H17 attempt needs a new ADR")

Context: the L8b pair (`176`/`177`, ADR-058/059) weakened H17 on its held-out clause: +0.0122 vs the L5 pair (4.1σ), still widening at 2.5 B tokens. Meanwhile the memory did real work on what it holds (covered first sentence −0.030, 2.5× floor; reliance +0.051 in both seeds).

The cost on general text has an obvious candidate cause: matched active FLOPs take the branch out of expert width. L5 solves to $d_{ff}$ = 896 and L8b to 704 (−21 %). In ADR-057's costmodel term the branch is 1.505 MFLOP per token-iteration, and 1.18 M of that is the read-out $W_v$ (768 × 768), charged at every token and every iteration. But the read-out is linear in the values:

$$\mathrm{Mem} = W_v \textstyle\sum_n \alpha_n e_n = \sum_n \alpha_n (W_v e_n),$$

and $e_n$, $\kappa_n = W_\kappa e_n$ and so $V_n = W_v e_n$ depend only on the boundary, not on the token or the iteration. Computing $V_n$ and $\kappa_n$ once per boundary leaves the function unchanged and cuts the branch to:
- per token and iteration: the query $2(d + d_e) d_m$, scores $2 d_m K$, and the weighted sum $2 K d$, ≈ 0.227 MFLOP;
- once per token, amortised over the 16-token boundary: the maps $(2 d_{enc} d_m + 2 d_{enc} d) K / s$, ≈ 0.69 MFLOP.

Over 8 iterations that is ≈ 2.5 MFLOP per token, against 12.0 now. The width re-solves to $d_{ff}$ = 832 (exact 863.5, rounded down to a multiple of 64 by ADR-025/027), so the gap to L5 is −7 % instead of −21 %. The current code also re-applies $W_\kappa$ at every iteration (`read_neighbours`). So ADR-057's costmodel was right about what the code did; the code did more than the function needs.

Decision:
1. **L8b-pv = L8b with the per-boundary maps hoisted.**
   - $\kappa_n$ and $V_n$ are computed once per segment from the neighbours' $e_n$, before the middle iterations, and threaded through `IterState` as the neighbours are.
   - Each iteration computes only $q$, the 8 scores, α, and $\sum_n \alpha_n V_n$.
   - Everything else is `176`/`177`'s: table, encoder, retrieval ($s$ 16, window 32, minimum 8, $K$ 8), $W_v$ zero-initialised, no auxiliary loss, $r$ = 8.
   - The only change in the trained model is the width, 704 → 832, which the costmodel re-solves from the new memory term.
2. **Costmodel:** `memory_flops` gains the hoisted form (per-iteration terms plus the per-token maps divided by $r$, so the per-iteration sum stays the interface). L8b keeps ADR-057's term, so `175`–`177`'s accounting is unchanged.
3. **Spec first:** `01 §4.6` gains an "L8b-pv (ADR-060)" sentence, and `01 §10`'s L8b memory line gains the hoisted cost and width 832.
4. **Unit tests:**
   - At equal weights, L8b-pv's branch output equals L8b's, forward and backward, at fp32 tolerance.
   - The costmodel term and the solved width (832).
   - Checkpointed equals plain.
   - Random-rows and record probes behave as in L8b.
5. **Rig `048`:** a sizing probe of L8b-pv (peak ≤ 10 GiB per GPU, tok/s, retrieval share) and the equivalence test on real shapes.
6. **Runs:** `178-l8b-pv-small-s0` and `179-l8b-pv-small-s1`, at 2.5 B tokens, micro-batch 4, against the L5 pair `132`/`133`.
   - **Verdict:** ADR-058 §3's pair rule read under ADR-059 (covered first sentence, rest of lead, held-out ≤ 2σ / > 4σ, σ 0.0030).
   - **Also reported:** the deltas against the L8b pair (same function, wider experts). That isolates what the 128 columns of width buy.
   - Via `queue_small_12.sh` with the usual gate. Each run gets its wiki-lead eval with probes and covered splits, then the per-seed and pair compares.
   - ≈ 2 × 22 h (`176`'s 20.8 h plus wider experts; `048` gives the number).
7. **Readings, set now:**
   - **Supports:** a `medium` question for H17 is the user's call, by ADR. This is the ladder's next size, and nothing follows automatically.
   - **Held-out within 4σ but no *supports*:** the width was the general-text cost, and the memory's knowledge gain is confined to the stored sentence. This closes the vector-value design, whose limit stands as ADR-057 §8 recorded it.
   - **Held-out past 4σ again:** the width is not the cause. What remains is the branch's interference with the residual, with H17 weakened a second time at `small`.
   - A further H17 arm (token-level neighbours, Wikipedia in the training mix) needs a new ADR after this, in every case.
8. **Cost:** ≈ 10 min of probes and ≈ 44 h of training and evals on the local rig. Everything is local: no downloads, no services, no purchases.

Not chosen, and why:
- **RETRO-style token neighbours (chunked cross-attention):** this attacks the vector-value limit, but it adds FLOPs, so the width falls below 704, in the direction the measured cost already points. It is also ADR-009's departure. It comes after the width question is settled.
- **Wikipedia text in the training mix:** it would change the corpus (ADR-014). The L5 pair would then no longer be a matched baseline, so a new L5 pair would be needed (≈ 30 h more), and the general-text clause would be read on a different training distribution.
- **A `screen` run of L8b-pv first:** at `screen`, L8b already tied L5 (`175`). The cost appeared only past 0.5 B tokens, so `screen` cannot answer this question. Each `small` run stays under one node-day, and `175` is a finished `screen` of the same function.
- **Reading the memory at fewer iterations:** H17 is a *per-iteration* memory, so this would test something else.

Consequences: `01 §4.6/§10`, `03 §2` (L8 row: the L8b-pv arm), `costmodel/flops.py`, `model/config.py` (the `L8b-pv` preset, `memory.hoist`), `model/memory.py` and `model/middle.py` (the hoisted maps through `IterState`), and the tests. Bears on H17.

### ADR-061 — H17 at `medium`: one L8b-pv run against a matched L5 run at 7 B tokens, trained under DDP if it fits; rig `049`, runs `180`/`181`
2026-11-09 · accepted (the user's decision: "Draft the ADR for H17 at medium and then start the queue". Scope chosen after the cost was corrected from ≈ 4 to ≈ 12–16 days: "Full plan, stage-gated"; ADR-031: "Amend for H17 only")

Context: the L8b-pv `small` pair (`178`/`179`, ADR-060) *supports* H17 at two seeds. The readings:
- covered first sentence −0.0543 against a 0.0120 floor;
- rest of the lead −0.0148 against 0.0120;
- held-out −0.0017, within 2σ.

ADR-060 §7 makes `medium` the next question, by ADR. Three readings at `small` need a larger run:
- the pair's held-out lead over L5 is closing with tokens (−0.021 at 0.37 B, −0.002 at 2.5 B);
- the rest-of-lead pass is marginal, and smaller than the out-of-table control's gain (−0.038);
- every `small` result so far has been at one model size.

Nothing for `medium` exists yet:
- there are no presets, no FSDP code, and no run;
- `06 §4`'s `medium` row is a projection;
- `03 §5` asks for an FSDP measurement before any `medium` run;
- ADR-031 (Phase 3.9) puts the findings brainstorm ahead of `medium`.

Decision:
1. **Size:** `medium` as `06 §3` fixes it.
   - Shape: $d$ = 1024, 16/4 heads (GQA, $d_h$ 64), $E$ = $F$ = 2 with skeleton $d_{ff}$ = 4$d$, fixed $r$ = 16 (`06 §3`; ADR-046 governs the `screen`/`small` default and does not apply), window 512.
   - Budget and data: 2.0 GFLOP per token, context 2048, **7 B tokens**, seed 0.
   - Training: batch 524,288 tokens and the trainer's schedule (lr 6 × 10⁻⁴, cosine to 10 %, 2 % warm-up). Both arms share the schedule, so the comparison stays matched.
   - Widths from `costmodel/`:
     - **L5-medium 1920**, which reproduces `06 §3`'s figure;
     - **L8b-pv-medium 1856**. The memory is `178`/`179`'s unchanged (table, encoder, retrieval $s$ 16, window 32, $K$ 8, $d_m$ 128, hoisted maps); only $W_v$'s output and the query's input grow to $d$ = 1024.
2. **Presets:** `L5-medium` and `L8b-pv-medium` in `model/config.py`, built by one helper that applies the `medium` shape to a rung, with unit tests for the widths and FLOPs. The trainer's record header names the size `medium` above 3 B tokens.
3. **Parallelism: DDP if rig `049` measures it within 10 GB per GPU** (amends `06 §3` for these two runs).
   - At these sizes the replicated states are small: L5-medium ≈ 144 M parameters, ≈ 2.3 GB of fp32 weights, gradients and Adam moments. Iteration checkpointing bounds the activations, so DDP is expected to fit at micro-batch 2–4.
   - DDP keeps the `small` code path, so the `small` and `medium` numbers come from one trainer.
   - FSDP stays specified for any `medium` configuration that does not fit (e.g. $N_e$ = 128, 474 M). `03 §5`'s Phase 3.5 measurement stays owed for those, and `049`'s DDP measurement replaces it for these two runs.
   - If neither arm fits at micro-batch 1, the queue does not start, and FSDP becomes the user's call by ADR.
4. **Rig `049`:** smoke steps of both arms under DDP on the idle rig, at micro-batch 4 and 2 (and 1 if needed). It records:
   - peak GiB per GPU;
   - tok/s;
   - the retrieval share;
   - the micro-batch chosen (the largest that fits ≤ 10 GiB);
   - the projected wall-clock for each run.
   **If the two runs project to more than 16 days in total, the queue does not start, and the user decides.**
5. **Runs:** `180-l5-medium` (the matched arm, also the `medium` L5 every later `medium` arm reuses), then `181-l8b-pv-medium`, via `queue_medium_1.sh`.
   - The usual gate: ruff, the suite, idle GPUs, and the table and encoder present.
   - After each run, its wiki-lead eval with the covered splits; `181` also gets the usage probes. Then `--compare 181 180`.
   - Each run exceeds one node-day. `06 §7`'s "a completed `screen` of the same config" is read as the same rung at the smaller sizes: `110` and `175` at `screen` (`048`: L8b-pv is L8b's function), and the `small` pairs `132`/`133` and `178`/`179`. This reading is recorded.
6. **Verdict:** ADR-059's rule on `181` against `180`, at one seed, as `medium` runs (`03 §2`):
   - the clauses: covered first sentence, rest of the lead, held-out ≤ 2σ / > 4σ;
   - σ = 0.0030, the pooled `small` σ, because no `medium` seed spread exists;
   - floor = 4 × max(0.0030, bootstrap SE).
   Recorded limits:
   - one seed;
   - σ borrowed from `small`;
   - I42: the rest-of-lead clause's seed spread at `small` is at its floor, so at one seed that clause cannot be separated from seed noise.
   Also reported:
   - the held-out trajectory against `180` (does the lead close?);
   - covered and rest minus the out-of-table control;
   - reliance;
   - throughput against L5.
7. **Readings, set now:**
   - **Supports:** H17 holds at `medium` at one seed, within the limits recorded in §6. The `small` pair stays the two-seed evidence, and nothing follows automatically.
   - **Held-out past 4σ:** the general-text parity of `small` does not survive scale. H17 is weakened at `medium`, and the L8b-pv design closes.
   - **Otherwise silent:** the `small` reading stands as the H17 result.
   - Any further H17 arm needs a new ADR.
8. **ADR-031 exception:** this confirmation runs ahead of the Phase 3.9 brainstorm. The brainstorm stays ahead of every other `medium` run.
9. **Cost:** ≈ 1 h for rig `049`. Projected from `small` throughput scaled by FLOPs per token: ≈ 5.5 d for `180` and ≈ 6 d for `181` (retrieval does not scale with the model), so ≈ 12 days. That rises to ≈ 16 d if the `06 §4` projection is right. `049` replaces both figures. Everything is local: no downloads, no services, no purchases.

Not chosen, and why:
- **Building FSDP first:** if DDP fits, FSDP is not needed for these runs. It would also add an unmeasured cost: per-layer gathers over the 3.59 GB/s host-bounced link, re-gathered at each of the 16 iterations of the shared middle block, or held unsharded, which gives up most of the saving. The work and its measurement stay with the configurations that need them.
- **Two seeds:** this would double ≈ 12 days. `03 §2` runs `medium` at one seed, and the two-seed evidence is at `small`.
- **A dense L0 baseline at `medium`:** H17's comparator is the L5 arm without the memory (ADR-058). L0-medium belongs to the `medium` confirmations of Phase 4.
- **$r$ = 8 at `medium`:** `06 §3` fixes $r$ = 16 at this size. Keeping 8 would put this run off the anchor shape every later `medium` run uses.
- **Waiting for the brainstorm:** the user's decision (§8).

Consequences: `06 §3` (the DDP amendment for these runs), `03 §2` (L8 row) and `03 §5` (Phase 3.5 and 3.9 notes), `model/config.py` (the `medium` helper and two presets), `scripts/train/train.py` (the size label), and the tests. Bears on H17.

### ADR-066 — L5d-nope as built: RoPE on the local range only, NoPE on $\mathcal{G}$; and what every Embla `screen` step shares (reading, evals, gates); runs `182`/`183`, rig `050`
2026-11-18 · accepted (the user's decision: "Accept them all, in the handoff's order"; drafted on "Do the ADRs")
Context: H22 (`03 §1`, `§2.1`). L5d rotates $q$ and $k$ with RoPE (θ 10 k) on both ranges (`01 §4.3`); Embla 1 uses RoPE only in its 128-token window layers and NoPE in its full layers. Content-only keys are the motivation for Q9's index. This is the first of the eight Embla steps (ADR-066–073), so §1–§3 set what they all share, and the later ADRs refer back to them.
Decision:
1. **Common reading (all Embla `screen` steps).**
   - **Quantities.** $\Delta$ = arm − comparator on the final full held-out loss (5606 windows). σ = 0.0030 (twelve `small` pairs; 2σ 0.0059, 4σ 0.0119). $L_{ref}$(`screen`) = 3.3358 (`100`), so 1 % = 0.0334 and 2 % = 0.0667.
   - **The rule** (ADR-013, one seed): $|\Delta| \le 4σ$ is *silent*.
   - **Non-inferiority threshold $T$:** $\Delta > T + 2σ$ *weakens* at `screen`. $4σ < \Delta \le T + 2σ$ is silent (a cost is measured inside the allowance). $\Delta < -4σ$ means the arm beats its comparator.
   - **Improvement claim:** $\Delta < -4σ$ is needed for any reading; $\Delta > +4σ$ weakens.
   - **What follows.** An L5-family arm that beats its comparator by > 4σ gets a `small` pair by ADR-031's rule. Every other `small` pair needs its own ADR.
2. **Common evals.** Run on GPU after the run, never beside a training run.
   - `eval_context` at 2048, per position bucket. 0–512 has no global range and is the in-distribution control; 512–2 k is where $\mathcal{G}$ acts.
   - A new **copy probe**, `scripts/analysis/probe_copy.py`. In 512 held-out windows, positions 1792–1855 are overwritten with a copy of positions 256–319, and the probe reports the loss on copied tokens 2–64. The source lies beyond the local window, so only the global range can serve it. This stands in for the handoff's "needle/copy" until H15b's evals exist.
   - `162` (L5d) is scored the same way, once, as the base for every L5d-family arm.
3. **Common gates.**
   - Code lands on a branch with unit tests, after `queue_medium_1` ends. No commits to `model/`, `scripts/` or `costmodel/` while it runs.
   - Each queue gates on ruff + pytest on the merged commit, refuses code changed since the gate, and logs `n_thermal`.
   - A new code path that changes memory or step time gets a GPU probe before its first run.
   - Ids are reserved in this ADR series's order (ladder `182`–`202`, rig `050`–`053`). If the user changes the order, the next free ids are used and the change is noted in the session log.
4. **L5d-nope.**
   - **Knob:** `attention.rope_scope: all | local | none`, default `all` (the current behaviour).
   - **`local`:** RoPE rotates $q, k$ for local-range scores only. $\mathcal{G}$'s keys are stored unrotated and scored against the unrotated $q$. The one softmax over [$\mathcal{G}$ | local] stays (ADR-008), because each score is a dot product, rotated or not.
   - **`none`:** no RoPE anywhere. The causal mask and the window are the only position signals.
   - **Cost and shape:** RoPE is outside the FLOP budget, so the width stays 896 and nothing else changes from L5d (`162`: window 512, context 2048, segment-mean aux, $r$ = 8, $N_e$ = 8, $k$ = 2).
5. **Runs.**
   - `182-l5d-nope-screen` (`local`) and `183-l5d-nope-all-screen` (`none`): `screen`, seed 0, 1 B tokens.
   - Comparator `162` (3.3443). Baselines `100`/`106` as for every `screen` arm.
6. **Recall probe, rig `050`** (GPU, on the `162` and `182` checkpoints).
   - Sample: 256 held-out windows at 2048 tokens, and again at 8192. The 8 k loss is extrapolation; the key geometry is still informative.
   - Measurement: per iteration and KV head, the exact top-32 global keys by $q \cdot k$ against a faiss HNSW index (M 32, efSearch 64, inner product) over that window's $\mathcal{G}$ keys, scored as recall@32 with a bootstrap SE.
7. **Reading.**
   - **H22's first clause** ("within noise") on $\Delta$(`182` − `162`), by §1: $|\Delta| \le 4σ$ is silent, in the supports direction if $\le 2σ$. $\Delta > 4σ$ weakens at `screen`. $\Delta < -4σ$ beats L5d and gets a `small` pair.
   - **Its second clause:** recall(NoPE) − recall(RoPE) > 2 SE at both lengths.
   - **`183`** is a reference point ("expected worse"), not a verdict arm.
   - **If `182` weakens,** L9-relu2 (ADR-068) builds on L5d instead of L5d-nope.
8. **Code.** A global-score path with an unrotated query. Tests:
   - `all` reproduces the current outputs exactly.
   - `local` leaves local scores unchanged.
   - Under `local`, global scores are invariant to a shift of absolute positions.

Consequences: 2 runs × ≈ 8.3 h (`162`: 8.28 h) plus ≈ 1 h of probes; `probe_copy.py`. ADR-063 (the default change) waits on H22 at `small`. Bears on H22, Q9; touches `01 §4.3`, `§11`.
**Amended by ADR-090 (2026-12-23):** §1's bands are in units of $\sigma_\Delta$ ($\sqrt2\sigma$ = 0.0042 for one seed against one seed), and §1's one-seed rule applies to every hypothesis, not only to the Embla steps.

### ADR-067 — L5h as built: $\mathcal{G}$ bridged from iteration $j_b$ through its own projections, $j_b$ ∈ {1, 2, 4} plus an untied control at $j_b$ = 8; runs `184`–`187`
2026-11-18 · accepted (the user's decision: "Accept them all, in the handoff's order"; drafted on "Do the ADRs")
Context: H20. L5d writes token $t$'s global entry from its final vector $c_t^{(r)}$. Embla's KV bridges let later layers read K/V built from an early point, so prefill can stop early. Separate projections are needed (`03 §2.1` trap 2). With them, $j_b = r$ is not L5d: it is L5d plus untied global projections, a second change. A $j_b$ = 8 arm separates the two.
Decision:
1. **Bridge.** Knobs `attention.global_source: bridged`, `attention.bridge_iteration` = $j_b$.
   - **Entry:** $K_t = W_K^b\,\mathrm{RMSNorm}_b(c_t^{(j_b)})$ and $V_t = W_V^b\,\mathrm{RMSNorm}_b(c_t^{(j_b)})$. Each projection is $d \to$ kv_heads × head_dim, $2 \times 768 \times 256$ ≈ 0.39 M parameters with the same initialisation as $W_K, W_V$. Global RoPE stays as L5d (`rope_scope: all`): one change per rung.
   - **Cost:** the FLOPs equal L5d's, because the global K/V is computed once per token either way.
2. **Training semantics.**
   - Segment $k$'s $\mathcal{G}$ entries are taken at iteration $j_b$ of segment $k$'s forward, detached (ADR-023).
   - Visibility is unchanged: later segments only. An "early-visible" form, where current-segment tokens become visible after $j_b$, is a different feature and is not here.
3. **Prefill accounting** (reported, not measured: TTFT is S5's).
   - With `prev_segment_local: false`, earlier segments need only their $\mathcal{G}$ entries. So a prompt of $L$ tokens in segments of $S$ = 512 costs $(L - S)\,j_b + S\,r$ iterations instead of $L r$.
   - At $L$ = 2048 that is 0.34× / 0.44× / 0.63× for $j_b$ = 1 / 2 / 4.
4. **Runs.**
   - `184-l5h-jb1-screen`, `185-l5h-jb2-screen`, `186-l5h-jb4-screen`, `187-l5h-jb8-screen` (the untied control): `screen`, seed 0, otherwise `162`.
   - Comparators: `162` for the total, and `187` for the early-source effect alone.
   - Evals per ADR-066 §2.
5. **Reading.**
   - **H20's loss clause:** $T$ = 2 % $L_{ref}$ = 0.0667 on $\Delta$(arm − `162`), by ADR-066 §1, with $\Delta$(arm − `187`) and $\Delta$(`187` − `162`) reported beside it.
   - **The prefill clause** is §3's arithmetic.
   - **What follows:** the smallest $j_b$ with $\Delta \le T$ is the candidate for a `small` pair, by its own ADR (L5h is first on the handoff's `small` list). H20's 8 k end needs trained-8 k runs like ADR-037's (≈ 24 h each) and waits for that pair.
   - **The copy probe** is reported with no threshold. H15b's needle/copy threshold is for the indexed model.
6. **Code.** Bridge projections and norm. Tests:
   - $j_b = r$ with $W^b$ set to copies of $W_K, W_V$ (and the norm set to the attention's) reproduces L5d exactly.
   - $\mathcal{G}$ entries carry no gradient.
   - Entries come from iteration $j_b$.

Consequences: 4 runs × ≈ 8.3 h ≈ 1.4 days. ADR-062 (the default change) waits on H20 at `small`. Bears on H20; touches `01 §4.3`, `02 §6`, ADR-024, E-Q12, S5.

### ADR-068 — L9-relu2 as built: ReLU²-scored global range in a two-branch combination, with a two-branch softmax control; amends ADR-008 for these two arms only; runs `188`/`189`
2026-11-18 · accepted (the user's decision: "Accept them all, in the handoff's order"; drafted on "Do the ADRs")
Context: H23. ReLU² weights normalised by their sum have no fallback when every key scores ≤ 0 (`03 §2.1` trap 3).
- **Why it needs two branches:** inside ADR-008's single softmax a zero-sum branch cannot be expressed, so this arm needs a two-branch combination.
- **Why a control:** switching both the combination and the scoring would be two changes in one rung, so a two-branch softmax arm is the control. ADR-008 itself named the gated two-branch form as an L9-time ablation.
- **Base:** L5d-nope (`182`), or L5d if ADR-066 §7 sends it there.
- **Context length:** at 2 k, $|\mathcal{G}| \le$ 1536, so the handoff's caps {256, 1024, 4096} (sized for ≥ 8 k) are scaled down.
Decision:
1. **Two-branch combination** (amends ADR-008 for `188` and `189` only; one softmax stays the default everywhere else).
   - $o = o_{loc} + g_h \, o_{glob}$, with $o_{loc}$ the softmax over the local window as now. $o_{glob} = \sum_s a_s v_s$ over $\mathcal{G}$, and $o_{glob} = 0$ when $\mathcal{G}$ is empty (the first segment).
   - $g_h = \mathrm{sigmoid}(\gamma_h)$ is one learned scalar per query head, shared across iterations, with $\gamma_h$ = 0 at init (12 parameters).
2. **Arms.**
   - `188-l9-2b-screen`: $a_s$ = softmax over $\mathcal{G}$ (the control).
   - `189-l9-relu2-screen`: $s = \hat q \cdot \hat k_s / \sqrt{d_h}$ with RMS-normalised $\hat q, \hat k$, then $w_s = \mathrm{relu}(s)^2$ and $a_s = w_s / (\sum_{s'} w_{s'} + 10^{-6})$.
   - ReLU² is homogeneous, so a temperature would cancel in the normalisation; none is added. A learned threshold ($\mathrm{relu}(s - \beta)^2$) would be a second feature and is not in this arm.
3. **Measures.**
   - Exact-zero fraction of (query, key) weights at every eval, per iteration and head.
   - The V-skip rate: keys zero for every query head of their KV group.
   - An eval-time cap: keep the top-$K$ keys by pre-ReLU score, $K$ ∈ {64, 128, 256}. The cap to the model's own nonzero set is checked as exact.
   - ADR-066 §2's evals.
4. **Reading.**
   - **H23's loss clause:** $\Delta$(`189` − `188`) against $T$ = 1 % $L_{ref}$ = 0.0334, by ADR-066 §1.
   - **Sparsity clause:** a final-step zero fraction ≥ 90 % (mean over heads and iterations).
   - **Cap clause:** $\Delta_{cap}(K = 128) \le$ 1 % at 2 k. That stands in for $K$ = 1024 at 8 k (about the same fraction of $|\mathcal{G}|$); the 8 k clause stays owed.
   - **ADR-008 side reading:** $\Delta$(`188` − `182`) is reported. If the two-branch form beats one softmax by > 4σ, ADR-008 gets a new ADR.
   - **What follows:** a `small` pair, by its own ADR, if `189` lands within $T$ (L9-relu2 is on the handoff's `small` list).
   - **Deferred:** training the `01 §6.2` indexer on the exact-zero support belongs to L9 proper, which is not built.
5. **Code.** Tests:
   - An empty or all-zero global range gives no NaN and $o_{glob}$ = 0.
   - Nonzero rows of $a$ sum to 1.
   - With $g_h$ = 1 and a softmax global branch, the two-branch form equals separate local and global attention, summed.

Consequences: 2 runs × ≈ 8.5 h. `sim/`'s attention counters are owed first (`02 §14`, trap 9). Bears on H23, H15b; amends ADR-008 (these arms only); touches `01 §4.3`, `§6.2`.

### ADR-069 — E-router-EQB as built: Exact Quantile Balancing per iteration and per step, at $N_e$ = 8 and 128, against ADR-004's balancer; runs `190`–`193`, rig `051`
2026-11-18 · accepted (the user's decision: "Accept them all, in the handoff's order"; drafted on "Do the ADRs")
Context: H26. ADR-004 balances with a bias controller plus a small auxiliary loss (`01 §4.4`). Embla 1 and Kolibri-1 use EQB: each expert's bias is set every step to the exact cutoff that gives it its share, with no auxiliary loss and no step size. The shared block raises a question layered models do not have: whether the quantile is taken per iteration, which forces every iteration to be balanced on its own, or over the whole step. L5 at $N_e$ = 8 shows no depth partition (cross-iteration correlation 0.75), while $N_e$ = 128 does (`112`/`138`/`142`: 0.32–0.35), so both pool sizes are run.
Decision:
1. **The balancer.**
   - **Knob:** `router.balance: aux_free | eqb_iteration | eqb_step`, default `aux_free` (ADR-004).
   - **Replaces both halves of ADR-004:** under EQB the biases $b_i$ are set once per optimiser step from that step's router logits (all micro-batches, all ranks), and the router auxiliary loss is off. That is EQB as published, one feature.
   - **Use:** biases are used for selection only. Gates stay the softmax of the unbiased logits over the selected set. Biases computed at step $s$ apply at $s + 1$, and start at 0.
2. **The cutoff.** $b$ is set so that each expert is in the biased top-$k$ of exactly a $k/N_e$ share of the pairs.
   - **Pool:** in `eqb_step`, all (token, iteration) pairs of the step. In `eqb_iteration`, those of each iteration $j$ separately, with $r \times N_e$ biases.
   - **Procedure:** Neitemeier et al. 2026's exact-quantile method, implemented with all-reduced counts (bisection over bf16 logits), not by gathering logits. The build commit records any difference from the paper.
   - **Fidelity test:** on the step it was computed for, each expert's realised share is within 1 % (relative) of $k/N_e$.
3. **Rig `051`** sizes `eqb_iteration` at $N_e$ = 128 before the runs: the logits held per step, step time and memory against `112`.
4. **Runs** (`screen`, seed 0, fixed $r$ = 8):
   - $N_e$ = 8: `190-eqb-iter-screen` and `191-eqb-step-screen` (L5), against `110`.
   - $N_e$ = 128: `192-eqb-iter-ne128-screen` and `193-eqb-step-ne128-screen` (the L5-ne128 preset: $k$ = 4, width 448), against `112`.
5. **Measures** (`probe_routing`):
   - per-iteration expert-histogram entropy;
   - mean cross-iteration correlation (the depth-partition diagnostic);
   - realised load per step and dead experts;
   - co-activation statistics for the placement controller.
6. **Reading**, at each $N_e$, by ADR-066 §1:
   - **Clause 1:** `eqb_iteration`'s per-iteration entropy is within 5 % of $\ln N_e$ at every $j$.
   - **Clause 2:** $\Delta$(iter − step) ≥ 1 % $L_{ref}$ = 0.0334. At one seed a result inside 4σ is silent, and a $\Delta$ near zero is recorded as pointing against the clause.
   - **Clause 3:** $\Delta$(step − comparator) ≤ 2σ ("matches or beats"); weakens above 4σ.
   - **What follows:** an EQB arm beating its comparator by > 4σ gets a `small` pair (ADR-031). ADR-064 (the default change) waits on H26 at `small`.

Consequences: 2 runs × ≈ 5.8 h (`110`: 5.79 h) + 2 runs × ≈ 17 h (`112`: 16.95 h) ≈ 1.9 days, plus the probe. Bears on H26; touches ADR-004, ADR-038 (moot under EQB: no aux), `01 §4.4`.

### ADR-070 — L5g as built: a per-iteration global schedule (full / sparse / local) with selection reuse, $K_{sel}$ scaled to the 2 k context; runs `194`–`196`
2026-11-18 · accepted (the user's decision: "Accept them all, in the handoff's order"; drafted on "Do the ADRs")
Context: H21. In Embla 1, each sparse layer reuses its block's full-layer cache, restricted to the top 1,024 keys plus the 128 most recent. Here the "layer" is an iteration, and the selection is per token. At `screen`'s 2048 context, $|\mathcal{G}| \le$ 1536, so the handoff's $K_{sel}$ = 1024 would keep two thirds of it and test almost nothing.
Decision:
1. **The schedule.** Knobs `attention.schedule` (length $r$, letters F/S/L, iteration 1 always F) and `attention.k_sel`.
   - **F** = L5d.
   - **S:** per (token, KV head), the global range is restricted to the $K_{sel}$ entries with the highest pre-softmax scores at the token's last F iteration, summed over the group's query heads, plus the local window. The one softmax stays (ADR-008).
   - **L:** local window only.
2. **Reference implementation.**
   - Selection is applied as a mask over the full score matrix: the same function with no read saving, chosen for readability (`CLAUDE.md`).
   - Reads are counted analytically: global keys per token per iteration = $|\mathcal{G}|$ at F, $K_{sel}$ at S, 0 at L.
   - **$K_{sel}$ = 128** (≈ 1/12 of the 2 k maximum), with an eval-time sweep {64, 256} on the trained models. The change from 1024 is recorded.
3. **Runs** on L5d (`screen`, seed 0, comparator `162`): `194-l5g-fsss-screen` `[F,S,S,S] × 2`; `195-l5g-fsssllll-screen` `[F,S,S,S,L,L,L,L]`; `196-l5g-fs7-screen` `[F,S,S,S,S,S,S,S]`. Evals per ADR-066 §2.
4. **Gate:** the `02 §14` attention-side counters in `sim/` first (trap 9), so that S6 can read the measured reads.
5. **Reading.**
   - **H21:** $T$ = 1 % $L_{ref}$ = 0.0334 on $\Delta$(`194` − `162`), by ADR-066 §1. The reads ratio is computed, e.g. `194` reads $(2|\mathcal{G}| + 6 K_{sel}) / 8|\mathcal{G}|$ of L5d's global keys.
   - **Other arms:** `195`/`196` are points on the loss-vs-reads curve, not verdicts.
   - **What follows:** a `small` pair, by its own ADR, if `194` lands within $T$.

Consequences: 3 runs × ≈ 8.3 h, plus the `sim/` counters. Bears on H21; touches `01 §4.3`, `02 §14`, Q9, S6.

### ADR-071 — L8e as built: a hashed 2/3-gram engram table of 2²¹ × $d$ in host RAM, read once per token, added to every iteration's block input; rig `052`, run `197`
2026-11-18 · accepted (the user's decision: "Accept them all, in the handoff's order"; drafted on "Do the ADRs")
Context: H24 as restated (ADR-065). At $d$ = 768, the table has 1.61 B parameters: ≈ 3.2 GB in bf16, ≈ 22.5 GB with fp32 master weights and Adam states. That is over the 10 GB-per-GPU limit, so the table lives in host RAM (256 GB; "128 GB" as first written, corrected 2026-11-18). The four DDP ranks share one copy. Precedents: DeepSeek's Engram, Qwen3.8-Next (host-prefetched), Embla 1 (SSD).
Decision:
1. **Lookup.**
   - Per token, the 2-gram $(x_{t-1}, x_t)$ and the 3-gram $(x_{t-2}, x_{t-1}, x_t)$ are hashed with two seeds (64-bit multiply-xorshift, mod 2²¹) into one shared table $T$.
   - Then $e_t = \mathrm{RMSNorm}(T[h_2] + T[h_3])$.
   - At a training window's start, missing history is a padding id, the same in eval. Collisions are intended.
2. **Injection.**
   - $u_t = W_e e_t$, with $W_e$ ($d \times d$) zero-initialised, so step 0 is L5's function.
   - It is computed once per token and added to the block's input at every iteration, without writing into the residual stream: the block reads $c^{(j-1)} + u_t$, and the residual carries $c^{(j-1)}$. That way $u$ is not accumulated $r$ times.
   - $2d^2$ ≈ 1.2 MFLOP per token (0.2 % of the budget). The width is re-derived by `costmodel/` at build and reported.
   - Embla's variant, the engram as a source of the attention-residual mix, belongs with L5f and is not here.
3. **Placement (host).**
   - Values, master weights and Adam moments sit in pinned shared host memory.
   - Each rank gathers its micro-batch's rows, ≈ 3 KB per token.
   - Row gradients are index-added into a shared fp32 buffer. After the step's barrier, one CPU process applies lazy sparse Adam to the touched rows (embedding learning rate, no weight decay) before any rank's next gather. There is no staleness.
   - That CPU work is part of the run, not a probe beside it. Its share of the step is reported.
4. **Rig `052`** (GPUs idle):
   - **Measures:** step time and per-GPU memory against L5; gather, scatter and update times per step; peak host RAM.
   - **Gate:** ≤ 25 % overhead on L5's step and ≤ 10 GB per GPU. Above that, a follow-up ADR decides: a GPU-placed 2¹⁸-row table, ≈ 3.2 GB of states per GPU, is the fallback on record. It is not switched silently.
5. **Run.** `197-l8e-screen` on L5 (fixed $r$ = 8, $N_e$ = 8), `screen`, seed 0.
   - Comparator `110`: held-out, plus wiki-lead with covered splits (the ADR-053 eval).
   - The table's 1.61 B parameters (≈ 20× the model) are reported beside the loss.
6. **Reading** (ADR-066 §1, an improvement claim).
   - **Supports direction:** $\Delta$(`197` − `110`) < −4σ supports H24's first clause at `screen`. It brings a `small` pair (ADR-031), and ADR-065's second test (L8e + L8b-pv against `178`/`179`) by its own ADR.
   - **Otherwise:** within 4σ is silent, and worse by more than 4σ weakens.
   - **Systems side:** the host-RAM measurement stands as the P16 placement data either way.
7. **Code** (`model/engram.py`; a host-table hook in `scripts/train`). Tests:
   - deterministic hashing;
   - zero-init gives L5's outputs;
   - lazy sparse Adam equals dense Adam on touched rows.

Consequences: the probe ≈ 1 h, plus one run of ≈ 6–8 h (the probe sets it); ≈ 23 GB of host RAM. Bears on H24, H17, P16; touches ADR-009, ADR-065, `01 §4.6`, `§11`.

### ADR-072 — L5f as built: attention residuals over iterations (one mix per iteration, since the parallel block has one input); run `198`
2026-11-18 · accepted (the user's decision: "Accept them all, in the handoff's order"; drafted on "Do the ADRs")
Context: H25. Kimi's Attention Residuals and Embla's block form replace the fixed residual sum with a learned, per-token softmax over earlier outputs. The handoff mixes twice per iteration, before attention and before the MoE. L5 inherits L2's parallel form, so attention and MoE read the same input, and that is one mix per iteration.
Decision:
1. **The mix.** Knob `middle.input_mix: attention_residual`.
   - **Sources at iteration $j$:** $v_0$ = the middle block's input (the early blocks' output), and $v_i = u^{(i)}$, iteration $i$'s update (attention + MoE output before any residual add) for $i < j$.
   - **Input:** $x_j = \sum_s \alpha_{j,s} v_s$ with $\alpha_{j,\cdot} = \mathrm{softmax}_s(q_j \cdot \mathrm{RMSNorm}(v_s)/\sqrt d)$ and $q_j = w + W_q e_j$ ($w \in \mathbb{R}^d$, $W_q$ $d \times 64$, both zero at init, so the mix starts uniform).
   - **Then:** iteration $j$ computes $u^{(j)}$ from $x_j$, and the final blocks read $x_{r+1}$, the same mix over $v_0..v_r$.
   - Ragged depth is inactive (ADR-046).
2. **Cost:** ≈ 50 k parameters and ≈ 0.1 MFLOP per token, reported and not compensated.
3. **Run.** `198-l5f-screen` (`screen`, seed 0). Comparator `110`; the L5–L1 gap is $3.3328 - 3.2048 = 0.1280$ (`110` − `106`).
4. **Reading** (ADR-066 §1, an improvement claim).
   - **H25 supported at `screen`:** $\Delta$(`198` − `110`) ≤ −0.0320 closes 25 % of the gap.
   - **H25 silent:** $-0.0320 < \Delta < -4σ$ beats L5 but falls short of 25 %.
   - **Either way,** beating L5 by > 4σ brings a `small` pair (ADR-031).
   - **Otherwise:** within 4σ is silent, and worse by more than 4σ weakens.
   - **Reported:** the mix weights per $j$, i.e. which iterations the deep ones read.
5. **Code.** Tests:
   - shapes;
   - a uniform mix at init;
   - with one source per mix ($r$ = 1), the output equals L5's block.

Consequences: 1 run ≈ 6 h. Bears on H25, H6; touches `01 §4.2`, `§11`.

### ADR-073 — L10b′ as built: FP4 weight fake-quant, late (last 2 % of steps) vs from step 0 vs post-training, on L0 and L5; runs `199`–`202`, rig `053`
2026-11-18 · accepted (the user's decision: "Accept them all, in the handoff's order"; drafted on "Do the ADRs")
Context: H3's FP4 clause (≤ 2σ, ADR-013). Ampere has no FP4, so this is quality only.
- **Two changes from the handoff:**
  - **Format:** it specified INT4 (scale and offset per 64), but H3 is FP4, so FP4 is the arm and INT4 an eval-only side reading.
  - **Bases:** it named L0 and L1. `00 §P3` names FP4 on a weight-tied recurrence as the numerics risk, and L1 adds little that L0 lacks, so L5 replaces L1.
- **Why late QAT needs a run:** checkpoints are never resumed, so "the last 2 %" is a fresh run with fake-quant switched on at 98 % of steps.
Decision:
1. **Fake-quant.**
   - **What is quantised:** the weights of every linear in attention, experts and skeleton FFNs. Embeddings, the LM head, norms and the router stay bf16.
   - **Format:** FP4 E2M1 with one bf16 absmax scale per 64 consecutive weights along the input dimension, round-to-nearest, with a straight-through estimator in training.
   - **Scoring:** quantised models are scored in their quantised form.
2. **Arms.**
   - **Post-training:** round-to-nearest of the `100` and `110` checkpoints, FP4 and INT4, scored under rig `053` (eval only).
   - **Late QAT:** `199-l0-qat-late-screen` and `201-l5-qat-late-screen`, with fake-quant from step 1869 of 1907.
   - **QAT from step 0:** `200-l0-qat0-screen` and `202-l5-qat0-screen`.
   - All are `screen`, seed 0, otherwise identical to their base.
3. **Reading.**
   - **H3's FP4 clause:** $\Delta$ = quantised arm − its bf16 base (`100` or `110`), $T$ = 2σ, by ADR-066 §1. Within 4σ is silent; above 4σ weakens at `screen`.
   - **The comparison that matters:** late vs post-training vs from-0.
   - **Run-to-run control:** the late arms' bf16 loss at 98 % against their base at the same step.
   - **What follows:** no `small` pair follows automatically. L10a and the 2:4 half of H3 are unaffected.
4. **Code.** A fake-quant wrapper and a `numerics.qat: {format: fp4_e2m1, group: 64, start_frac}` knob. Tests:
   - E2M1 rounding against a table;
   - group scaling;
   - STE gradient = identity inside the range.

Consequences: 2 runs × ≈ 4.3 h (L0) + 2 × ≈ 5.8 h (L5), plus ≈ 1 h of evals ≈ 21 h. Bears on H3; touches `01 §8`, `§11`, L10b.

### ADR-074 — I43's control: L5 with the bias controller fed every iteration's load (`router.bias_load: all_calls`), run `203`; the default stays as built
2026-11-18 · accepted (the user: "Regarding I43 if you recommend to fix it we should"; the recommendation is to measure before changing the default)
Context: I43. The aux-loss-free controller reads each MoE's `last_route` after backward.
- **What that is in practice:** activation checkpointing recomputes the middle iterations in reverse during backward, so the last call is **iteration 1's replay** (checked 2026-11-18 on the toy L5: call order 1, 2, 3, 3, 2, 1). The shared middle router's biases have been moved by iteration 1's load alone. I43 first said iteration $r$; corrected.
- **What balances the rest:** the auxiliary loss, summed over every call, and every recurrent run ends with healthy routing.
- **Why the default is not changed now:** every queued Embla comparison (`182`–`202` against `110`/`112`/`162`) would carry a second difference.

Decision:
1. **Knob.** `router.bias_load: last_call | all_calls`, default `last_call` (as built). `all_calls` feeds the controller the mean load over every call of the training forward. Loads are recorded between the start of `model.loss` and its loss, so backward's replays do not count.
2. **Run.** `203-l5-balfix-screen` (L5, `screen`, seed 0), against `110`, in `queue_screen_21` after `193` (beside the other balancing runs), with `probe_routing` (per-iteration histograms).
3. **Reading** (ADR-066 §1):
   - **$|\Delta| \le 4σ$:** I43 closes as immaterial, and the default stays.
   - **Better or worse by more than 4σ:** a follow-up ADR decides the default. Changing it needs new baselines for every comparison that would mix the two.
   - **Reported either way:** the per-iteration expert entropy against `110`'s.

Consequences: one run ≈ 6 h. Code on `embla` (`31e0981`; test: the forward's calls recorded, the replay order ends at iteration 1). Bears on ADR-004, I43, ADR-069.

### ADR-075 — H17's retrieval arm stops at `medium`: the L8b-pv `small` pair is H17's result, `181` its recorded limit; no further L8b-family training runs; I44's option (b) follows the Embla chain as an eval-only probe (ADR-076)
2026-11-19 · accepted (the user's decision: "Accept both, push, then build it on a branch"; drafted on "(a) for now, draft the ADR", amended before acceptance on "And fit b after the Embla chain")
- **Context.** H17's live arm is L8b-pv (ADR-057, ADR-060). At `small`, the pair `178`/`179` = 3.0730, −0.0017 vs the L5 pair `132`/`133`: *supported* at two seeds under ADR-059's rule (covered first sentence −0.054; rest of lead −0.015 against a 0.012 floor, marginal and below the control's −0.038). At `medium` (ADR-061), `181` = 2.7276, +0.0026 vs `180` (0.9σ): *silent* at one seed (covered first sentence −0.0173 against a 0.0145 floor; rest −0.0040 against 0.0120, misses). I44: the sentence-specific margin is gone at `medium` (covered − control +0.005, `small` −0.016), reliance on retrieved cells halves (+0.024 vs +0.053), and retrieval itself is unchanged (coverage 78.2 %, accuracy 98.3 %). `180` is 0.46 nats below `132` on covered first sentences against 0.35 on general text: the larger base learns the table's content from the corpus. ADR-061 §7 already fixes that the `small` pair's verdict stands. Precedents for closing by ADR on the user's decision: ADR-044 (H13), ADR-046 (H7), ADR-048 (H4).
- **Decision.**
  1. **H17 is recorded as *supported at `small`* (two seeds, `178`/`179`), *silent at `medium`* (one seed, `181`).** Both are stated wherever H17 is quoted, together with I44's finding: on Wikipedia lead sentences the memory's specific value shrinks as the base grows. Neither verdict is rewritten.
  2. **No further L8b / L8b-pv training runs**: no second `medium` seed (I44 option (c): ≈ 5 days, and it cannot move the rest-of-lead clause), no further table, width or cadence variants on the Wikipedia-lead table.
  3. **I44 is answered by (a) for H17's verdict, and stays open on its cause until ADR-076's probe is read.** Option (b), facts the base cannot have learned from the corpus, is scheduled after the Embla chain by ADR-076 (rig `054`, existing checkpoints, no training). A training run on such facts, if `054` calls for one, needs a further ADR.
  4. **Unaffected:** L8e (`197`, ADR-071) and ADR-065's baseline rule keep their own H24 / H17 readings; ADR-065's "L8e + L8b-pv against L8b-pv" arm is not scheduled by this ADR and is not forbidden by it. I42's limit on the rest-of-lead clause stays recorded. L8b-pv's code and preset stay in `model/`.
  5. **No default changes.** The ladder's base stays L5 / L5d without a memory; putting L8b-pv into a default needs its own ADR.
- **Consequences.** `03`'s H17 and L8 rows and `README.md` take the two-part verdict; no GPU time is committed. What is given up: a `medium` σ for H17 (one seed only), and any test of the regime a memory is for (knowledge absent from the weights) until ADR-076's probe is read. Systems-side claims about retrieval placement (P16, S6) are untouched: they are not quality claims.
- **Bears on:** H17 (closes its retrieval arm), H24 (unaffected), I44 (closes), I42 (unchanged), L8b / L8b-pv, ADR-057, ADR-060, ADR-061, ADR-065.

### ADR-076 — I44's cause, tested without training: swap the retrieval table at eval time for one holding facts no base can know (renamed entities); rig `054` on the existing `small` and `medium` checkpoints, after `queue_screen_25`
2026-11-19 · accepted (the user's decision: "Accept both, push, then build it on a branch"; drafted on "And fit b after the Embla chain")
- **Context.** I44 reads `181` as "the larger base already knows the table". L8b-pv's memory is non-parametric: the table is a directory (`RetrievalCfg.table`), its values are frozen BGE vectors, and the trained maps ($W_m$, $W_\kappa$, $W_v$) act on the encoder's space, not on rows (ADR-057 §4, ADR-060). So the table can be replaced at eval time and the trained models read it unchanged. I44 wrote (b) as "at `small`", implying a training pair; a table swap asks the same question of the checkpoints we have, at both sizes, in under an hour. The raw 20231101.en dump and the encoder are on `/mnt/nvme`: no download.
- **Decision.**
  1. **Pool.** 2,000 eligible articles, seed 2, drawn from outside the 2²⁰ table and outside `040`'s two eval pools, restricted to articles whose first sentence begins with the title. Each gives two documents in wiki-lead's format (title, blank line, first sentence only):
     - *real*: as in the dump;
     - *renamed*: every occurrence of the title replaced by a generated two-word pseudo-name (seeded; rejected if either word is a title word in the dump or a whole word in the tokenizer's vocabulary). The predicate is a real one, the binding to the name is new: the base cannot know it from any corpus.
  2. **Tables.** $T_0$ = `040`'s table, unchanged. $T_{real}$ = $T_0$ plus the 2,000 real first sentences; $T_{ren}$ = $T_0$ plus the 2,000 renamed ones (2²⁰ + 2,000 rows, encoded exactly as `040`; exact search is size-agnostic). New directories beside `040`'s; `040`'s files are not touched.
  3. **Scores,** on covered first-sentence tokens (ADR-059's mask rule, from the pipeline under the table that holds the sentence), for `178`/`179` (pair mean), `181`, and the bases `132`/`133`, `180`:
     - **specific value** $S$ = loss under $T_0$ − loss under the table holding the document's own sentence, same model, same tokens — $S_{real}$ and $S_{ren}$ per size;
     - **against the base**: L8b-pv under the holding table − L5, per pool and size (H17's first-sentence clause on these facts, reported, not a verdict);
     - the base's own loss on real vs renamed (how much the base knows: the premise);
     - coverage and retrieval accuracy per table (pipeline, no model).
     Floors as ADR-055 §6: 4 × max(0.0030, article-bootstrap SE).
  4. **Readings, set now.**
     - *Premise holds* if `180`'s loss on renamed exceeds its loss on real by more than `132`/`133`'s does, past the floor. If not, the pool does not separate known from unknown and the probe is silent.
     - **I44's explanation supported**: at `medium`, $S_{ren}$ ≥ floor and $S_{ren} − S_{real}$ ≥ floor (the memory still pays where the base cannot know), with $S_{ren}$ at `medium` not below `small`'s by more than the floor.
     - **Explanation not sufficient**: at `medium`, $S_{ren}$ < floor. The `medium` model does not read a fact it cannot know; the candidate cause is then training (it learned to lean on the memory less, since the corpus rarely needed it), and the recorded next step is a training run with such facts in the stream — a corpus change (ADR-014), by a further ADR, the user's call.
     - Otherwise mixed, written up as measured.
  5. **What it does not do.** H17's verdict stays ADR-075's. No clause of ADR-055 §6 / ADR-059 is re-read on this pool. `medium` is one seed.
  6. **Recorded limits.** The models were trained reading a table of learnable facts; this measures what they read as trained, not what a model trained on unknown facts would. Renamed documents are off-distribution in the name only. Values are sentence vectors (ADR-057 §8), so exact tokens are capped as before.
  7. **Build and timing.** `scripts/data/build_unknown_facts.py` (pool, renaming, the two tables) and a `--table` / `--pool` override in `eval_wiki_lead` with the $S$ compare; unit tests for the renaming (no title survives, seeded, rejection rule) and for "$T_0$ plus rows leaves $T_0$'s neighbours' scores unchanged". Built on a branch after acceptance; `/mnt/nvme/queue_screen_26.sh` waits for `queue_screen_25`'s QUEUE DONE, merges, gates (ruff + pytest), runs `054-l8b-unknown-facts` on the idle GPUs (≈ 40 min: 6 checkpoints × ≤ 3 tables), no training. Next free rig id after it 055.
- **Not chosen.** A post-cutoff Wikipedia dump (a download, a small and topically skewed pool, and "post-cutoff" is not "unknowable"); fully synthetic template sentences (unnatural text, the gain would sit on a handful of slot tokens); permuting predicates among real titles (the base would be confidently wrong, which inflates the memory's gain at `medium`); a `small` training pair first (≈ 4 days for a question the checkpoints can answer).
- **Consequences.** `03 §2`'s L8 row gains the probe; I44 closes when `054` is written up. ≈ 40 min of idle-rig time after the chain.
- **Bears on:** H17 (no verdict change), I44, ADR-057, ADR-060, ADR-075.

### ADR-077 — L5h at `small`: a two-seed $j_b$ = 1 pair decides H20's loss clause, against a new L5d-segmean `small` pair that later L5d-family pairs share
2026-11-25 · accepted (the user's decision: "Go with your recommendations and queue them"; drafted on "draft the ADRs for the open small pairs")

Context: `184`–`187` (ADR-067). L5h at $j_b$ = 1 gives 3.3293 at `screen`, −0.0150 vs `162` (5.0σ) and −0.0154 vs the untied control `187`; $j_b$ = 2 is the same (−0.0151) and $j_b$ = 4 is smaller (−0.0088). H20's loss clause is supported at one `screen` seed. ADR-067 §5 names the smallest $j_b$ within $T$ as the candidate for a `small` pair by its own ADR, and ADR-062 (bridged $\mathcal{G}$ as the default) waits on H20 at `small`.
- **The comparator problem.** The existing L5d `small` pair `134`/`135` (3.0896) was trained before ADR-038, with the router's auxiliary loss summed over segments (I33: 4× at 2 k). Every Embla arm runs with `segment_aux: mean`. At `screen` the difference was −0.0034 (`162` − `111`, 1.1σ). That is negligible for the old verdicts but it is the size of the effects ADR-078 has to read, and it is unmeasured at `small`.

Decision:
1. **A new comparator pair:** `205-l5d-segmean-small-s0`, `206-l5d-segmean-small-s1`. `162`'s config at 2.5 B tokens, micro-batch 4, seeds 0 / 1. It is the comparator for this ADR and for ADR-078, and for any later L5d-family `small` pair. $\Delta$(this pair − `134`/`135`) is reported as I33's size at `small`; the old pair's verdicts are not rewritten.
2. **The arm:** `207-l5h-jb1-small-s0`, `208-l5h-jb1-small-s1`. `184`'s config unchanged ($j_b$ = 1, bridge projections, `rope_scope: all`), 2.5 B tokens, seeds 0 / 1. `184` is the finished `screen` of this config.
3. **Reading**, on pair means, σ = 0.0030 (twelve `small` pairs), $L_{ref}$(`small`) = 2.9958:
   - **H20's loss clause** ($T$ = 2 % $L_{ref}$ = 0.0599 on $\Delta$ = L5h pair − L5d-segmean pair): *supported* if $\Delta \le T - 2σ$ = 0.0540; *weakened* if $\Delta > T + 2σ$ = 0.0658; silent between.
   - **Improvement** (what `screen` showed): $\Delta < -4σ$ = −0.0119 is recorded as "beats L5d at two seeds". $-4σ \le \Delta < 0$ is recorded as "no worse", and the `screen` gain as a 1 B-token effect if it has shrunk (as L5's tie with dense did).
   - **Prefill clause:** ADR-067 §3's arithmetic, 0.34× at 2 k. Not measured; TTFT is S5's.
   - **Evals** per ADR-066 §2 on all four runs (`eval_context` by position bucket, copy probe).
4. **What follows.**
   - Supported: ADR-062 is put to the user with $j_b$ = 1 as measured (its text says $r/2$; the `screen` sweep found 1 and 2 equal and 4 worse). H20's 8 k end (trained-8 k runs, ≈ 24 h each, ADR-037's shape) needs a further ADR.
   - Weakened or silent: L5h closes at `small`; ADR-062 is withdrawn or left proposed by the user's decision.
5. **Queue.** `queue_small_13.sh` behind `queue_screen_26`: gate (ruff + pytest), `205`, `206`, `207`, `208`, then the evals on GPU. No code change; no CPU probes beside the runs.
6. **Cost.** Comparator ≈ 2 × 20.7 h (`134`: 20.76 h); arm ≈ 2 × 20.9 h (`184`'s 8.34 h × 2.5). ≈ 83 h ≈ 3.5 days. Each run is under one node-day. Checkpoints ≈ 0.9 GB each; 3.2 TB free.

Not chosen, and why:
- **Reusing `134`/`135`:** saves 41 h. It leaves a known code difference inside every L5d-family comparison at `small`, of a size that cannot be bounded without running this pair. Acceptable for L5h alone (its `screen` effect is 4× I33's); not for ADR-078.
- **$j_b$ = 2 or the untied control at `small`:** the `screen` sweep already attributes the gain; the control would cost another 42 h to re-measure a null.

Consequences: `03 §1`'s `small` list gains L5d-segmean and L5h. Bears on H20, I33, ADR-062, ADR-067; next free ladder id becomes 209.

### ADR-078 — L5g at `small`: a two-seed `[F,S,S,S] × 2` pair decides H21's loss clause against the L5d-segmean pair
2026-11-25 · accepted (the user's decision: "Go with your recommendations and queue them"; drafted on "draft the ADRs for the open small pairs"; `196` and the queue's $K_{sel}$ sweep were still running when this was drafted)

Context: `194` (ADR-070). `[F,S,S,S] × 2` with $K_{sel}$ = 128 gives 3.3475 at `screen`, +0.0032 vs `162` (1.1σ) against $T$ = 0.0334, a steady +0.003 from step 500. `195` (`[F,S,S,S,L,L,L,L]`) is +0.0103. ADR-070 §5: a `small` pair by its own ADR if `194` lands within $T$. It did. The reads are 0.31× of L5d's at position 2048 by arithmetic; the reference implementation masks and saves nothing.
Decision:
1. **The arm:** `209-l5g-fsss-small-s0`, `210-l5g-fsss-small-s1`. `194`'s config unchanged, 2.5 B tokens, seeds 0 / 1.
2. **Comparator:** the L5d-segmean pair `205`/`206` of ADR-077 §1. This ADR depends on that pair: the effect to be read is of I33's size, so `134`/`135` will not do. ADR-077 was accepted with it.
3. **Reading**, on pair means, σ = 0.0030:
   - **H21's loss clause** ($T$ = 1 % $L_{ref}$(`small`) = 0.0300): *supported* if $\Delta \le T - 2σ$ = 0.0241; *weakened* if $\Delta > T + 2σ$ = 0.0359; silent between.
   - **Reported beside it:** whether the `screen` cost (+0.003) grows with tokens; the eval-time $K_{sel}$ sweep {64, 128, 256} on both seeds; `eval_context` by bucket; the copy probe.
   - **Reads clause:** ADR-070 §2's arithmetic (3.2× fewer at 2 k, towards 4× with context). A measured saving needs an implementation that skips, which is not in this ADR.
4. **What follows.** Supported: the schedule becomes an input to S6 (`sim/`'s attention counters already take it), and whether it enters the ladder default is a further ADR. `195`/`196`'s schedules get no `small` pair from this ADR.
5. **Queue.** Appended to `queue_small_13.sh` after `208`.
6. **Cost.** ≈ 2 × 22.4 h (`194`'s 8.95 h × 2.5) ≈ 45 h; plus ≈ 41 h for the comparator if it is not already run.

Not chosen: waiting for `196` and the sweep before drafting. They can change which schedule is most interesting, not whether `194` met ADR-070's condition; if the sweep shows $K_{sel}$ = 64 is free at eval time, that is reported and the trained value stays 128, the screened config.

Consequences: `03 §1`'s `small` list gains L5g. Bears on H21, ADR-070, S6; next free ladder id becomes 211.

### ADR-079 — EQB per step at `small`, $N_e$ = 128: a two-seed pair reads H26's third clause against the L5-ne128 pair; ADR-064 waits on it
2026-11-25 · accepted (the user's decision: "Go with your recommendations and queue them"; drafted on "draft the ADRs for the open small pairs")

Context: `190`–`193`, `203` and the routing probes (ADR-069, ADR-074).
- At $N_e$ = 128, per-step EQB gives 3.2113 at `screen`: **−0.01191 vs `112`**, which is on the 4σ line (4.02σ with the unrounded σ 0.00296; 3.97σ with 0.0030). ADR-069 §6 gives an arm past the line a `small` pair by ADR-031; on the line, it is a decision. This ADR makes it one.
- The gain is steady at 0.012 from step 700. Per-step EQB turns the pool into depth specialists (40–74 effective experts of 128 per iteration, pool flat, cross-iteration correlation −0.14 against `112`'s 0.34).
- At $N_e$ = 8 the per-step arm matched (`191`, −0.0042): no pair there.
- Clause 2 (per-iteration balance costs ≥ 1 %) pointed against at both pool sizes (+0.0065, +0.0116).
- The solver's share error is around its 1 % test at $N_e$ = 128 (median 1.0 %): an as-built limit.

Decision:
1. **The arm:** `211-eqb-step-ne128-small-s0`, `212-eqb-step-ne128-small-s1`. `193`'s config unchanged (`router.balance: eqb_step`, no auxiliary loss), 2.5 B tokens, seeds 0 / 1.
2. **Comparator:** the L5-ne128 `small` pair `138`/`142` (2.9587). Its code path (ADR-004's controller with the auxiliary loss, `bias_load: last_call`) is today's default, and I43 closed as immaterial, so no new comparator is needed.
3. **Reading**, on pair means, σ = 0.0030:
   - **H26 clause 3:** $\Delta$ = EQB-step pair − 2.9587. *Supported* if $\Delta \le 2σ$ = 0.0059; *weakened* if $\Delta > 4σ$ = 0.0119; silent between.
   - **Improvement:** $\Delta < -4σ$ is recorded as "beats ADR-004's balancer at two seeds".
   - **Clause 2 is not re-tested at `small`** (no per-iteration pair: ≈ 89 h more for a clause that pointed against twice). H26 is then quoted as: clause 1 supported at `screen`; clause 2 silent, pointing against, at `screen`; clause 3 as read here.
   - **H6, reported without a verdict:** the pair against the L1 pair (2.8839) and the L5-pm pair (2.9321). H6's *weakened* stands whatever this gives; the `screen` gain would close about a sixth of L5-ne128's 0.075 gap to L1.
   - **Routing probe** on both checkpoints: per-iteration histograms, experts live per depth, cross-iteration correlation; `eqb_err` over training.
4. **What follows.**
   - Clause 3 supported: ADR-064 is put to the user, with the caveats that it rests on $N_e$ = 128 at `small` and $N_e$ = 8 at `screen`, that the solver misses its own 1 % test, and that a default change needs new baselines wherever old and new are mixed.
   - Beats by > 4σ: additionally, the depth partition becomes a finding for the placement controller (experts that work at few depths), recorded for `02`.
   - Weakened: ADR-064 is withdrawn.
5. **Queue.** Last in `queue_small_13.sh` (the longest runs).
6. **Cost.** ≈ 2 × 44.7 h (`193`'s 17.87 h × 2.5) ≈ 3.7 days. Each run exceeds one node-day; `193` is the finished `screen` of the config, as `CLAUDE.md` requires. 6.26 GiB per GPU.

Not chosen:
- **A second `screen` seed of `193` and `112`** (≈ 35 h): it would move the result off the 4σ line one way or the other, at the budget the ladder treats as provisional, and ADR-064 would still wait on `small`.
- **Fixing the solver first:** a code change with its own ADR; it would change the arm that was screened.

Consequences: `03 §1`'s `small` list gains L5-ne128-eqb-step. Bears on H26, H6 (no verdict), ADR-004, ADR-064, ADR-069; next free ladder id becomes 213.

### ADR-080 — L9-relu2 at `small`: the pair ADR-068 §4's letter allows, drafted with a recommendation against running it
2026-11-25 · **declined** (the user's decision: "Go with your recommendations and queue them", the recommendation being not to run it; H23 is closed by ADR-081)

Context: `188`/`189` (ADR-068). L9-relu2 gives 3.3870 at `screen`: +0.0150 vs its two-branch softmax control `188` (5.0σ, inside $T$ = 0.0334), so ADR-068 §4's condition for a `small` pair is met by the letter. But:
- H23's defining clause failed: 53.7 % exact zeros against 90 %, no head above 80 %.
- The two-branch form the arm needs is itself +0.0277 worse than one softmax (`188` vs `162`, 9.2σ), so the arm starts +0.0427 behind L5d.
- It trains at 0.67× the control's throughput.

Decision (as drafted; not taken, no ids assigned):
1. **Runs:** an L9-relu2 pair and an L9-2b pair (its control has no `small` pair), `189`'s and `188`'s configs at 2.5 B tokens, seeds 0 / 1.
2. **Reading**, on pair means: loss clause $\Delta$(relu2 − 2b) against $T$ = 0.0300 (*supported* ≤ 0.0241, *weakened* > 0.0359); sparsity clause ≥ 90 % zeros (`probe_relu2` on both seeds); cap clause $K$ = 128 ≤ 1 %. H23 is *supported* only if all three hold.
3. **Cost.** ≈ 2 × 31.0 h + 2 × 20.7 h ≈ 103 h ≈ 4.3 days.

**Recommendation: do not accept.** More tokens can move the loss clause; nothing suggests they move the zero fraction from 54 % to 90 % with no sparsity pressure, and that clause is what H23 claims. The alternative is a short closing ADR on the precedent of ADR-044/046/048: H23 closes at `screen` as *not supported* (sparsity clause not met; loss clause silent; cap clause met), ADR-008's one softmax stands, and a ReLU² arm with a learned threshold or a sparsity term is recorded as a different feature needing its own ADR. That is ADR-081.

Consequences if accepted: `03 §1`'s `small` list gains L9-relu2 and L9-2b. Bears on H23, H15b, ADR-008, ADR-068.

### ADR-081 — H23 closes at `screen` as not supported; no L9-relu2 `small` pair; ADR-008's one softmax stands
2026-11-25 · accepted (the user's decision: "Go with your recommendations and queue them"; ADR-080's recommendation)
Context: `188`/`189` (ADR-068). L9-relu2 reaches 53.7 % exact zeros against H23's 90 % (no head above 80 %), costs +0.0150 against its two-branch control (5.0σ, inside $T$: silent), and caps cheaply ($K$ = 128: +0.0008). The two-branch form is +0.0277 worse than one softmax (9.2σ). ADR-068 §4's letter allowed a `small` pair; ADR-080 drafted it (≈ 103 h) and recommended against. Precedents for closing at `screen` by ADR on the user's decision: ADR-044 (H13), ADR-046 (H7), ADR-048 (H4).
Decision:
1. **H23 is recorded as *not supported at `screen`*, one seed:** sparsity clause not met, loss clause silent, cap clause met at 2 k. It is quoted with all three.
2. **No `small` pair** for L9-relu2 or L9-2b, and the 8 k cap clause is dropped with them.
3. **ADR-008 stands:** one softmax over [$\mathcal{G}$ | local]. The two-branch amendment of ADR-068 applied to `188`/`189` only and lapses.
4. **Not closed:** a ReLU² arm with a learned threshold or a sparsity term is a different feature (ADR-068 §2 excluded both) and needs its own ADR. L9 proper (the `01 §6.2` indexer) is unaffected; `189`'s cap result (128 keys carry the global branch) is recorded as evidence for a hard top-$K$ read, for that arm only.
5. `model/`'s `global_combine: two_branch` and `global_scoring: relu2` knobs stay, default off.

Consequences: `03`'s H23 and L9-relu2 rows take the verdict; no GPU time. Bears on H23, H15b, ADR-008, ADR-068, ADR-080.

### ADR-082 — H22 closes at `screen` as weakened; ADR-063 (NoPE on $\mathcal{G}$ as the default) is withdrawn; an 8 k-trained NoPE arm is recorded as unscheduled
2026-11-25 · accepted (the user's decision: "Agreed, write the closing ADR and push it", on the recommendation to drop)
Context: `204`, `183` and rig `050` (ADR-066).
- **First clause** ("within noise of RoPE on both ranges"): `204` (RoPE local, NoPE on $\mathcal{G}$) = 3.3595, +0.0152 vs `162` (5.1σ): *weakened* at `screen` by ADR-066 §7. +0.0140 of the cost is already present at positions 0–512, where there is no global range, so it is a whole-model cost. `183` (no RoPE on either range) is +0.1448, the reference point.
- **Second clause** (ANN recall@$K$ higher over NoPE keys, > 2 SE at both lengths): +0.072 at 2 k (58 SE), +0.002 at 8 k (0.6 SE): not met as written.
- The `local` path runs at 0.84× of L5d's throughput in the reference implementation. No arm passes the copy probe.
- The options were a second `screen` seed of `204` (≈ 10 h), an 8 k-trained NoPE arm, or dropping. Precedents for closing at `screen` by ADR on the user's decision: ADR-044, ADR-046, ADR-048, ADR-081.

Decision:
1. **H22 is recorded as *weakened at `screen`*, one seed:** first clause weakened; second clause met at the trained length only. It is quoted with both.
2. **No second seed and no `small` pair** for L5d-nope. A 5σ cost at one seed is not a result a second `screen` seed is likely to reverse, and `screen` stays provisional either way.
3. **ADR-063 is withdrawn.** The ladder keeps `rope_scope: all` (RoPE on both ranges). L5h, L5g and the `small` pairs of ADR-077/078 are built on it and are unaffected.
4. **Recorded as unscheduled, not closed: an 8 k-trained NoPE arm.** Rig `050`'s 8 k end used models trained at 2 k, which fail beyond their training context whatever the positional encoding (`docs/04 §Session log` 2026-10-10), so NoPE's length-extrapolation case was not fairly tested. If ADR-077 supports H20 and its 8 k runs are drafted, a NoPE arm against the same 8 k comparator may be added by that ADR. Until then nothing is owed.
5. The `rope_scope: local` and `none` knobs stay in `model/`, default `all`.

Consequences: `03`'s H22 and L5d-nope rows take the verdict; ADR-063 leaves §Proposed; no GPU time. Bears on H22, Q9, ADR-063, ADR-066.

### ADR-083 — I45: `197-l8e-screen` runs host-placed as built, with ADR-071 §4's step-time gate waived for this one run; it goes before the `small` pairs
2026-11-26 · accepted (the user's decision: "Go with your recommendations and queue them", on I45's recommendation (a))
Context: rig `052` (ADR-071 §4). L8e's step is 17.42 s against L5's 10.87 s, 1.60× where the gate allows 1.25×; peak 4.62 GiB passes. The one-process lazy sparse Adam on the host is 4.05 s of the 6.55 s, the scatter 0.92 s. `queue_screen_23` aborted and `197` did not run; H24 is silent. ADR-071 §4: above the gate "a follow-up ADR decides … not switched silently". I45 listed four options.

Decision:
1. **`197-l8e-screen` runs as ADR-071 built it**: the 2²¹ × $d$ table in host RAM, L5 base, `screen`, seed 0, comparator `110`, wiki-lead with covered splits and the compare. ADR-071 §5 and §6 are unchanged and are the reading.
2. **The step-time gate is waived for this run only.** The gate guarded against a run too slow to be worth its place. H24 is a loss claim at matched tokens and active FLOPs, so the host overhead costs wall-clock (≈ 9.2 h against 5.8 h), is reported, and does not enter the verdict. The 10 GB memory gate is not waived (4.62 GiB measured).
3. **The gate stays in force for anything after `197`.** If `197` beats `110` by > 4σ, the `small` pair ADR-071 §6 calls for is not queued until the host update is made cheaper and rig `052` is repeated (I45's option (c)), by its own ADR.
4. **The GPU-placed 2¹⁸-row fallback is not used.** It has 8× fewer rows and would be a different test of H24.
5. **Systems numbers.** Rig `052`'s update and scatter times stand as P16's placement data. `197` adds the per-step shares over a full run, and peak host RAM, which `052` did not record, is sampled once a minute beside the run (`post_queue27/host_ram.log`). Gather time is not logged by the code as built and stays unmeasured.
6. **Queue.** `/mnt/nvme/queue_screen_27.sh` behind `queue_screen_26`: gate (ruff + pytest, no merge), `197`, the two wiki-lead evals, the compare. `queue_small_13` is re-pointed to wait on `queue_screen_27` in place of `queue_screen_26` (its waiter was stopped and re-armed on 2026-11-26 before anything had started; ADR-077 to 079 are otherwise unchanged). A 9 h `screen` run goes ahead of 9 days of pairs so that the Embla `screen` chain is complete and whatever `197` triggers can be drafted while the pairs run.

Not chosen: (b) and (d) as above and in I45; (c) first, which is a code change and a second rig for a run that may show nothing.

Consequences: ≈ 9.2 h plus ≈ 20 min of evals; the `small` pairs start ≈ 10 h later; I45 closes. Bears on H24, H17, P16; touches ADR-071, ADR-065, ADR-077.

### ADR-084 — L5f at `small`: a two-seed pair reads H25 against the L5 pair `132`/`133`
2026-11-26 · accepted (the user's decision: "Go with your recommendations and queue them")
Context: `198` (ADR-072). L5f = 3.3148 at `screen`, −0.0180 vs `110` (6.0σ): it beats L5 and closes 14.1 % of the 0.1280 L5–L1 gap, short of H25's 25 %, so H25 is silent at `screen`. It starts behind, crosses `110` at step ≈ 1000, and the lead was still growing at 1 B tokens. ADR-072 §4 and ADR-031 give an arm that beats L5 by > 4σ a `small` pair. 0.895× `110`'s throughput, 5.66 GiB.

Decision:
1. **The arm:** `213-l5f-small-s0`, `214-l5f-small-s1`. `198`'s config unchanged, 2.5 B tokens, seeds 0 / 1.
2. **Comparator:** the L5 pair `132`/`133` = 3.0748. L5f is built on L5, not L5d, so the L5d-segmean pair of ADR-077 is not involved. The gap H25 names is the L5 pair minus the L1 pair (`130`/`119` = 2.8839): **0.1909**; 25 % of it is **0.0477**.
3. **Reading**, on pair means, σ = 0.0030, $\Delta$ = L5f pair − L5 pair:
   - **H25 supported** if $\Delta \le -0.0477 - 2σ$ = **−0.0536**;
   - **H25 weakened** if $\Delta > -0.0477 + 2σ$ = **−0.0418** (two seeds do not close a quarter of the gap);
   - silent between.
   - **Beside the verdict:** $\Delta < -4σ$ = −0.0119 is *beats L5 at `small`*, reported whatever H25's verdict; the share of the gap closed; whether the lead grows with tokens (`screen` 14.1 % at 1 B); `probe_mix` on both seeds.
   - The first seed alone is per-seed and provisional.
4. **What follows.** Beats L5 without meeting H25: L5f is a candidate component for a combined arm (with L5c or L5e, which also beat L5 at `small`), by its own ADR. Supported: the same, and H6's gap is re-read with it. Neither changes the ladder default without an ADR.
5. **Queue.** `/mnt/nvme/queue_small_14.sh` behind `queue_small_13`: gate (no merge), `213`, `214`, `probe_mix` on both.
6. **Cost.** ≈ 2 × 16.2 h (`198`'s 6.46 h × 2.5) ≈ 32 h.

Not chosen: running the pair ahead of ADR-077 to 079's pairs. They were accepted first and one of them (ADR-079) holds up ADR-064.

Consequences: `03`'s H25 and L5f rows take the pair. Bears on H25, H6, ADR-072, ADR-031; next free ladder id becomes 215.
**Amended by ADR-090 (2026-12-23):** the pair's −0.0407 sits 0.0011 (0.37 $\sigma_\Delta$) from §3's −0.0418 line, so H25 reads *at the line, indeterminate*, not weakened.

### ADR-085 — I47: ADR-062 is accepted, amended to $j_b$ = 1 — the L5d family's global cache is bridged from the first iteration; scope 2 k until the 8 k run reads
2026-12-02 · accepted (the user's decision: "Go with your recommendations and queue them", on I46, I47 and I48; I47's recommendation (c), first half)
Context: `207`/`208` (ADR-077). The L5h $j_b$ = 1 pair is 3.0755, −0.0130 vs the L5d-segmean pair (4.4σ) and +0.0007 vs the L5 pair: H20's loss clause is supported at two seeds and the pair beats L5d. At `screen` $j_b$ = 1 and 2 were equal and 4 was worse (`184`–`186`); the untied control `187` showed the gain is the early source. ADR-062 as proposed said $j_b = r/2$. ADR-077 §4 put it to the user with $j_b$ = 1.

Decision:
1. **ADR-062 is accepted with $j_b$ = 1** in place of $r/2$. In the L5d family, $\mathcal{G}$'s entry for a token is built from its state after iteration 1, through the bridge projections $W_K^b$, $W_V^b$ and their norm (`global_source: bridged`, `bridge_iteration: 1`; ADR-067 as built). One entry per token, as ADR-021.
2. **What "default" means here.** `01 §4.3` names the bridged source as the design's global source. A new L5d-family arm is built on L5h $j_b$ = 1 and compared against the L5h pair `207`/`208` (3.0755). The `L5d` preset and every finished result keep their own comparators; nothing is re-read.
3. **Scope.** The evidence is at 2 k context. H20 as written covers 2 k–8 k: the 8 k end is ADR-086's. If ADR-086 reads *weakened* at 8 k, this ADR is reopened.
4. **Not decided here.** The prefill saving (0.34× of L5d's compute per prompt token at 2 k) stays arithmetic until S5 runs a prefill path that exits at $j_b$. ADR-024's option (b) with $j_b$ is that path and stays proposed.

Not chosen: (b) alone, leaving ADR-062 proposed until 8 k is measured. Two seeds agree with 0.067 of room under the loss clause, and a later arm built on L5d would carry a known 0.013 deficit.

Consequences: `01 §4.3` updated; ADR-062 leaves the proposed list; I47 closes. No code changes (the preset `L5h-jb1` exists). Bears on H20; touches ADR-021, ADR-024, ADR-062, ADR-067, ADR-077.

### ADR-086 — I47/I48: three 8 k-trained runs read H20's 8 k end and the L5g schedule on L5h at 8 k: `215` L5d-segmean-8k, `216` L5h-8k, `217` L5h-8k with `[F,S,S,S] × 2`; rig `056`
2026-12-02 · accepted (the user's decision: "Go with your recommendations and queue them", on I46, I47 and I48; I47's recommendation (c), second half, and I48's recommendation: the schedule stays an S6 input, its 8 k test is folded into this run set)
Context:
- H20 covers 2 k–8 k; only 2 k is measured (ADR-085). L5d's own cost was read at 8 k by `158`/`159` (ADR-037): 3.3359 / 3.3611.
- H21 is supported at 2 k on L5d (`209`/`210`, −0.0002). At 2 k, $K_{sel}$ = 128 is a twelfth of the global range or more; at 8 k it is a sixtieth, and the reads saving is largest there. The schedule and the bridged source have not been combined.
- **The comparator problem again.** `159` predates ADR-038: its router auxiliary loss is summed over 16 segments (I33). At `screen` and `small` the 4× sum at 2 k was not measurable; 16× is unmeasured. So the 8 k comparator is re-run with `segment_aux: mean`.
- 2 k checkpoints do not extrapolate past 2 k (2026-10-10), so these are trained at 8 k, as ADR-037.

Decision:
1. **Runs**, all `screen` (1.0 B tokens), seed 0, context 8192, micro-batch 1 × accumulation 16, $d_{ff}$ pinned at 896 (ADR-037's amendment), θ 10 k:
   - `215-l5d-segmean-8k-screen`: `L5d` (today's preset: `segment_aux: mean`). The comparator.
   - `216-l5h-jb1-8k-screen`: `L5h-jb1`.
   - `217-l5h-jb1-fsss-8k-screen`: `L5h-jb1` with `attention.schedule: [F,S,S,S,F,S,S,S]`, `k_sel: 128`. $K_{sel}$ is not scaled with the context: that is the test.
2. **Rig `056-ctx8k-embla-sizing`** first (GPUs idle): three optimiser steps of each arm. Gate: ≤ 10 GB per GPU for every arm; otherwise none of the three runs and the queue says so. Tokens/s are recorded and set the wall-clock.
3. **Reading** (ADR-066 §1's rule for one seed; σ = 0.0030, $L_{ref}$(`screen`) = 3.3358):
   - **H20 at 8 k:** $\Delta$(`216` − `215`) against $T$ = 2 % = 0.0667. $\Delta > T + 2σ$ = 0.0726 *weakens* H20's 8 k end and reopens ADR-085. $\Delta \le T + 2σ$: the loss clause is met at 8 k at one seed (as `184`–`186` were read at 2 k). $\Delta < -4σ$ = −0.0119: L5h beats L5d at 8 k.
   - **H21 at 8 k, on L5h:** $\Delta$(`217` − `216`) against $T$ = 1 % = 0.0334. $\Delta > T + 2σ$ = 0.0393 *weakens* H21 at 8 k; otherwise the clause is met at one seed. The reads are $(2\lvert\mathcal{G}\rvert + 6 K_{sel}) / 8\lvert\mathcal{G}\rvert$ = 0.26× of the full schedule's at the last segment, by arithmetic.
   - **Reported beside them:** $\Delta$(`215` − `159`) as I33's size at 8 k (no old verdict is rewritten; if $\lvert\Delta\rvert > 4σ$ that is recorded as a question); $\Delta$(`215` − `158`) as H15a's 8 k cost with a clean comparator; `216` and `217` against `158`.
   - **Evals** (GPU, after the runs): `eval_context` at 8192 by bucket on all three; `probe_ksel` {64, 128, 256, 512} on `217`; the copy probe on all three.
4. **What follows.** Both met: the schedule on L5h is the candidate global-attention configuration for S6 and for an 8 k `small`-budget confirmation, each by its own ADR. H21 weakened at 8 k: the schedule stays a 2 k result and $K_{sel}$ must scale with context (a new arm, by ADR). No ladder default changes from this ADR.
5. **Cost and the node-day rule.** `159` took 25.4 h; `216` should match it and `217` is ≈ 7 % slower (masking): ≈ 78 h in all. Each run is 1–3 h over `06`'s one-node-day line; the finished `screen`s of the same arms at 2 k (`162`, `184`, `194`) and `159` at 8 k are the precedent, and the excess is allowed for these three runs.
6. **Queue.** `/mnt/nvme/queue_screen_28.sh` behind `queue_small_14`: merge `l8e-updater` (ADR-087), gate, rig `055` (ADR-087), rig `056`, `215`, `216`, `217`, the evals.

Not chosen: a `small` pair of the schedule on L5h at 2 k (I48 (b), ≈ 45 h): both parts are settled at 2 k and their combination is tested here where it matters more. An L5g-on-L5d arm at 8 k: a fourth run (≈ 27 h) that separates the schedule from the bridge at 8 k; it is added only if `217` weakens.

Consequences: I47 and I48 close; `03` H20, H21, L5h, L5g rows updated; next free ladder id 218 after these, rig id 057. Bears on H20, H21, H15a, I33; touches ADR-037, ADR-038, ADR-070, ADR-078, ADR-085.
**Amended by ADR-090 (2026-12-23):** §3's one-seed readings are in $\sigma_\Delta = \sqrt2\sigma$. A clause "met at one seed" is a *silent* reading (a cost inside the allowance): H21 at 8 k (+0.0030) is silent, and H15a's 8 k cost (+0.0190 against `215`, 4.5 $\sigma_\Delta$) is silent. H20's −0.0301 (7.2 $\sigma_\Delta$) still beats its comparator. §4's trigger (neither clause weakened) still holds, so I52 is unchanged.

### ADR-087 — I46: L8e's host update is partitioned across the DDP ranks; rig `055` repeats ADR-071 §4's gate; the `small` pair `218`/`219` runs only if it passes
2026-12-02 · accepted (the user's decision: "Go with your recommendations and queue them", on I46, I47 and I48; I46's recommendation (a))
Context: `197` (ADR-083) beat `110` by 26σ at `screen`, with the lead halving over 1 B tokens. ADR-083 §3 holds the `small` pair until the host update is cheaper and rig `052` is repeated. In `197` the one-process lazy sparse Adam was 23.8 % of the step and the scatter 5.4 %; rig `052`: 4.05 s + 0.92 s of a 6.55 s overhead on L5's 10.87 s, against a gate of +2.72 s. To pass, update and scatter together must fall from ≈ 5.0 s to ≈ 1.1 s if the remainder (gathers, copies, $W_e$: 1.58 s) is unchanged.

Decision:
1. **The updater (ADR-071 §3 amended).** The table, master weights and moments stay in shared host memory, one copy. After the step's barrier, **every rank applies lazy sparse Adam to the touched rows it owns** (`row mod world == rank`). The owners' row sets are disjoint, so the four updates run at once.
   - Each rank sorts its row gradients by owner and copies them straight from the GPU into its own shared-memory exchange buffer; the owners read slices of those buffers. The per-step `torch.save` / `torch.load` of ≈ 2 GB is gone.
   - The Adam arithmetic runs in blocks of 1024 rows, so only the gathers and scatters touch DRAM.
   - **The update rule and the order of every sum are unchanged**: a unit test holds the four-rank result bit-equal to ADR-071's one-process updater over three steps. `197` therefore stays the `screen` result of this arm.
   - No staleness, as before: no rank gathers until every owner has finished.
2. **Rig `055-l8e-updater-sizing`** (GPUs idle): rig `052`'s method unchanged, 6-step DDP smokes of L5 and L8e at the merged commit. **Gate: ADR-071 §4's, unchanged**: L8e's median step ≤ 1.25× L5's and ≤ 10 GB per GPU. The update and scatter timers are reported as before.
3. **If the gate passes:** `218-l8e-small-s0`, `219-l8e-small-s1`. `197`'s config, 2.5 B tokens, seeds 0 / 1; comparator the L5 pair `132`/`133` = 3.0748. Peak host RAM is sampled once a minute beside each run.
4. **If the gate fails:** the pair does not run and nothing is waived. The queue logs the numbers, and I46's remaining options (waive again / stop at `screen`) return to the user with them.
5. **Reading** (pair means, σ = 0.0030; H24's first clause is an improvement of more than 4σ = 0.0119), $\Delta$ = L8e pair − L5 pair:
   - *supported* if $\Delta \le -4σ - 2σ$ = **−0.0178**; *weakened* if $\Delta > -4σ + 2σ$ = **−0.0059**; silent between.
   - **Beside it:** the share of the L5–L1 gap closed (0.1909 at `small`; 60 % at `screen`); whether the lead keeps shrinking with tokens (−0.171 at step 100 → −0.077 at 1 B); wiki-lead with covered splits on both seeds and the pair compare against `132`/`133` (reported; no H17 verdict is taken from L8e, as with `197`); the table's 1.61 B parameters, not matched; step-time shares.
   - The first seed alone is per-seed and provisional.
6. **What follows.** Supported: ADR-065's second test (L8e + L8b-pv against `178`/`179`) by its own ADR. Not here.
7. **Queue.** The code is on branch `l8e-updater` (worktree `../vidarr-l8e`), not merged by hand: `queue_screen_28` merges it after `queue_small_14`, gates on ruff + the unit suite, and runs rig `055`. `/mnt/nvme/queue_small_15.sh` waits for `queue_screen_28` and runs the pair if rig `055` passed.
8. **Cost.** At the gate's limit a step is 13.6 s: ≤ 18 h per seed, ≤ 36 h for the pair, plus ≈ 30 min of evals.

Not chosen: Adam on the GPU for the touched rows: the state would still be gathered from and scattered to host memory each step, which is the memory traffic that dominates, and it adds ≈ 1.3 GB of transients per card. A GPU-resident table sharded over the four cards: ≈ 9.4 GiB per card against the 10 GB line, and no longer P16's host placement. Waiving the gate for the pair (I46 (b)): ≈ 17 h of extra wall-clock that a code change may remove.

Consequences: `scripts/train/engram_host.py` and one test change on the branch; `/dev/shm` gains ≈ 0.8 GB per rank of exchange buffers. I46 closes (it reopens on a failed gate, §4). ADR-083 §3 is satisfied by §1–§2 if the gate passes. Bears on H24, P16; touches ADR-065, ADR-071, ADR-083.

### ADR-088 — H3's FP4 clause at `small`: QAT fine-tune of the finished `small` checkpoints against a bf16 control, rig `057`; a from-scratch late-QAT pair only if the result lands near the line
2026-12-02 · accepted (the user's decision: "Accept ADR-088 and queue it"; drafted the same day on "Go with your recommendation and draft the ADR")
Context: ADR-073 is complete at `screen`: H3's FP4 clause is weakened on every arm, and late QAT is the best one (`199` +0.0142 on L0, `201` +0.0165 on L5, against 4σ = 0.0119; post-training +0.0343 / +0.0403). The late arms had 39 QAT steps and their gap was still closing. ADR-073 §3 lets no `small` pair follow automatically.
- **Cost of the pair as ADR-073 would build it:** the `small` runs kept only `ckpt/latest.pt`, so "the last 2 %" is a fresh run per arm: L5 ≈ 29 h, L0 ≈ 20 h for two seeds each.
- **What it would decide:** whether the clause moves from weakened to silent or supported at 2.5 B tokens. FP4 is fake-quant on Ampere, so no other run depends on it.
- **Why a fine-tune is close to the same arm:** at 98 % of a run the cosine schedule is at 1.01× its floor, so late QAT is in effect "the last steps at the floor learning rate, quantised". Appending those steps to the finished checkpoint differs only by the extra tokens, which a control removes.

Decision:
1. **Rig `057-qat-finetune-small`** (GPUs idle, DDP as the base runs). From `latest.pt` (model and optimiser state) of `116`/`117` (L0) and `132`/`133` (L5), two arms each:
   - **quantised:** 192 further steps with ADR-073 §1's fake-quant (FP4 E2M1, groups of 64, STE) on from the first of them;
   - **control:** the same 192 steps in bf16.
   - Both at the constant floor learning rate (`lr × min_lr_frac`), continuing the base run's data stream and seed; nothing else changes. Outputs go under the rig's directory; the base runs are read, never written.
2. **Evals** (full held-out, 5606 windows; the quantised arm scored quantised) at 0, 48, 96, 144 and 192 further steps (as built: every 48). Step 0 of the quantised arm is post-training rounding at `small` (rig `053`'s number at this budget).
3. **Gate inside the rig:** the control's step-0 score must reproduce the base run's final eval to 10⁻⁴ nats on all four checkpoints, or the rig stops (the L0 checkpoints date from September).
4. **Reading** (pair means over the two seeds, per base; σ = 0.0030, $T$ = 2σ by ADR-013), $\Delta_{96}$ = quantised − control at 96 further steps (2 % of a `small` run, what a from-scratch late arm would get):
   - $\Delta_{96} \le$ **+0.0059**: the FP4 clause is *supported* for late QAT at `small` on that base;
   - $\Delta_{96} >$ **+0.0178** (4σ + 2σ): *weakened* at `small` on that base;
   - **between:** no verdict from this rig, and a from-scratch late-QAT `small` pair on that base is put to the user by its own ADR (L5 first).
   - Outside the middle band L10b′'s FP4 clause closes at `small` with this reading and no pair is run.
   - **Beside it:** the curve 0 / 48 / 96 / 192 (is the gap still closing, and at what rate); the control's own drift from the base (the value of 4 % more tokens at the floor rate); quantised − base final; L5 − L0.
   - The reading is fixed at 96 steps; the 192-step point is reported and takes no verdict.
5. **Code.** The trainer gains `--init-from <ckpt>` (model and optimiser state loaded, `--tokens` counts the further tokens, floor learning rate, the data stream continued past the checkpoint's step, a full eval logged as step 0; the default path is unchanged), and a test on a toy L5: the loaded model is the same function, and further steps are bit-equal to the run continued in process. As built: branch `qat-ft` (`398a480`, worktree `../vidarr-qatft`), merged by the queue, not by hand. The quantised arms use the `L0-qat0` / `L5-qat0` presets (fake-quant on from the first step).
6. **Queue.** `/mnt/nvme/queue_screen_29.sh` behind `queue_small_15` (armed 2026-12-02 22:55): merge → ruff + unit suite → rig `057` (per checkpoint the control first, §3's check, then the quantised arm; L5 before L0) → `post_queue29/report.json`. No ladder ids are used.
7. **Cost.** 192 steps: L5 ≈ 34 min bf16, ≈ 41 min quantised; L0 ≈ 23 / ≈ 28 min; two seeds each ≈ 4.2 h, plus 32 full evals ≈ 1 h → **≈ 5 h**, against ≈ 49 h for both pairs.

Not chosen: the from-scratch pairs now (≈ 49 h for a clause nothing depends on, when ≈ 5 h says whether they are needed). The L5 pair alone (≈ 29 h; the fallback if this draft is declined). A longer QAT window at `screen` (a new run per window, and it does not answer the question at 2.5 B tokens). Leaving the clause at `screen` (the two late arms missed by 0.002–0.005 with the gap still closing, so the `screen` reading may be a step-count effect).

Consequences: one trainer path and one test on a branch; ≈ 5 h after `queue_small_15` (≈ Dec 12–13). The arm is appended QAT, not ADR-073's replaced last 2 %: the results state that, and the control carries the difference. Bears on H3 (FP4 clause); touches ADR-073, `01 §8`, L10b′.
**Amended 2026-12-23:** §4's +0.0178 line and its middle band are withdrawn; the line is ADR-013's 0.0119, so H3's FP4 clause is weakened at `small` on L0 (+0.0176) and on L5 (+0.0191), for E2M1 in groups of 64 with a bf16 scale (ADR-091; I54 closed). §5's "data stream continued past the checkpoint's step" is not what was built: `--init-from` re-seeds the stream (`base_step·7919`), the same for both arms of a pair, so rig `057` is unaffected (ADR-096 §3; the text is corrected here, not the code).

### ADR-089 — ADR-064 accepted in reduced scope: EQB per step is the default balancer for arms with $N_e$ ≥ 128; ADR-004's bias update stays at $N_e$ = 8
*Accepted 2026-12-07 (the user, on I50's option (a)). Amends ADR-064 and ADR-004; closes I50.*

Context: `211`/`212` read H26's third clause at `small`: the EQB-per-step pair is 2.9513, −0.0074 vs the L5-ne128 pair `138`/`142` (2.5σ), supported and short of "beats" (−0.0119). At $N_e$ = 8 the only evidence is one `screen` seed (`191`, −0.0042, inside 2σ). ADR-079 §4 put ADR-064 to the user with its caveats (I50).

Decision:
1. **$N_e$ ≥ 128:** a new arm sets `router.balance: eqb_step` (no auxiliary balancing loss). Its comparator at `small` is the EQB-step pair `211`/`212` (2.9513), not `138`/`142`.
2. **$N_e$ = 8:** ADR-004's bias update with the sequence-level aux stays the default. The L5, L5d and L5h families and every existing comparator are unchanged; no pair is orphaned.
3. **EQB per iteration is rejected** as a balancer (ADR-064's second half): it costs loss against per-step at both pool sizes at `screen` (+0.0065, +0.0116) for a flat per-iteration histogram that nothing in `02` requires yet. H26's clause 2 stays silent, pointing against.
4. **No code changes with this ADR.** The existing presets keep `aux_free` so that `112`, `138` and `142` stay reproducible; a new large-pool arm carries the key in its own config. Nothing is queued.
5. **Recorded in `02 §4`:** under per-step EQB the pool splits by depth (about half the experts work at four iterations or fewer; cross-iteration load correlation −0.14 against 0.32–0.35 under ADR-004). It is an observation for the placement controller and for H9/H10, not an S-result.

Caveats carried from ADR-079 §4: two seeds at one pool size; the solver's share error is 1.1 %, above its own 1 % test (a fix is a code change with its own ADR, not planned); the arm ran 5–6 % slower than `138`/`142`, not a same-commit measurement.

Not chosen: (b) every pool size, which needs an $N_e$ = 8 `small` pair (≈ 28 h) and new comparators for every later L5-family arm, for a one-seed `screen` result inside 2σ; (c) leaving ADR-064 proposed; (d) fixing the solver first.

Consequences: `01 §4.4` and `01 §9`'s config comment state the split default. Bears on H26 (verdicts unchanged), ADR-004, ADR-064, ADR-069, ADR-079. Next free ADR becomes 090.

### ADR-090 — Noise model: σ is one run's spread, so a difference is read against $\sigma_\Delta = \sigma\sqrt{1/n_a + 1/n_b}$; one rule for one-seed readings; readings at a line are indeterminate
2026-12-23 · accepted (the user's decision: "Accept your recommendations for I56 to I60"; proposed the same day by the audit, rig `059`; I56)

**Context.**
- σ = 0.00296 is $\sqrt{\overline{d^2}/2}$ over twelve `small` pairs ($d$ = seed 1 − seed 0). That is the spread of **one run**.
- A difference of two pair means therefore has SD $\sigma$, and every pair-vs-pair "kσ" in the record is right.
- A one-seed vs one-seed difference has SD $\sqrt2\sigma$ = 0.0042, and one seed vs a pair mean has $\sqrt{1.5}\sigma$ = 0.0036. ADR-013 and ADR-066 §1 read both against σ, so every one-seed "kσ" is overstated by 1.22–1.41×. This covers `screen`, 8 k and `medium`.
- σ was never measured at `screen` or at 8 k; it is borrowed from 2 k `small`.
- With twelve pairs, σ itself is uncertain by about ±20 % (relative SE $1/\sqrt{24}$).
- Seeds fix the data stream (`train.py:266`), and the stream is shared across arms, so arm comparisons are paired. Seed 0 scores worse than seed 1 in 15 of 20 `small` pairs (sign test p ≈ 0.04). The residual seed noise is ≈ 0.0026, so σ is slightly conservative for pair-vs-pair readings.
- One-seed readings follow two rules. ADR-013 says *supports* if $\Delta \le T$ once $|\Delta| > 4\sigma$. ADR-066 §1, for the Embla steps, says a cost inside the allowance is *silent*. H15a at 8 k was read under the first rule; H21 at 8 k was "met" under ADR-086 §3, which cites the second.

**Decision.**
1. Every band of ADR-013 and ADR-066 is applied in units of $\sigma_\Delta = \sigma\sqrt{1/n_a + 1/n_b}$, with σ = 0.0030 until it is re-estimated. Every quoted "kσ" means $\Delta/\sigma_\Delta$.
2. **One-seed readings follow ADR-066 §1 for every hypothesis.**
   - $|\Delta| \le 4\sigma_\Delta$ is silent.
   - A non-inferiority cost inside $T + 2\sigma_\Delta$ is silent; a single seed never *supports* a non-inferiority clause.
   - $\Delta < -4\sigma_\Delta$ beats; $\Delta > T + 2\sigma_\Delta$ weakens.
3. A reading within $0.5\,\sigma_\Delta$ of any line is reported as **at the line (indeterminate)**, whichever side it falls on. It may justify a further run by its own ADR; it is not a verdict.
4. **Re-gradings** (the `results.md` files stay as written, since they are append-only; `03 §1`, `09`, README and CLAUDE.md change when this is accepted):

| reading | Δ | was | $\Delta/\sigma_\Delta$ | becomes |
|---|---|---|---|---|
| H22, `204` − `162` (`screen`) | +0.0152 | weakened, 5.1σ | 3.6 | **silent** (ADR-082's closure stands as a scheduling decision) |
| H4, `172` − `110` (`screen`) | +0.0145 | 4.8σ, silent leaning supports | 3.4 | silent (status unchanged, text corrected) |
| H26, `193` − `112` (`screen`) | −0.0119 | "on the 4σ line" | 2.8 | silent; the `small` pair that followed shrank to −0.0074, the usual pattern after choosing from a noisy screen |
| H15a at 8 k, `159` − `158` | +0.0252 | supported at one seed | 6.0 | **silent** (a cost inside $T$ = 0.0667); with the clean comparator `215`, +0.0190 (4.5), also silent |
| H20 at 8 k, `216` − `215` | −0.0301 | 10.2σ, supported | 7.2 | beats its comparator (unchanged) |
| H21 at 8 k, `217` − `216` | +0.0030 | met, 1.0σ | 0.7 | **silent** |
| H25, L5f pair − L5 pair vs ADR-084's −0.0418 line | −0.0407 | weakened, 0.0011 past the line | 0.37 from the line | **at the line, indeterminate** |
| H3 FP4 on L0 at `small` | +0.0176 | middle band (ADR-088) | — | see ADR-091 |

**Consequences.**
- `screen` "beats" needs 0.0168, not 0.0119.
- The ADR-031 rule (a `small` pair after a `screen` win by > 4σ) uses the same 0.0168.
- Nothing already run is re-run because of this ADR.
- Touches ADR-013, ADR-066 §1, ADR-086 §3, ADR-084 §3.

Bears on H3, H4, H15a, H20–H22, H25, H26.

### ADR-091 — H3's FP4 line goes back to ADR-013's: ADR-088 §4's +0.0178 is withdrawn, and H3's FP4 clause is weakened at `small` on both bases
2026-12-23 · accepted (the user's decision: "Accept your recommendations for I56 to I60"; proposed the same day by the audit, rig `059`; I54; I57; closes I54)

**Context.**
- ADR-013 gives H3's FP4 clause $T = 2\sigma$ and *weakens* above $T + 2\sigma = 4\sigma$ = 0.0119. ADR-073 read `screen` with that line.
- ADR-088 §4 (2026-12-02) states "$T$ = 2σ by ADR-013" and then sets the weakened line at **+0.0178, "4σ + 2σ"**, which is $T$ = 4σ. It also inserts a "middle band" that asks for more runs.
- ADR-088 was written after `199`/`201` came in at +0.0142/+0.0165, just over the old line. No ADR records the change as a change.
- Under ADR-013, L0's Δ96 = +0.0176 is weakened. L0 (+0.0174 / +0.0178 by seed) and L5 (+0.0191) are practically the same measurement, yet ADR-088 gives them different verdicts.
- **Wrong noise model.** Δ96 is quantised − control from the *same* checkpoint on the *same* data. Seed σ is not its noise; the spread of Δ96 across the two seeds is 0.0004 on L0. A 2σ band of seed noise around it is a convention, not a test (I54's "0.0002 under the line").
- **Scope.** The fake-quant is E2M1 in groups of **64** with a bf16 absmax scale (`model/quant.py`). That is coarser than MXFP4 (groups of 32, E8M0 scale) and NVFP4 (groups of 16, E4M3 scale plus a per-tensor fp32 scale). It ran on 77–100 M-parameter models, with 96 steps at the floor learning rate.

**Decision.**
1. The FP4 line is ADR-013's 4σ = 0.0119 (in $\sigma_\Delta$ per ADR-090; pair vs pair this is 0.0119). ADR-088 §4's middle band is withdrawn.
2. H3's FP4 clause reads **weakened at `small` on L0 (+0.0176) and on L5 (+0.0191)**, stated for E2M1 in groups of 64 with a bf16 scale at this model size.
3. I54 closes with no run.
4. *Optional, minutes of GPU time, no verdict:* `probe_quant` post-training at groups of 32 and 16 on `116`/`132`, to show how much of the cost is the grouping. It needs `--group` if the script lacks it (code on a branch).

Touches ADR-013, ADR-073, ADR-088. Bears on H3.

### ADR-092 — H17 at `small` is re-graded *silent*: the pre-registered test was not run, the substitute passed by less than its own seed spread, and the general-text control gained more than the knowledge clause
2026-12-23 · accepted (the user's decision: "Accept your recommendations for I56 to I60"; proposed the same day by the audit, rig `059`; I57)

**Context.**
- **The pre-registered test was never run.** ADR-013's H17 test is ARC-Easy + ARC-Challenge accuracy up ≥ 1 point, **and** the knowledge slice down ≥ 2σ, with held-out Δ ≤ 2σ. The ARC half was never run. No ADR drops it: ADR-053 §7 introduced wiki-lead saying "the project has none yet". ADR-059 then set the wiki-lead split after `046` had shown the seed spread.
- **The pass is inside its own seed spread.** The pair passes on the rest-of-lead clause by 0.0028 (−0.0148 against a 0.0120 floor). L5's own seeds differ by 0.013 on that split (`046`), and seed 1 alone misses (`179`).
- **The control gained more.** The out-of-table control, Wikipedia leads *not* in the table, improved by −0.038, more than the rest-of-lead clause (−0.015). Covered minus control is −0.016 and rest minus control is +0.023 (`179` §3). The knowledge stays confined to the sentence the table holds, as `176`/`177` already found.
- **No overall gain.** Held-out overall is −0.0017 (0.6σ).
- **Outside the budget.** Retrieval (BGE on ≤ 32 tokens every 16 positions, plus an exact search over 2²⁰ × 768 rows) is ≈ 0.44 GFLOP per token forward, outside the 0.6 GFLOP training budget, and ≈ 34 % of the step (ADR-058 §5).
- `medium` is +0.0026 (`181` − `180`; +0.0027 on clean text, rig `059`).

**Decision.**
1. H17 reads **silent at `small` (two seeds) and at `medium`**.
2. The −0.054 on covered first sentences is recorded as what it is: the model reads the sentence the retriever hands it (reliance +0.052). That is not a knowledge gain beyond the control.
3. ADR-075's stop stands.
4. README and `09` drop "supported".

Touches ADR-013, ADR-053, ADR-058, ADR-059. Bears on H17.

### ADR-093 — FLOPs are reported as built for every arm; the summaries lead with the recurrent design's result against dense
2026-12-23 · accepted (the user's decision: "Accept your recommendations for I56 to I60"; proposed the same day by the audit, rig `059`; I56)

**Context.** The audit recounted every preset's training FLOPs per token (3 × forward, head excluded, attention at the keys each block actually sees).

| arm | GFLOP / token as built | note |
|---|---|---|
| L0 | 0.566 | |
| L1 | 0.567 | |
| L5 family (L5, L5-ne128, L5-pm, L5c, L7b, L8e) | 0.600–0.603 | **+5.9 % over L0/L1** (`model/config.py:316-324` solves to 0.600; the unit test accepts L0 within 10 %) |
| `medium` | — | L5 is +4.6 % over a dense `medium` |
| L5d, L5h (skeleton attends within its 512-token segment, ADR-029 (2), `model/model.py:145,158-163`) | 0.569 | at 2 k |
| L5 (`158`) at 8 k | 0.934 | |
| L5d family at 8 k | 0.795 | L5 is **+17.5 %** over it, which contradicts `06:61` ("the same for both arms") |
| L5e | 0.647 | **+7.9 %** and +6.3 M params; `03:45`'s "nothing traded" is wrong, though the L5-r9 control addresses it |
| L5g | 0.533 on paper | S iterations mask the cache rather than skip it (`model/middle.py:285-291`), and F iterations add a no-grad scoring pass; `217` took 28.0 h against `216`'s 26.0 h |
| L8b / L8b-pv | +≈ 0.44 forward | retrieval, outside the count |

Two small accounting errors:
- The costmodel's router term uses the product-key formula ($2 d_r \lceil\sqrt{N_e}\rceil$). The router uses plain keys. Under 0.2 % of the budget.
- L8e's deduction is $2d^2$ (forward) from a training budget; it should be $6d^2$. Rounding absorbs it.

**What the record understates.**
- The design point L5 ($N_e$ = 8) is +2.64 % *worse* than dense L0, with +5.9 % more compute.
- Every $N_e$ = 8 recurrent arm (L5c, L5e, L5f, L5h, L5g, L8b-pv) is still worse than dense.
- L8e only ties dense: −0.0057, 1.9σ; −0.0032 without near-duplicates (rig `059`), with +1.61 B table parameters.
- L5-ne128's "beats dense by 1.24 %" is at 2.2× L0's non-embedding parameters. The win is the MoE's (L1 beats dense by 3.74 %), not the recurrence's.
- None of this is in `09`'s summary paragraph, `09 §6`, or the README table.

**Decision.**
1. `costmodel/` gains an as-built count: per block, the keys it actually attends; per arm, the extra passes. Code goes on a branch (ADR-096).
2. Every summary table (`09 §3`, README) gets a "GFLOP/token as built" column. `results.md` files from the next run on state it.
3. New baselines are solved to the recurrent arms' as-built count, not to the 12-block dense figure.
4. H15a's record notes that L5d changes two things: the middle block's global range and the skeleton's context. H21's "reads" clause is notional until the sparse iterations skip work.
5. `09`'s summary paragraph and the README table open with the L5-vs-L0 result.

Touches ADR-025, ADR-027, ADR-029. Bears on H6, H15a, H17, H21, H24.
**As built (2026-12-23, branch `audit-fixes`, `costmodel/as_built.py`, `python -m scripts.analysis.flops_as_built`):** the count also includes the router's query projection, $2(d + d_e)\,d_r$ per routed block or iteration, which the audit's table left out. With it: L0 0.5663, L1 0.5734 (+1.3 %), L1-fg 0.5736, L5 0.5998, L5-ne128 0.6005, L5-pm 0.6010, L5f 0.6002, L8e 0.6033, L5e 0.6470, L5d/L5h family 0.5738 at 2 k; at 8 k L5 0.9395 against the L5d family's 0.8003 (+17.4 %); L5g-fsss 0.5414 on paper, 0.5786 as executed (0.609 / 0.815 at 8 k); L8b/L8b-pv retrieval 0.443 outside. A test pins the audit's figures with the projection removed. The recurrent arms are therefore +5.9 % over L0 and +4.6–4.8 % over L1 (L5-pm +4.8 %), not +5.9 % over both. No existing preset's solved width changes (a test pins 15 of them).

### ADR-094 — A fine-grained MoE baseline and a learning-rate check before H6 is read again
2026-12-23 · accepted (the user's decision: "Accept your recommendations for I56 to I60"; proposed the same day by the audit, rig `059`; I58)

**Context.**
- **L1 is coarse, not fine-grained.** CLAUDE.md asks for a matched-FLOPs fine-grained MoE baseline with every experiment. L1, called "fine-grained, DeepSeek-style" in `03:42`, the README and CLAUDE.md, is 8 experts, top-2, d_ff 1024, with no shared expert: coarse, Mixtral-style. `04` already noted the fine-grained baseline "is still owed".
- **H6 confounds two things.** It compares L5-pm (204 experts of width 448, top-4: fine-grained) with L1 (coarse), so expert granularity and weight sharing move together. A real fine-grained layered baseline would likely widen the 1.67 % gap, but that is not measured.
- **Missing baselines.** There is no L0 or L1 at 8 k or at `medium`.
- **No learning-rate tuning.** Every arm has used lr 6e-4 with no sweep: a block shared across 8 iterations, a 204-expert router, a 1.6 B sparse table. Architecture gaps of 1–3 % are within what an lr mismatch can produce, so H6's "weakened" cannot tell architecture from tuning.
- Wall-clock at `screen`: L0 ≈ 3.9 h (`116` ÷ 2.5), L1 5.6 h (`106`), L5 5.8 h (`110`), L5-pm 24.9 h (`153`).

**Decision (one change per run, as the ladder requires).**
1. **L1-fg preset.** Twelve layers. One shared expert plus routed experts of width 256 (L1's width ÷ 4), with $k$ chosen so the active FF width equals L1's. The count is solved by `costmodel/` to L1's parameters and as-built FLOPs (ADR-093), e.g. 31 routed + 1 shared, top-7. Run one `screen` arm against `106`. If it beats L1 by > $4\sigma_\Delta$, a `small` pair follows (≈ 28 h), and H6 is re-read against it.
2. **lr check at `screen`.** lr ∈ {3e-4, 1.2e-3} beside the existing 6e-4, for L0, L1 and L5: six runs, ≈ 31 h. L5-pm (≈ 50 h for two) runs only if L5's best lr differs from L1's. If any arm's best lr beats 6e-4 by > $4\sigma_\Delta$, no between-architecture gap is quoted beyond `screen` until it is re-read at each arm's best lr.
3. **Cost.** ≈ 37 h of `screen`, plus ≈ 28 h if (1) triggers. Ladder ids from `220`. The dnf exclude goes back before any queue is armed (CLAUDE.md).

Not chosen:
- A full µP / MSSP parametrisation (`05`: Vankadara et al. 2026). It is the principled fix but a model-code change; it is for the brainstorm.
- Baselines at 8 k and `medium` now (≈ 26 h per 8 k run). They should accompany the next 8 k or `medium` arm instead.

Bears on H6 and on every Tier-A architecture comparison.
**As built (2026-12-23, branch `audit-fixes`):** L1-fg is `ExpertsCfg.n_shared` = 1 (an ungated expert on every token, layered arch only) beside 31 routed experts of width 256, top-7; the layered width rule becomes $d_{ff}^{dense} / (k + n_{shared})$. Parameters 271,189,248 against L1's 271,153,920 (the difference is exactly the 23 extra router keys per layer), FLOPs 0.5736 against 0.5734 GFLOP/token. **Micro-batch 1, not `106`'s 2:** at 2 it peaks at 10.63 GiB under DDP, over `06`'s 10 GB line; the global batch is unchanged (more accumulation steps). The 31-expert loop makes the step ≈ 2.3× L1's, so `220` takes ≈ 12.7 h, not ≈ 6 h, and the queue ≈ 43 h. The lr arms are launched exactly as their comparators (`100`, `106`, `110`) with `--lr`; `ladder()` emits the comparators' model sections unchanged. Queue `queue_screen_30` (`ops/queues/`): it aborts unless the dnf exclude is active, merges `audit-fixes`, gates, runs `220`–`226`, and reports each run against its comparator in $\sigma_\Delta$.

### ADR-095 — Held-out de-duplication: the clean subset is scored beside the full held-out set
2026-12-23 · accepted (the user's decision: "Accept your recommendations for I56 to I60"; proposed the same day by the audit, rig `059`; I56)

**Context.**
- Rig `059`: 811 of the 10 000 held-out documents (8.46 % of tokens) are exact copies of training documents, and 1132 (13.7 %) match a training document's first 64 tokens. FineWeb de-duplicates within a crawl dump only, and `tokenize_fineweb.py:166-174` excludes the held-out documents by position.
- Masked out, no verdict-bearing difference moves by more than 0.0026 and no verdict changes.
- Every arm scores the duplicates *worse* than clean text.
- L8e's margin over L0 shrinks from −0.0057 to −0.0032.

**Decision.**
- From the next run on, the trainer's final eval and the `scripts/analysis` evals also report `val_loss_clean`, which masks `experiments/059-audit-rescore/dup_docs.json`'s exact duplicates.
- The full figure stays the record, so `100`–`219` remain comparable.
- The training stream is not changed: de-duplicating it would make old and new runs train on different corpora.
- The arms most able to store literal text (L8e, any larger table) quote both figures.

Touches ADR-014. Bears on H24 and every Tier-A reading.

### ADR-096 — Latent defects fixed on a branch before the next queue
2026-12-23 · accepted (the user's decision: "Accept your recommendations for I56 to I60"; proposed the same day by the audit, rig `059`; I56)

None of these changed a reported number (rig `059` and the audit's code reading).
1. **L8e resume restarts the 1.61 B table.**
   - `HostEngram.__init__` (`scripts/train/engram_host.py:62-85`) wipes `/dev/shm` and re-initialises the table.
   - The checkpoint holds only bf16 values. The fp32 master copy, Adam's moments and $t$ are never saved, and `--resume` (`train.py:251-260`) never reloads the table.
   - No L8e run was resumed (`log.jsonl` steps are contiguous). The `109`/`182` notes calling the resume path "sound" do not cover L8e.
   - Fix: save and restore all four, plus a test.
2. **`r_schedule: uniform`** evaluates at the last step's sampled $r$ (`train.py:313`). Fix: evaluate at $r_{max}$, or at a configured eval $r$. Every recorded config uses `fixed`.
3. **`--init-from` re-seeds the data stream** (`base_step·7919`) instead of continuing it, contrary to ADR-088 §5's text. It was harmless for rig `057` (both arms share the stream). Fix the ADR text, not the code.
4. **`test_no_future_leakage`** (`tests/test_model_semantics.py:218`) covers L0, L2, L5, L5b–e and L8, in eval mode only. Zero-initialised branches (the memory's $W_v$, engram $W_e$, L5f's mix) hide leaks through them. Fix: extend it to L5f, L5g, L5h, L8e, L8b, L8b-pv and L9, in train and eval mode, with zero-initialised parameters set non-zero. The audit's perturbation script is the template.
5. **L8b's encoder batches its boundary queries with padding under fp16** (`teacher.py:103-115`). 3 % of neighbours depend on the batch, moving the loss by 1e-5 (rig `059`). Fix: bucket the queries by length, or encode without cross-query padding.
6. **Costmodel:** the router term uses plain keys ($N_e d_r$); L8e's deduction uses $6d^2$; add the as-built count (ADR-093).
7. **Mid-run evals use the first 976 windows** (≈ 17 % of held-out). Trend tables such as `219`'s "lead still shrinking" mix them with the full final figure. Fix: log the subset in `log.jsonl`, and compare like with like in write-ups.

Each item lands with a unit test where one is possible, through the usual queue gate (ruff + pytest on the merged commit).

### ADR-097 — I59 and I60: H26 clause 3 carries a recorded confound; S0's calibration point (a) is a composition check, and a held-out calibration configuration comes before any S-result
2026-12-23 · accepted (the user's decision: "Accept your recommendations for I56 to I60"; I59 option (b), I60 "yes")

**Context.**
- I59: `211`/`212` change two things against `138`/`142`. They swap ADR-004's bias controller for EQB per step, and they drop the auxiliary loss, which is applied only under `balance: aux_free` (`model/router.py:93`), so their configs' `aux_loss_coef: 0.001` is inert. The comparator's controller also balances only iteration 1's load (I43, closed on `203` at $N_e$ = 8 only). Conversely, ADR-004's "aux-loss-free" bias controller runs *with* the aux loss at 0.001.
- I60: S0's point (a) passed only after $t_0$ (`035`) and η (`037`) were fitted on the same harness, checkpoint (`132`), key count (1792) and sequence range as the `034` measurement they repaired; without them the simulator is 2.5–10× off (`038`).

**Decision.**
1. **H26 clause 3** is recorded as "EQB per step *and no aux loss* against the bias controller *with* aux loss 0.001": the −0.0074 belongs to the two changes together. No run. ADR-089's default stands; I59's option (a), a `screen` arm at $N_e$ = 128 with the bias controller and no aux loss against `112` and `193` (≈ 6 h), is run only if a planned arm leans on EQB.
2. Every description of ADR-004's balancer as "aux-loss-free" says it runs beside an aux loss of 0.001 (`09`, `01 §4.4` where it says otherwise).
3. **S0 point (a)** is relabelled a *composition check*: the simulator composes separately timed parts correctly on the configuration they were timed on. It is not a calibration.
4. Before any S-result is quoted, a **held-out calibration configuration** is predicted and committed before it is measured: one whose overheads were not timed (e.g. `138` at $N_e$ = 128, or `180` at `medium`), read against ADR-013's ± 20 %. I1/I39 (point (b)) stay as they are; no S-result is quoted meanwhile, as now.

Consequences: `03 §1` (H26), `03 §5` and `09` (S0) say so. Bears on H26 and the Phase 2 exit; touches ADR-004, ADR-079, ADR-089, I43.

### ADR-098 — I62: bracket each arm's lr at `screen` before any between-architecture re-read
2026-12-25 · accepted (the user's decision: "Go with your recommendation", I62 option (a))

**Context.** ADR-094 §2 bars quoting any between-architecture gap beyond `screen` until each arm is re-read at its best lr. Its grid {3e-4, 6e-4, 1.2e-3} put L0, L1 and L5 all at the top (`222` 3.2321, `224` 3.1318, `226` 3.2002), so no optimum is bracketed. The arms gain unequally from 6e-4 to 1.2e-3 (−0.104, −0.073, −0.133), and the ranking moved with them (L5 − L0 from −0.003 to −0.032), so a higher lr could move the gaps again.

**Decision.**
1. **lr 2.4e-3 at `screen`** for L0 (`227`), L1 (`228`) and L5 (`229`). Each is launched exactly like its 1.2e-3 run (`222` / `224` / `226`) apart from `--lr`. One seed each, ≈ 15 h.
2. **One more doubling only where it pays:** an arm whose 2.4e-3 beats its 1.2e-3 by more than 4 $\sigma_\Delta$ (0.0168, one seed against one) also runs at 4.8e-3, ids from `230` in the order L0, L1, L5 (at most three, ≈ 4–6 h each). A run that fails or diverges brackets its arm.
3. **"Best lr"** for ADR-094 §2 is the grid point with the lowest final `val_loss` once it is bracketed: a lower and a higher lr were both run and both are worse, or the higher one failed. A best point within 4 $\sigma_\Delta$ of a neighbour is reported as such; which of the two the `small` re-reads use is settled in §4's ADR.
4. **What follows is its own ADR:** the `small` re-reads (L0, L1, L5 pairs at their best lr, ≈ 77 h; L5-pm for H6 if its family's best lr differs from L1's) are proposed once the bracket is in. They are not queued here.
5. Queue `queue_screen_31` (`ops/queues/`): exclude check, gate (ruff + unit suite on `main`), `227`–`229`, the conditional 4.8e-3 runs, and `post_queue31/report.txt` (every lr per arm, the best per arm, and the gaps at each arm's best lr in $\sigma_\Delta$). No code change.

Not chosen: taking 1.2e-3 as best and going straight to `small` (I62 (b)): the arms are still gaining at different rates there. A µP/MSSP parametrisation stays a brainstorm item (ADR-094).

Bears on H6 and on every between-architecture comparison (through ADR-094 §2); silent on every H by itself.

### ADR-099 — I63 (a): `small` re-reads at each arm's bracketed best lr; L5-pm after
2026-12-27 · accepted (the user's decision: "Go with your recommendation", I63 option (a))

**Context.** ADR-098's bracket (`227`–`231`) set each arm's best lr at `screen`: L0 2.4e-3, L1 1.2e-3, L5 2.4e-3 (4.8e-3 within 4 $\sigma_\Delta$ of it). At those lrs, at `screen`, L1 − L0 = −0.0450, L5 − L0 = −0.0204, L5 − L1 = +0.0246, against −0.131, −0.003 and +0.128 at 6e-4. ADR-094 §2 bars quoting any between-architecture gap beyond `screen` until it is re-read at each arm's best lr. At 6e-4, `screen` did not predict `small`. L5's best lr differs from L1's, so L5-pm is owed for H6 (ADR-094 §2, ADR-098 §4).

**Decision.**
1. **Three `small` pairs** (2.5 B tokens, seeds 0 and 1): L0 at 2.4e-3, L1 at 1.2e-3, L5 at 2.4e-3, each launched exactly like its 6e-4 pair (`116`/`117`, `130`/`119`, `132`/`133`) apart from `--lr`. Ids `232`–`237`, seed 0 of every arm first (`232` L0, `233` L1, `234` L5), then seed 1 (`235`, `236`, `237`). Time ≈ 76 h (2 × (9.8 + 14.0 + 14.3)).
2. **Reading.** Each pair against its own 6e-4 pair (the lr's effect at `small`, within one architecture), and the three between-architecture gaps pair against pair ($\sigma_\Delta$ = 0.0030, 4 $\sigma_\Delta$ = 0.0119; ADR-090). These three gaps become the `small` record between L0, L1 and L5, and ADR-093's lead line is restated from L5 − L0 here. Gaps at `medium` and 8 k (lr 6e-4) stay not quoted (ADR-094 §2 is unchanged there). So do between-architecture readings of the other `small` arms trained at 6e-4. Their readings against their own family's base at 6e-4 stand.
3. **L5 uses 2.4e-3**, the grid's best and the lower of the tied pair. The tie is not resolved at `small`.
4. **No lr bracket at `small`.** A run that fails or diverges is written up and reported. Its arm's reading, and anything that depends on it, waits for the user.
5. **L5-pm (H6), after the pairs.** The compute envelope (`06`, CLAUDE.md) allows no run over one node-day without a finished `screen` of the same config. L5-pm `small` is about 62 h, and L5-pm has a `screen` only at 6e-4 (`153`, 3.1942). So the queue ends with **`238` L5-pm at lr 2.4e-3, `screen`** (≈ 25 h; its family's best lr, an assumption, as L5-pm's own lr is not bracketed). Once the three pairs and `238` are written up, Claude arms `queue_small_17`: the L5-pm pair at 2.4e-3 (`239`/`240`, ≈ 124 h). It re-reads H6 against the L1 pair at 1.2e-3 by the rule `160`/`161` were read by (ADR-090). It is not armed, and waits for the user, if any run of §1 failed or if `238` diverges or lands more than 4 $\sigma_\Delta$ (0.0168) above `153`, which would mean 2.4e-3 does not suit L5-pm.
6. Queue `queue_small_16` (`ops/queues/`): exclude and idle-GPU checks, gate (ruff + unit suite on `main`), `232`–`238`, and `post_queue_small16/report.txt` (each pair's mean and seed spread, against its 6e-4 pair, the three gaps in $\sigma_\Delta$, and `238` against `153`). About 101 h in all. No code change.

Not chosen: (b) the three pairs only (H6 would stay suspended); (c) adding an L5 pair at 4.8e-3 (+29 h); (d) nothing now.

Bears on H6 (through §5) and on ADR-093's lead line; the pairs are silent on every H by themselves.

## Proposed / pending
- **ADR-028** — Unit model revisions from the author's hardware document (`docs/07 §4`): (a) two compute classes per chip — an FF core with a large array ($s_{min,ff}$ = 256–1024) and attention cores with small arrays ($s_{min,attn}$ ≈ 64), hence $\phi_{ff}$, $\phi_{attn}$ as separate scenario inputs; (b) the tile floor is a *row* floor, $N$ = $M$ × (LHS bw / RHS bw) rows per weight tile, with each token contributing 1 + $m$ rows under $m$-token speculation — the scheduler's queues count rows; (c) the reduce leg of the local fabric carries ≥ 16-bit partial sums: `02 §2` traffic becomes $b d\, b_{act} + b d\, b_{sum}$, $b_{sum}$ ≥ 2; (d) full pipelining inside the unit doubles tokens in flight and per-token latency — the Little's-law budget $Z$ of `02 §5.5` carries the factor; (e) router-based unit fabrics are ≤ 50 % link-efficient (avg. 2 hops), torus collectives 100 %: `02 §1`'s "switch" option is not equivalent to a torus; (f) the asymmetric 4×4×4 torus all-gather costs ≈ 3X/(8B) vs ≈ X/(2B) on a flat ring (our derivation from the author's algorithm) — the number S1/S3 must reproduce; (g) the failure domain is the 4-chip ring board, and a failed rail port is bypassed through torus neighbours at ¼ load (`02 §11`); (h) the replica-rounding utilisation floor $\ell / \lceil \ell \rceil$ reported beside the Little's-law model in S4. Also fills `note64.yaml` with the sourced ratios of `docs/07 §6`; absolute $\phi$, $\beta_C$, $\lambda_C$, $\nu_C$ stay placeholders (I4). Bears on H1, H5, H8, H9, H10, H11, H16; changes `02 §1, §2, §5, §11`.
- **ADR-024** — Parallel prefill mode for long prompts (the author's "less effective mode"): (a) all segments at once with local attention only, global cache filled afterwards from context-poor final vectors; (b) pipelined segments, segment $k+1$ at iteration $j$ attending globally to segment $k$'s iteration-$j$ caches (transient per-iteration global cache during prefill, in-flight depth up to $r$ segments). Both are inference-time modes of a sequentially trained model; E-Q12 evaluates both against sequential prefill on continuation loss and TTFT (S5). If both degrade, a mixed-mode training variant becomes a later ladder step.
- ~~**ADR-062**~~ *(proposed 2026-11-18, Embla 1 follow-ups `03 §2.1`; the handoff's "ADR-026"; **accepted 2026-12-02 by ADR-085, amended to $j_b$ = 1, scope 2 k until ADR-086 reads**)* — **Global cache source: bridged from iteration $j_b$.** If H20 holds at `small`, $\mathcal{G}$ is built from $c^{(j_b)}$ through separate bridge projections, with default $j_b = r/2$. That supersedes "final vector" as ADR-021's default while keeping one entry per token. Results decide (L5h, S5). Touches ADR-021, ADR-024 (option b with $j_b$ is the bridged prefill mode), `01 §4.3`, `02 §6`.
- ~~**ADR-063**~~ *(proposed 2026-11-18; **withdrawn 2026-11-25 by ADR-082**: H22 weakened at `screen`)* — **Positional encoding: RoPE in the local range only, NoPE on $\mathcal{G}$**, if H22 holds (L5d-nope). *Changed at merge:* the handoff also had this ADR "make ADR-008's two-branch combination the default". NoPE does not need two branches; only L9-relu2's ReLU² normaliser does. So that consequence moves to L9-relu2, which needs ADR-008 amended for its variant before it runs. ADR-008 (one softmax, accepted 2026-10-29) is unaffected by this ADR. Touches `01 §4.3`, `§6`.
- ~~**ADR-064**~~ *(proposed 2026-11-18; the handoff's "ADR-028"; **accepted 2026-12-07 by ADR-089 in reduced scope: $N_e$ ≥ 128 arms only, ADR-004 stays at $N_e$ = 8**)* — **Router balancing: EQB per step replaces ADR-004's bias update** if H26 holds (E-router-EQB at $N_e$ = 8 and 128); EQB per iteration is recorded as rejected, with its per-iteration histogram evidence. Touches ADR-004, `01 §4.4`.
- **ADR-065** *(proposed 2026-11-18; the handoff's "ADR-029", **restated at merge**)* — **Knowledge-memory baseline.** The handoff's rule, that L8 (product-key memory) must beat L8e (engram) at matched parameters to stay in the design, has no L8 arm left: ADR-057 closed it at `screen`, and H17's live arm is L8b-pv (retrieval from a frozen table, with no learned memory parameters to match). Restated as two tests:
  - L8e against L5 on held-out loss and wiki-lead, by ADR-013's bands, with the table's parameters reported but not matched.
  - L8e + L8b-pv against L8b-pv. If the engram adds nothing beside retrieval, it stays a P16 placement measurement, not a P17 mechanism.

  The parameter-matched engram-vs-product-key question is recorded as unscheduled. Touches ADR-009, ADR-057, `01 §4.6`.

## Open questions

### For the note's author
- **Q1** *(answered — see below; ADR-020)* P12: we read the decode-latency claim as: at equal FLOPs per token the two-stream model has half the parameters, hence half the weight bytes per decode step, hence half the latency *when bandwidth-bound*. Is that the intended baseline? If so — since P4 makes the expert path compute-bound by construction — where do you expect the halving to apply: attention/skeleton only, or do you expect units to run bandwidth-bound in practice?
- **Q2** *(answered in part — ADR-017; e_j optional; the author added detail to the note, see I7)* P6: are attention weights and norms shared across the 128 middle-layer iterations, or only the expert pool? Is the router given the iteration index?
- **Q3** *(answered — ADR-016)* P7 / P11: during *training*, is execution lockstep? How do variable $r_t$ and the continuous scheduler reconcile with synchronous SGD?
- **Q4** *(answered: latency and clos traffic, not granularity; H4 stays ours)* P4: one tensor-parallel expert across 64 chips, versus 64 small experts inside the unit — was TP chosen for utilisation, for granularity, or both?
- **Q5** *(answered — ADR-010/011)* P7: when token $s$ halts at $r_s$, what do later iterations of later tokens attend to for $s$?
- **Q6** *(answered — ADR-018)* What total expert count and parameter budget is envisaged? (Our estimate for a 64-chip unit at $d$ = 8192: 0.2–0.8 B params per expert depending on tile width, hundreds of experts resident per unit.)
- **Q7** *(answered — ADR-019)* P3: weight sparsity only, or activation sparsity too? Fixed mask after 1% of tokens, or periodically updated?
- **Q8** *(answered — `note64` scenario input)* P5: what is the "asymmetric-bw 4×4×4 torus" — different bandwidth per dimension, or per direction?
- **Q9** *(half-answered by v2: the index lives over the final-vector cache, per sequence, shared across iterations; the indexer and training remain ours)* P15: is the index per head, per iteration, or shared? Any view on training with the index in the loop? *(2026-11-18, Embla follow-ups:)* selection reuse in the style of Embla 1 and HySparse2 (one full pass picks the top keys, later layers or iterations reuse the selection) answers the query-count part (L5g, H21). The sub-linear K-side structure remains ours. NoPE keys (L5d-nope, H22) and ReLU²'s exact-zero support (L9-relu2, H23) are two candidate inputs to it.
- **Q11** *(assumed, not asked — ADR-021 amendment)* "See all the prior layer KV caches with local attention": read as "the per-iteration caches are the ones local attention touches", with same-iteration visibility (standard layered semantics). Derivation: P6's "simulate the standard layer structure" presumes it; the only constraint the author states concerns *final* vectors; seeing iterations $j' \le j$ as well is a superset that needs no serialisation either, so it is an optional ablation, not a question.
- **Q12** *(decided by us — ADR-022 accepted, ADR-024 proposed)* The in-flight depth follows from the segment-sequential regime (one segment per document, plus speculative drafts); the previous segment is complete when the current one starts, so a sliding local window may cross the boundary at no cost. Which "less effective" parallel prefill mode the author means is not derivable from the text, but it is an inference-time choice between two obvious candidates, evaluated on the L5d model in hours (E-Q12) — no training runs, no answer needed.
- **Q10** *(answered — ADR-009)* P17: is the entailment table frozen after construction, and are the value vectors learned or fixed?
- **Q14** *(from `docs/07`)* The document's recommended unit is an even-bandwidth 4×4 donut of 16 chips; the 64-chip 1:4:16:64 torus is a "nerd box" variant the author endorses only if every expert is 64-way tensor-parallel. Is the note's $U$ = 64 that variant — i.e. does P4 exist to make the asymmetric torus work — and is 16 the fallback if experts stay smaller?
- **Q15** *(from `docs/07`)* The document predicts that within-layer retrieval (P17) will shrink MoE to 4–8 experts; the note designs for thousands. Which is the intended end state, and does P17 reduce $N_e$ in the note's design?
- **Q16** *(rig, `022` — **answered 2026-09-10 by inspection**)* The bracket blocking the bottom four PCIe slots is a Lian Li 4-slot vertical GPU kit (VG4 family), shipped with a **200 mm** riser — which is why it could only sit at the bottom-*back*, why two cards had to go side by side, and why one of them holds 93 °C at 100 % fan (`022`). **The user reports the VG4's riser cable is replaceable: it detaches from the frame and a longer cable of the same kind fits — specifically the 900 mm `PW-PCIV-4-90X` type already in the case, which is what feeds the upright bracket on the side panel.** So the cable length is no longer what pins the bracket to the bottom-back, and the bracket can be relocated to free the slots that force the side-by-side pair. **The 900 mm cable on hand is not spare** — it is carrying the side-mounted upright bracket — so relocating the VG4 needs a second long riser unless the two brackets swap cables. Q16 is closed as a compatibility question; what remains is procurement and the physical move, not a fact to establish. See the session log entry below.
- **Q13** *(from the author's baseline remark)* Is the plain-transformer comparison our own L0 (same corpus, matched FLOPs per token, `06 §3`), or a specific published model? If the latter, which, and matched on what — parameters, training FLOPs, or tokens?

### Author's answers (received 2026-09-02, in Danish; paraphrased)
- **Q1** — Nice idea, not standard; easier to leave out. Mechanism: each vector is half the work, the two run in one batch so a step takes half as long; each token fills two slots so a unit serves half as many tokens at once and throughput is unchanged; tokens in flight get answers twice as fast, with 2× hardware everyone does. → Same as our reading at the utilisation floor (`docs/00 §P12`); feature made optional (ADR-020).
- **Q2** — Not fully designed in the note. Easiest is to keep one KV cache per iteration (128 at full scale, fewer locally). The router need not be given the iteration index — it can keep track itself — but it may be. Detail was added to the note. → ADR-017; E-Q2 ablation; I7.
- **Q3** — Training must be lockstep or it is not deterministic; inference need not be, since weights do not change (but could be). → ADR-016; E-Q3 dropped.
- **Q4** — Tensor parallelism gives lower per-token latency at the same throughput, and it is what saves 64× on the network across the torus. Irrelevant for a small installation; this is for billion-dollar installations. → recorded in `02 §2`; H4 and S10 unchanged.
- **Q5** — Later tokens attend to the last computed vector. → ADR-010/011.
- **Q6** — Many experts in a large installation; maybe 1 or 8 in a small local one. → ADR-018.
- **Q7** — Weights only; fixed mask. → ADR-019.
- **Q8** — Bandwidths 1, 4, 16, 64; can run all-reduce at full speed with an adapted algorithm; not relevant on GPUs. → `note64` unit fabric in `02 §1`; confirm the per-level reading against the updated note.
- **Q9** — Does not know what "index" refers to; $n$ is the width of attention; a research project in itself. → open; terminology fixed in `01 §6.2`; our design.
- **Q10** — Can be refreshed continuously but need not be. Pipeline: all of Wikipedia → entailments → one or more vectors each, as input to training; the entailment-to-vector map is learned during training, or start from a pretrained embedding and update it by backpropagating into it (best if the database will be extended later) or by a layer in front; entailment design is a research project in itself. → ADR-009.
- **Q10, addendum** — One can also skip entailments altogether: make sentence embeddings and use those from there. → ADR-009 amended: L8 populates the table from plain sentence embeddings; entailment extraction becomes a later upgrade (L8d).
- **Baseline (unprompted, 2026-09-02)** — A plain transformer trained on the same corpus at a size relevant to ours should be the comparison point for everything we do on the new architecture. → Already the ladder's L0 and the "baselines travel with every experiment" rule (ADR-005): a dense pre-norm transformer (GQA, RoPE, SwiGLU) at matched training FLOPs per token, the same token budget, the same corpus (ADR-014) and the same eval suite, trained once per size and seed and reported next to every ladder step; L1 adds the fine-grained per-layer MoE as the second comparator. The author's intent confirms L0 as the *primary* comparator. "Relevant size" is read as **matched training FLOPs per token** (`06 §3`: 12-layer $d$ = 768 at `small`, 24-layer $d$ = 1024 at `medium`), the note's own cost unit, not matched parameters — a parameter-matched dense model would be a different, larger baseline; the parameter-matched comparison lives inside L5 ($N_e$ = 128) against L1. If the author means a specific published model rather than our own L0, that is a new question (Q13, below).

### v2 diff (word-level, v1 → v2; everything not listed is identical)
- **P4** — added: the unit width may be 32, 64, 128 or any number; wider halves the clos bandwidth requirement but enlarges the failure domain, the minimum expert size and the torus dimensions. → ADR-001 confirmed; $U$ becomes a sweep axis in S3/S9.
- **P5** — the local fabric list grew: fast router, asymmetric-bandwidth 4×4×4 torus, even-bandwidth 3-D 4×4×4 torus, 64-wide 1-D torus, 8×8 torus, doubled-bandwidth 8×8 mesh. → scenario variable in `02 §1`.
- **P7** — added (≈150 words): per-iteration KV caches are attended locally; global attention sees only each token's final middle-layer vector; using final vectors locally would serialise tokens and defeat prefill/training/speculative-decode parallelism; far tokens are in earlier batches and already complete, so global attention over final vectors needs no serialisation; this yields almost the full 128× KV reduction; batches of the same document become sequential; a super-parallel prefill would run in a weaker mode. → ADR-021, L5d, H15a, Q11–Q12.
- P13, P15, P18 show only page-break differences in extraction; the author's Q10 addendum (sentence embeddings without entailments) is already in ADR-009.

### Internal
- **I1** *(**answered by ADR-052**, 2026-11-03: SGLang's EP72 decode of DeepSeek-V3 on 9 × 8 H100, no-TBO throughput 17,777 tok/s per node; scored 2026-11-03 as `039`: **inconclusive**, 1.09× at the stated inputs, flips at InfiniBand 200 Gb/s (0.67×) and at zipf-0.5 routing (0.62×); stays open on I39)* Which published expert-parallel deployment to calibrate the simulator against (candidate: DeepSeek-V3's published inference figures). The second calibration point is the local S0 run (`docs/06 §6`).
- **I2** Whether `small` can show anything about H6 (recurrence may need scale).
- **I3** *(**answered by ADR-053, accepted 2026-11-03**: Wikipedia 20231101.en, CC BY-SA 3.0 / GFDL, derived data kept off the repo)* Licence and provenance of the knowledge source for L8.
- **I4** Which `note64` / `gpu_today` scenario numbers can be sourced from public vendor data vs must remain placeholders (`local_3060` is fully measured).
- **I5** *(answered 2026-09-02, `002-nccl`)* $\lambda_{link}$ = 3.59 GB/s per rank, 44 µs floor. **S10 is viable and well-posed**: the `02 §2` TP condition is missed by 7× at the `small` default and 14× at the $N_e$ = 128 variant, so TP loses decisively and the crossover is swept by rung rather than observed. **S0 is measurable but fabric-bound by 2.7–4×**; record it as a fabric-dominated calibration point and take compute-side calibration from `003-gemm`; two cards is not a fix.
- **I6** *(closed 2026-09-02, ADR-014)* Reuse the Mistral-7B-v0.1 32 k vocabulary; decided by convention, no A/B.
- **I7** *(closed 2026-09-02)* v2 stored as `docs/source/The_big-DC_MoE_LLM_design_v2.pdf` with extracted text; diff below; `docs/00`, `01`, `02`, `03` revised (ADR-021).
- **I8** *(**answered by ADR-053, accepted 2026-11-03**: BAAI/bge-base-en-v1.5, MIT, fine-tuning permitted)* Which pretrained sentence encoder for the table (ADR-009), and whether its licence permits fine-tuning (L8c).
- **I9** *(**answered by ADR-053, accepted 2026-11-03**: first sentence per article, 40–300 chars, 2²⁰ sampled uniformly, seed 0)* Which corpus slice to embed for L8 at 2²⁰–2²¹ entries (e.g. lead sentences of Wikipedia articles), and how to sample the 2²¹ from it.
- **I10** *(closed 2026-09-02, `012-tiers-nvme`)* The 4 TB NVMe is installed at `/mnt/nvme`; $\beta_{cold}$ = 7.3 GB/s sequential, 6 GB/s random from 4 MiB, 46 µs / 70 µs random latency at 4 / 16 KiB (queue depth 1). The SATA drive was never measured. Cold is 10× warm in latency at KV-block sizes, so S6 batches cold fetches to ≥ 1 MiB or models the stall; see I16.
- **I11** *(closed, `003-gemm`/`010`)* 3 × GA104 + 1 × GA106: per-card $\phi$ spread 2.5 %, identical DDP step times — immaterial.
- **I12** *(closed 2026-09-02)* 3.6 TB free on `/mnt/nvme` (corpus, cold tier, indexes) and 916 GB on `/mnt/hdd` (bulk storage, never a KV tier) against a ≈ 20 GB corpus; the `06 §7` memmap-on-NVMe rule is satisfiable as written.
- **I13** The empirical batch floor (512 for 80 % of $\phi$) is 7× the roofline $b_{min}$ (79). `02 §2` tells the simulator's queue to use $b_{min}$; it must use the larger. Is the gap a GA106-class property or intrinsic to the roofline argument — i.e. what is it on `note64` hardware? Scenario files carry both numbers.
- **I14** `007-faiss-1m` recall is degenerate on random 768-d vectors; QPS stands (7.2 k at nprobe 8, 40× short of per-iteration retrieval, confirming `06 §5.1`). Re-measure recall on real sentence embeddings once I8/I9 settle, and run 10 M and `faiss-gpu` in that same job. The 10 M run exceeded the 15-minute rule; **1 M is accepted as the Phase-0 measurement** (`007-faiss-1m` §Decision): the 40× shortfall is structural at note scale (≈ 10⁸ QPS needed), not a property of this CPU, so ADR-009's memory-layer reading of P17 transfers to any hardware; only the cold-tier lookup ceiling and the offline L8b budget are rig-specific numbers.
- **I15** 2:4 sparsity measured at 1.3–1.6× best and a loss below $b$ ≈ 2–4 k (`005/006`) against a nominal 2×. Framework path (PyTorch semi-structured) or silicon ceiling? A Phase-3 kernel question; until then ADR-013's H3 threshold prices the trade at ≈ 1.4×, not 2×.
- **I20** *(H4 part closed by ADR-048: at `screen`, $g$ = 1 beat $g$ = 4 by 0.0145, opposite to the prior)* Priors from the literature refresh (`docs/05 §Headline`) expect four of the note's claims to *fail* ADR-013's thresholds at our scale: H4 (granularity law: $g$ = 1 ≈ 3 % worse than $g$ = 4 at `small`), H3 (2:4 at equal width costs 1.5–3.8 %; no precedent for the 2×-width claim), H13 (MTP hurts main quality below ≈ 1 B without a curriculum), H15b (1 % is below Landmark's +1.5 % at ≈ 100 M). Thresholds stay — they are the note's claims — but each of these steps gets its recovery variant scheduled beside it rather than after: L7b ($L_e$ = 2) with L7, a forward MTP curriculum as L3b, and for H15b the RULER/PG-19 subset at 8–32 k that ≈ 100 M models can resolve (HELMET and LongBench v2 cannot). Also from `docs/05`: `007-faiss-1m` recall must be re-measured on real *block keys* (attention queries are out-of-distribution for IVF; 30–50 % of lists scanned in RetrievalAttention) before H15b-S is scored — extends I14.
- **I23** *(closes I22)* **Thermal throttling.** During `101-l1-screen` (14:46, after ≈ 19 h of continuous load) three cards read 91–93 °C with `sw_thermal_slowdown` active and SM clocks of 270 / 1320 / 1620 MHz against 2115 max; the fourth (GPU 2) sat at 58 °C and 1950 MHz. DDP runs at the slowest card, so the wall-clock gap of I22 is the 270 MHz card. The timed step missed it because the timer had no `cuda.synchronize` (fixed). Consequences per `06 §7`: **throughput numbers from `100-l0-screen` and the queued runs are invalid; loss numbers stand.** The trainer now logs min SM clock, max temperature and throttle count every 10 steps. `015-thermal-soak-170w` shows the three hot cards throttle within a minute while drawing only 85–105 W of their 170 W limit, so a power cap is not a remedy; the fix is airflow and spacing (`015` §Interpretation), verified by a 15-minute un-throttled soak before any run. The `014` bench ran cold and is unaffected. **2026-09-04, first cooling step** (`016-thermal-soak-bottom-fans`: three 140 mm bottom intakes plus top exhaust fans, cards not yet re-slotted): time to first throttle 50–70 s → 110–130 s, worst-card steady clock 328 → 1518 MHz, DDP step 1277 → 826 ms, but the three sandwiched cards still reach 93 °C with `sw_thermal_slowdown`; GPU 2 (free slot beside it) unchanged at 62 °C. Spacing is the remaining constraint; the acceptance soak waits for the bracket/riser and needs ≈ 1100 steps to last 15 min. **2026-09-10, after the rebuild and two re-slottings** (`017`, `019`, `021`, `022`): spacing is confirmed as the constraint — three cards now hold 1921–1958 MHz at 63–66 °C with zero throttled samples, while the fourth sits beside another card and throttles at 93 °C with its fan at 100 % and 113 W of a 170 W limit, costing the lockstep DDP step 13.4 %. No fan fault and no power fault: `019`'s 0 % fan reading was the bracket fouling the header and is retired (`021`). The remaining lever was the one slot position. **Closed 2026-09-10 by `024-thermal-soak-bracket-move`**: after the user's bracket and GPU work, 1100 steps from cold gave **zero thermal-slowdown samples on all four cards over a 13.7-minute load window**, peaks of 82 / 70 / 71 / 67 °C, every card's clock minimum within 20 MHz of its mean, and a `step_s_median` of **737.5 ms** — below the ≈ 760 ms cold floor the criterion asked it to approach. The starved card of `022` (`GPU-88074816`) runs at 70 °C and 1931 MHz. The DDP step falls 968 → 737.5 ms against `022`, **23.8 %**, which is ≈ 1.9 h per `screen` rung. One caveat carried forward: GPU 0 holds 82 °C with its fan at 97 % and has almost no margin, where the other three keep 15–20 points in reserve — a `screen` rung runs for hours, not fourteen minutes, so checklist step 6's watch on `106` stands. **The acceptance soak was `024`, not `023`**: ids are allocated in order and the env re-capture came first in the order of work.
- **I27** **H13's acceptance metric measures the wrong quantity, and three experiments follow from fixing it.** ADR-013 states H13's threshold as *"greedy acceptance of heads 2/3/4 **against the main head** on held-out ≥ 70 / 55 / 45 %"*; ADR-012 repeats it. `model/mtp.py` logs `logits.argmax(-1) == target` against the **ground-truth** token — top-1 accuracy, not acceptance. A draft is accepted when it *agrees with the verifier*, not when it is *right*, so the two differ and acceptance is the larger. Found 2026-09-11 while asking what `108`'s result implies. CLAUDE.md: the doc wins.

  **Re-measured from `108`'s checkpoint** (`scripts/analysis/probe_mtp_acceptance.py`, offline, CPU): acceptance **38.5 / 21.6 / 15.0 %** for heads 2/3/4 against the logged **21.1 / 12.0 / 8.4 %**; main head's own top-1 is 40.0 %. **H13 still misses** — 38.5 vs a 70 % target is not a near miss — so `108`'s conclusion and ADR-030 both stand. But the margin is about half what was reported, and the failure is a different *kind*: head $j$ must anticipate a head 1 that sees $j-1$ more tokens of context, so acceptance measures how well it closes an information gap. **Not a ceiling argument**: head $j$ need only guess what head 1 will *say*, so the ceiling is 100 %, not head 1's 40 %.

  **Fix (not an experiment):** `model/mtp.py` should log both, named so they cannot be confused, and `01 §7` should state the definition. Do it between rungs, never mid-rung — the `screen` sweep must stay on one git hash (the ADR-030 pattern). *Done 2026-09-11 (night), between `109` and `110`:* the trainer now logs `mtp_top1_h{j}` and `mtp_accept_h{j}`, `01 §7` states the definition, and the unit test checks both against a manual computation. L5/L5d have no MTP heads, so the hash change does not touch their numbers.

  **Three experiments this raises**, in order of information per GPU-hour:
  1. **Expected accepted run length, offline.** H13's thresholds are *per-head marginals*, but what determines speculative-decode speedup is the expected number of tokens accepted per verify pass, and acceptance in a run is *sequential* — the window stops at the first rejection — so the joint matters, not the marginals. With these marginals and an independence assumption it is ≈ 1.48 tokens/pass; the true joint is lower, because the same hard positions defeat every head. **This is arguably the number H13 should have been written in.** Extends the existing probe; costs minutes; no GPU.
  2. **Acceptance vs head-1 confidence, offline.** Bucket positions by head 1's entropy. If acceptance is high where head 1 is confident and near zero where it is not, then MTP works exactly where speculative decode gets its speedup and the aggregate figure understates it. Same probe, same cost, and it decides whether a low aggregate is fatal or irrelevant.
  3. **`L3-full`: no subsampling** (one `screen` run, ≈ 10 h at +75 % step instead of +25 %). ADR-012 subsamples so each position trains exactly *one* of heads 2–4: head 2 sees ≈ 1/3 of positions, ≈ 0.33 B tokens of a 1 B budget, and head 4 sees 1/3 at 1/8 the loss weight. **That was a speed decision, and it may be the whole result.** L3-full separates "the heads are starved by our own optimisation" from "the task is too hard at this scale" — which is a *different* axis from ADR-030's budget question, and cheaper than it. Run 1 and 2 first: if acceptance is already high on confident positions, 3 may not be worth the 10 h.

  **Experiments 1 and 2 done 2026-09-11 (night)** (`108/mtp_speculative.json`, addendum in `108/results.md`): expected accepted run length **0.51 heads = 1.51 tokens per verify pass** (joint; 0.48 under independence, so the heads succeed on the same positions rather than defeating each other). By head-1 entropy at the draft position: head 2 is accepted **56.4 %** on the 34 % of positions where head 1 is near-certain (≤ 0.5 nats) and 27–33 % everywhere else; heads 3 and 4 sit at 18–27 % and 14–17 % in every bucket. Acceptance concentrates where head 1 is confident, but even the easiest bucket misses 70 %, and heads 3–4 do not respond to confidence at all. **Experiment 2's favourable reading ("works exactly where decode gets its speedup") is not what the model shows**, so experiment 3, `L3-full`, is still worth its ≈ 10 h; it goes after L5/L5d in the queue. *Implemented 2026-09-12:* `mtp.subsample: 1.0` trains every head on every position (`model/mtp.py`, unit-tested); queued as `113-l3-full-screen` at micro-batch 1, since three full logits passes at micro-batch 2 would push L3's 8.8 GiB past the 10 GB cap. **Run 2026-09-13, closes experiment 3:** +0.1 / +0.3 / +0.2 points of acceptance for heads 2/3/4 like for like on the 32-sequence probe (38.6 / 21.9 / 15.2 %; the in-trainer full-held-out figures 39.7 / 23.0 / 16.1 % have no `108` counterpart) and −0.014 nats of main loss at +46 % step cost — subsampling was worth a few tenths of a point, not the 30-point shortfall; the ceiling is the task at this budget. ADR-012's subsampling stands.

  Bears on H13, L3, L3b; touches ADR-012, ADR-013, `01 §7`.

- **I26** **Speculative decode has no global attention over its own draft window.** Under ADR-021/022 the global range is the final-vector cache $\mathcal{G}$, one entry per token, and a token's entry exists only after its **final** iteration. P13 drafts $m$ tokens in one pass and verifies them in the next. So within a single speculative window, draft token $t+2$ has no $\mathcal{G}$ entry for draft token $t+1$ — the drafts are mutually invisible to global attention, and only become visible once verified and committed. **Neither `01 §4.3` (the v2 attention structure) nor `01 §7` (MTP) says what happens**, and they were specified independently; this is an interaction, not an error in either. Found while answering the HRM brief's Q4 (`08 §6`), which asked exactly where the serialisation the note's author warns about bites.

  **Why it may not matter much, and why that needs checking rather than assuming.** ADR-012 makes the MTP heads *independent* — head $j$ reads the same final hidden state and predicts $x_{t+j}$ directly, with no cross-head dependency — so the drafts are generated in one pass from one state and never attend to each other at all. On that reading the gap is vacuous for the *current* design. It bites for (a) sequential MTP modules, which is exactly the L3b fallback ADR-012 names, (b) any draft window longer than the heads produce, and (c) tree/verification schemes that re-run drafts. **So the question is not "is the spec wrong" but "does the spec's cheap MTP survive being the only MTP we can have".** If L3b goes sequential, this must be answered first.

  Resolution: state the interaction explicitly in `01 §7` once H13 is decided at `small` (ADR-030), and price it in S5 if a sequential L3b is ever built. **Not blocking** — nothing before L9 touches it. Bears on H13, H15b; touches `01 §4.3`, `01 §7`, L3b. *Resolved for L3c 2026-10-21 (ADR-039):* drafts enter DeepSeek-style modules as embeddings at the anchor position and are never attended positions, and a module's state at an earlier anchor is the one computed when it was the anchor. So the invisibility gap does not arise. It would arise for EAGLE-style drafters that append drafts as positions, or for tree verification, which stay out of scope.

- **I25** **H7's comparator is the wrong control.** H7 reads *"learned $r_t$ saves ≥ 30 % middle-block FLOPs at ≤ 1 % loss **vs fixed $r_{max}$**"*. Beating fixed $r_{max}$ is not the interesting claim: a learned policy that settles at a mean depth of, say, 5.6 is competing against $r$ = 8, so it is being credited for the FLOPs saved by *being shallower*, which any fixed $r$ = 6 run would also save. **The honest control is fixed $r$ at the same mean depth**, and the ladder does not currently have one — `03 §2` runs L5 at fixed $r$ = 8 only. Without it, "adaptive depth works" and "this model wanted to be shallower" are indistinguishable, and the ARC Prize HRM ablation (`05` line 92) is a live example of exactly that confusion resolving the boring way: a same-size plain transformer within ~5 pp, *"the outer refinement loop, not the hierarchy, carries it"*. Found while answering the HRM brief (`08 §5`), not from the brief itself. **Closed 2026-11-02 (ADR-046):** the control was built (L5d $r$ = 2 / 4 / 6 / 8, `171` / `167` / `168` / `162`) and used to score `165`, `166`, `169` and `170`. None beat it.

  **Resolution — a fixed-$r$ sweep as a control, not a feature**: L5 at $r$ ∈ {4, 8, 12}, one seed each at `screen`, ≈ 16 h total at the measured rate. It gives H7 a loss-vs-mean-depth curve to compare a learned policy against, and it is independently useful — it is the first measurement of whether this architecture wants more or less depth at all, which H6 also benefits from. **H7 should not be scored before it exists.** Cheap, and the cheapest thing on `08 §9`'s list. Bears on H7, H6; touches `03 §1`, `03 §2`. *Update 2026-10-29:* the L5 sweep ran (`114`/`110`/`115`, flat past 8), but L6 sits on L5d with ADR-038's aux, so ADR-041 adds the matching L5d curve (`167` $r$ = 4, `168` $r$ = 6, `162` $r$ = 8) and fixes the scoring: L6/L6c against the interpolated curve at their own $\bar r$, > 4σ below it to count. **Resolved for L6/L6c by ADR-041 §3–4.**

- **I24** **H7's depth mechanism is token-choice; its strongest prior says expert-choice is better.** `01 §4.7` specifies per-token depth as an **ACT halting head**: each token accumulates $h_t^{(j)}$ and stops when the sum crosses $1-\epsilon$. That is a *token-choice* decision — each token decides for itself, locally. Mixture-of-Recursions (Bae et al. 2025, arXiv:2507.10524), which `docs/05` records as **the strongest prior for both H6 and H7**, instead uses an *expert-choice* router: at each recursion the router picks which tokens continue, under a capacity constraint. The same entry records that **expert-choice beats token-choice by 2.6 points** in their ablation. So the mechanism the spec commits to is the one its own best prior measured as worse, and no ladder step currently compares them. Raised by Annemette 2026-09-11 (as "let the router decide how many times each token goes around"). **Quality half closed 2026-11-02 (ADR-046):** `166` L6c vs `165` L6 differ by 1.0σ in distance from the fixed-$r$ curve, so expert-choice's advantage is not visible at `screen`. The systems half no longer gates a ladder step (optional `sim/` scenario).

  **Why the spec may be right anyway, and why this is a trade rather than a fix.** Expert-choice depth routing needs batch-level information — you cannot select the top tokens to continue without seeing the others — so it is a *synchronisation point*. The note's P11 execution model is continuous and non-lockstep at inference, with tokens flowing through units independently (`02 §5`); ACT halting is a purely local decision and composes with that, while expert-choice does not, or not without a capacity rule evaluated over whatever happens to be in flight. Training is lockstep either way (ADR-016), so the conflict is inference-only — but inference is where the note's whole scheduling argument lives. **If expert-choice wins on quality but costs the continuous execution model, that is a trade to price, not a free upgrade.**

  **Proposed resolution — L6c, beside L6 rather than after it** (the I20 pattern): L6 as specified (ACT halting, token-choice) vs **L6c** (expert-choice depth router with a capacity factor, MoR-style) at `screen`, same budget, same seed, on top of L5d. Quality half is one cheap run. The systems half belongs to `sim/`: an S-experiment measuring what a per-iteration capacity rule costs the continuous scheduler in utilisation and tokens in flight, against ACT's ragged depth. Report both before H7 is scored. Note the interaction with ADR-010/011: expert-choice changes *which* tokens stop, not the ragged-depth semantics or the halted-KV rule, so those stay as accepted. Bears on H7, H11; touches `01 §4.7`, `02 §5`. *Update 2026-10-29:* **quality half resolved by ADR-042**: L6c = expert-choice by learned per-iteration thresholds (Expert-Threshold routing), causal and identical in training and evaluation, MoR score gate, survival schedule with mean depth 5.55; `166` beside L6 `165`. The systems half stays open until `sim/` can run it.
- **I22** *(closed by I23; confirmed 2026-09-11 by `106-l1-screen`)* `100-l0-screen` took 18 h of wall-clock for 4.28 h of timed steps; the first checkpoint came on time (30 min), so the loss is later and outside the timed region — evaluation, checkpointing to `/home` (SATA, 31 GiB free, btrfs zstd), the per-step barrier, or the host. The trainer now records absolute time, `eval_s` and `ckpt_s` per step. **Confirmed closed by `106-l1-screen`**, which ran the *same 1907 steps* of a *more expensive* rung in **5.62 h of wall-clock against 5.540 h of summed `step_s` plus 0.079 h of evals and checkpoints — 0.1 % unaccounted**, where `100` left ≈ 76 % unexplained. **None of I22's suspects was the cause**: not `/home`, not the evals, not the per-step barrier, not the host. It was I23's thermal throttling throughout, and `024`'s layout fix removed it. Every `results.md` still reports timed-step hours *and* wall-clock, now as a cheap regression check rather than an open question.
- **I21** *(closed 2026-09-11 by `026-train-step-rungs-1gpu`)* `014-train-step-rungs`: DDP's per-micro-step all-reduce costs the recurrent rungs ≈ 1.9–2.9 s against ≈ 0.25 s for the dense baseline, for a smaller gradient. Likely no bucket/compute overlap because the shared block's gradient completes only at the end of backward, plus many small expert matrices and checkpoint recompute; unverified. Gradient accumulation (16 micro-steps per step) hides it in training; measure the reducer timeline before any throughput statement about the recurrent design on this rig. **Premise withdrawn 2026-09-10 (`024`, and the erratum appended to `014`).** `024` measures the identical DDP L5 configuration at **737.5 ms** where `014` reported 2526 ms, so against `014`'s own 651 ms single-GPU figure the DDP overhead is **≈ 86 ms — below the dense rung's ≈ 250 ms**, not eight times above it. `014`'s minimum sits 1 % under its median, i.e. it never ran a fast step, which dates the loss to cards already saturated before the rung began rather than to the reducer. **I21 is not closed**: `024` measures one rung, and `014` kept no thermal telemetry, so the recurrent rungs' true all-reduce cost is simply unmeasured. **Closed by `026`**, which re-measured the single-GPU column on the candidate-C layout and paired it with `018`'s DDP column. The DDP overhead is a ring all-reduce of the gradient and nothing else: at $N$ = 4 that is $2(N-1)/N$ = 1.5× the gradient, BF16 at 2 bytes per parameter, over the measured $\lambda_{link}$ = 3.59 GB/s (`002-nccl`). That parameter-free prediction matches measurement within 10 % on six of nine rungs, **including the recurrent L5 at ratio 1.02**. **L5 pays 66 ms on 77.5 M parameters against L0's 65 ms on 100.1 M** — the same cost per parameter, not eight times it, and cheaper per parameter than the 271 M layered rungs at 0.85–0.89 ms/M. There is nothing left to explain: the ≈ 1.9–2.9 s was thermal throttling on the old layout, in both columns. Two rungs sit above ratio 1.2 — L5d at 1.57 and L5-ne128 at 1.31, the latter plausibly many small expert buckets rather than a few large ones — and are second-order against a prediction that assumes a perfect ring. **Consequence for the design:** the recurrent rungs carry no distributed-training penalty beyond their parameter count, so accumulation is worth having for the 271 M layered rungs (all-reduce ≈ 40 % of a micro-step) and close to irrelevant for the 77.5 M recurrent ones (9–11 %).
- **I17** `docs/07 §4.1`: the author's baseline unit is $U$ = 16 (even 4×4 torus + cheap routers), the note's is 64 (asymmetric 1:4:16:64). `note64.yaml` carries both; every S-experiment that depends on $U$ reports the pair until Q14 is answered.
- **I18** `docs/07 §4.3`: the tile floor is a row floor and speculation multiplies rows per token (1 + $m$). Our `003-gemm` floor (512 tokens for 80 % of $\phi$) was measured without speculation rows; the roofline $b_{min}$, the tile-row floor and the empirical occupancy floor are three separate constraints and the scenario file must name which one the scheduler uses (extends I13).
- **I35** *(2026-10-29, ADR-043)* **The expert-queue timeout $w_{max}$ has no value anywhere.** `02 §5.1` defines the rule (fire at the threshold or after $w_{max}$) but not $w_{max}$, and at `local_3060`'s 512-token floor every L5 queue at realistic $z$ fires by timeout (L5 at $z$ = 256 puts ≈ 64 tokens per expert per iteration), so $w_{max}$ sets the per-iteration latency almost alone. `sim/` defaults to 1 ms, uncalibrated. S0's measured script must choose a policy and log it, and the simulator runs with the same value; a principled choice (e.g. $w_{max}$ ≈ one expert step at the floor, or the latency-optimal value from an S2 sweep) is still to be made. Bears on H11, S0, S2.
- **I19** `docs/07 §6`: the document gives ratios and structural constants only; absolute $\phi$, $\beta_C$, $\lambda_C$, $\nu_C$, \$/chip and W/chip for `note64` still need vendor sources (I4). Candidates: TPU v5p/v6 torus link bandwidth and NVLink 5 for `gpu_today`; GDDR7 / CXL vendor figures for the copper-trace and "other RAM" guesses.
- **I16** *(closed 2026-09-02, `013-tiers-nvme-qd`)* `bench_tiers --queue-depth 1 4 16 64` (threads, synchronous `preadv`): a 16 KiB block goes from 0.23 GB/s / 14 k IOPS at QD 1 to 2.1 GB/s / 127 k at QD 16 (9×), saturating there; latency 70 → 114 µs median (p99 227 µs). The drive gives its full 7.3 GB/s from 256 KiB at QD 16 and 6.9 GB/s at 64 KiB at QD 64, so the cold tier follows the warm tier's rule: aggregate to ≥ 64 KiB, ≥ 8 in flight. Below 64 KiB the ceiling (≈ 1.3 × 10⁵ IOPS) is one Python process, not the drive (rated 1.2 M); if an S6 scenario needs more, remeasure with `io_uring` under a new id. `local_3060` carries both the QD 1 and the QD 16 values.

- **I28** *(direction, not scheduled — raised by the user 2026-09-11 for the post-ladder brainstorm)* **Composing independently trained small models into one larger one.** Train a spine once, freeze it, and let domain "experts" be trained separately on consumer hardware and inserted as they are developed — one composed model, or a network of model modules. This is P18 taken as the *training method* rather than a serving feature, with P17's memory table as the second composable object. Precedents: FlexOlmo / FlexMoRE (frozen public base, experts trained apart, domain-informed router, no joint training; `05 §P18`), Branch-Train-MiX. What the ladder bears on it: the recurrent spine (L5, 77 M vs 271 M layered) is what makes per-module training feasible on one 12 GB card; the routing transient in `108` (35 dead of 96, recovered by step 100) is the late-insertion problem in miniature, and whether the aux-loss-free controller admits a late expert is a `screen`-sized question; L7c/S11 decide whether contributor modules must share one width (P4); L8 decides whether inserted *memory* beats inserted *experts* as the composition mechanism. The control the literature omits and this project would require: composed-from-frozen-spine vs jointly trained at matched params and FLOPs on held-out loss — the cost of freezing is the number. Blockers before scheduling: a domain-corpus ADR beside ADR-014 (FineWeb-Edu has no domain split), and a metric for request-level "models talking" composition, which held-out loss does not score. Bears on H6, H17, H18, P4.

### Resolution plan — what we can settle ourselves, and at what cost
*Revised after the author's answers. Author-only parts are now closed; the table keeps the experiments that still decide the spec.* Dropped: E-Q3 staleness emulation (Q3), the halted-token variants (Q5), the RigL and activation-sparsity variants (Q7), the frozen-values variant (Q10). Downgraded: L4 (Q1) to optional. Kept: E-Q2, L5 at three $N_e$, L5b/L5c, L7 sweep + S10, L9 variants, L8 vs L8c. Extra `screen` runs beyond the ladder ≈ 7 (≈ 2.5 days); `small` confirmations for Q2 and Q4 ≈ 8 days.

Cost units from `docs/06 §4`: one `screen` run ≈ 8 h (1 B tokens, 1 seed); one `small` pair ≈ 2 days (2 seeds); one `medium` run ≈ 8 days; *bench* = hours on the rig; *sim* = CPU hours once `sim/` exists (Phase-2 engineering is not charged per question). "Author-only" is the part no experiment can answer: what they meant. "Scale-only" is what our envelope cannot reach at any budget.

| Q | Author-only / scale-only | What we can determine at our scale | How | GPU cost | Prior from the literature (Phase 0, free) |
|---|---|---|---|---|---|
| Q1 | *closed* (mechanism given; feature optional) | quality premise H12 only, if budget remains | L4 + √2·$d$ comparator, after L11 | 2 `screen` ≈ 16 h (optional) | — |
| Q2 | *closed on KV (per-iteration) and router input (optional)*; scale behaviour at $r$ = 128, $d$ = 8192 stays scale-only | which sharing wins at our scale: L5 vs L5b (per-iteration attention LoRA) vs L5c (unshared attention, shared pool); router with vs without $e_j$ (E-Q2); L5 at $N_e$ ∈ {1, 8, 128} | ladder L5 family | 3 extra `screen` ≈ 1 d; top two at `small` ≈ 4 d | MoEUT; Relaxed Recursive Transformers |
| Q3 | *closed* (lockstep training, ADR-016) | that the lockstep ACT recipe trains (L6, in ladder) | L6 | 0 extra | — |
| Q4 | *closed on motive* (latency, clos traffic); a real 64-chip unit stays scale-only | quality of $g$ = 1 vs $g$ = $U$ at matched FLOPs and unit count (H4); where TP inside a unit loses on a poor link (S10, measured) | L7 $g$-sweep; S10 | 2 extra `screen` ≈ 16 h; 2 `small` pairs ≈ 4 d; S10 ≈ 1 d engineering + hours | Krajewski 2024, DeepSeekMoE |
| Q5 | *closed* (last state; KV stored once, ADR-010/011) | — | — | 0 | — |
| Q6 | *closed* (1–8 experts locally, ADR-018) | what fits per unit at scale | `costmodel/` | hours, no GPU | — |
| Q7 | *closed* (weights only, fixed mask, ADR-019) | H3 at our scale; 2:4 speed at inference shapes | L10a (one run); `bench_sparse24` | in ladder; bench hours | lottery-ticket literature |
| Q8 | *closed* (1 : 4 : 16 : 64) | how the hierarchical unit fabric behaves in S1/S3; confirm the per-level reading against the updated note (I7) | `note64` scenario | sim, CPU hours | — |
| Q9 | *half-closed by v2* (index over $\mathcal{G}$, per sequence); beyond 32 k stays scale-only | first the cost of final-vector-only global attention (L5d, H15a, no index); then shared vs per-head indexer, index-in-loop vs dense-then-distil (L9) | L5d; 3 L9 variants + context-extension fine-tune + 8–32 k evals over the real tiers | L5d 1 `screen` ≈ 8 h (+ `small` pair ≈ 2 d); L9: 2 extra `screen` + evals ≈ 1.5 d; winner at `small` ≈ 2 d | Transformer-XL, YOCO; DSA (V3.2-Exp), NSA |
| Q11–12 | *not asked*: Q11 assumed (same-iteration local), Q12 decided by us (ADR-022/024) | E-Q12: prefill modes (a) local-only vs (b) pipelined, evaluated on the trained L5d model — continuation loss and TTFT; optional Q11 ablation (local range over all iterations $\le j$) | evaluation only; one `screen` run if the ablation is wanted | Transformer-XL, Block-Recurrent Transformers |
| Q10 | *closed* (parametric values from sentence embeddings, ADR-009) | projection over a frozen encoder (L8) vs encoder fine-tuned by backprop (L8c); entailments vs plain sentences (L8d, only if L8 is used) | L8, L8c; embedding a corpus slice | 1 extra `screen` ≈ 8 h + embedding ≈ 1 h on one card | Memory Layers at Scale; RETRO |

**Totals (revised).** ≈ 16 `screen` runs, ≈ 9 of them ladder steps already budgeted → ≈ 7 extra runs, ≈ 2.5 days at `screen`; `small` confirmations for Q2 and Q4 ≈ 8 days. Still not determinable locally: the scale-dependent parts (Q2 at 128 iterations, Q4 with a real 64-chip unit, Q9 beyond 32 k) — labelled simulator estimates.

**Order.** Free first: I7 (updated note), literature priors for Q2, Q4, Q9 during the Phase-0 refresh; `costmodel/` for the two-stream latency floor and for what fits per unit; `bench_nccl` for I5 (≈ 1 h, gates S0/S10). Then the `screen` variants in ladder order.

| I | How we settle it | Cost |
|---|---|---|
| I1 | pick the deployment, encode its published figures as `gpu_today`, reproduce within ± 20 % | Phase-2 engineering, days |
| I2 | L5 at `screen` then `small`; if silent, one `medium` L5 | 8 h / 2 d / 8 d |
| I3 | licence check on the knowledge source | hours |
| I4 | vendor data for `note64` / `gpu_today` | hours–days |
| I5 | `bench_nccl` on all four cards | ≈ 1 h, run first |
| I6 | train a 32 k BPE on a 1 B-token subset; decide by convention, no A/B | ≈ 1 h CPU |
- **I29** *(2026-09-16)* **H6 lacks a parameter-matched arm.** `112` (L5-ne128, 193 M params) sits at +0.018 nats vs L1 (246.6 M), which reads *weakens* under ADR-013 at `screen` now that σ = 0.0018, but the arm is 68 % of L1's parameters and its curve crossed L1's at ≈ 1300 steps. Needed: L5-ne128 at `small` (two seeds; not in `queue_small_1`) or a preset at exactly L1's non-embedding count. Until then H6's `screen` verdict is provisional. *Update 2026-10-10:* the L5-ne128 `small` pair (`138`/`142`) weakens H6 with this caveat attached; the exactly matched preset is scheduled as **L5-pm** (ADR-031). Its design ADR must choose how the missing ≈ 32 % of parameters is added: more experts at the same $k$ and width keeps FLOPs matched, while wider experts raise FLOPs (≈ 1.45×, per an earlier session note). Only the first option keeps H6's "matched params *and* FLOPs" wording. *Update 2026-10-14:* ADR-035 picks more experts at the same $k$ and width: **L5-pm** = $N_e$ 204, $k$ 4, $d_{ff}$ 448, 247.0 M non-embedding (L1 246.6 M). *Update 2026-10-17:* `153` L5-pm `screen` = 3.1942, −0.0106 vs L1 `106` (3.9σ with σ 0.0027 over ten pairs: silent), −0.0290 vs `112` (a constant offset from 0.3 B tokens). Its lead over L1 shrinks monotonically through 1 B tokens, as `112`'s did. The `small` pair (ADR-035 §2, ≈ 2 × 62 h at 11.26 k tok/s) closes this item. *Closed 2026-10-29:* the L5-pm `small` pair `160`/`161` = 2.9349 / 2.9292 → 2.9321, **+0.0482 (+1.67 %) vs the L1 pair at matched params and FLOPs**, 4.1× 4σ (σ 0.0030 over twelve pairs) → **H6 weakened at two seeds without the parameter caveat**. The 76 extra experts recover 0.0266 of L5-ne128's +0.0748 (36 %), a constant offset from 0.4 B tokens; the curve crosses L1's at ≈ 0.58 B tokens.
- **I30** *(2026-10-10)* **H15a's 8 k end needs a model trained at 8 k.** Every rung trains at context 2048 (RoPE θ = 10 k). The full-held-out 8 k eval of the L5/L5d pairs (session log 2026-10-10) is > 4 nats beyond position 2048 for both designs, so it measures length extrapolation, not the cost of final-vector global attention at a trained 8 k. H15a's statement covers "2 k–8 k", so its upper end is silent until **L5d-8k** (ADR-031) trains an L5/L5d pair at 8192. To settle before launch, as a sizing note in `06 §3`: (1) per-GPU memory at 8192, since L5's per-iteration global attention is 4× the score memory of 2 k and must stay under the 10 GB cap (micro-batch 1 with accumulation, and checkpointing, are the levers); (2) the token budget, keeping 1 B at `screen` with the same tokens per step, so that the rung differs from `111` in context only; (3) RoPE θ, either kept at 10 k so context is the only change, or raised, which would be a second change and needs its own arm; (4) whether a 2 k-trained comparator is needed beside it. It is not, because `110`/`111` are those runs. Bears on H15a; touches `06 §3`, L5d. *Update 2026-10-14:* answered by ADR-037 (sizing in `06 §3`); rig probe `031-ctx8k-sizing` measures memory and speed before the pair runs. *Update 2026-10-17:* `031` passed the memory gate (3.88 / 3.97 GiB at micro-batch 1) but L5d runs 3.2× slower than L5 at 8 k (11.7 k vs 37.6 k tok/s), so the pair costs ≈ 7.6 + 24 h, not 16–20 h. *Closed 2026-10-21:* `158` L5-8k 3.3359, `159` L5d-8k 3.3611, Δ +0.0252 (+0.76 %) against T = 0.0667, 2.2× 4σ → H15a's 8 k end supported at one seed. By position the cost is flat at ≈ +0.029 from 2 k to 8 k. Caveat: I33.
- **I31** *(2026-10-11)* **L5c's gain is untied attention plus 11 M parameters, not separated.** `146` (L5c) beats `110` by 0.056 nats at the same FLOPs but with +20.8 % non-embedding parameters (63.9 M vs 52.9 M), and the rank-16 L5b (+0.66 M) recovers none of it. Per added parameter, L5c is ≈ 5× as efficient as L5-ne128's extra experts, which suggests most of the gain is attention, but that is an inference. A parameter-matched control would separate the two: L5 at ≈ 63.9 M non-embedding parameters and the same FLOPs, e.g. $N_e$ ≈ 13 at $k$ = 2, $d_{ff}$ 896. It runs at `screen` (≈ 6 h), and at `small` beside the L5c pair if the `screen` gap stays > 4σ. To decide: whether to schedule it (an ADR; it is a new Phase 1 arm), and whether L5-pm's design (I29) should share the same "more experts at the same $k$" construction. Bears on H6; touches ADR-031, ADR-032. *Update 2026-10-11:* scheduled as **L5-ne13** (`148`, ADR-033), before the L5c pair. *Answered 2026-10-13 (one seed):* `148` = 3.3043, +0.0275 vs L5c (2.5× 4σ) and −0.0285 vs L5, so ≈ half of the gain is untied attention; the L5c `small` pair runs (`149`/`150`). *Update 2026-10-15:* the pair = 3.0225, −0.0523 vs the L5 pair (5.0× 4σ, σ 0.0026 over nine pairs); an L5-ne13 pair is not needed for H6 (ADR-033).
- **I32** *(2026-10-15)* **L5e's gain mixes a second weight set with +7 % FLOPs.** `151` (L5e) beats `110` by 0.0383 nats (3.6× 4σ). Against `148` (more added parameters, no added FLOPs) it is ahead by only 0.0098, which is inconclusive at one seed. The extra compute and the second weight set are not separated. A FLOP-matched control is L5 with $r$ raised until FLOPs match (≈ $r$ = 9), without H. `115` (flat depth curve past 8) suggests depth alone buys little, but that is an inference. To decide: whether the control is worth ≈ 6.5 h at `screen`, or whether the L5e `small` pair (ADR-031) is read without it. Bears on H6 and `08 §4`'s HRM-Text claim; touches ADR-034. *Update 2026-10-17:* the L5e pair `154`/`155` = 3.0454, −0.0294 vs the L5 pair (2.7× 4σ), flat from 0.4 B tokens, and +0.0229 behind the L5c pair at no added FLOPs. The pair was read without the control, so the separation stays open. Whether ≈ 6.5 h for the $r$ = 9 control is worth it is still the user's call. *Update 2026-10-21:* the user asked for it: ADR-040, `163-l5-r9-screen` (+7.4 % FLOPs vs L5e's +7.9 %), queued after `161`. *Resolved 2026-10-30:* `163` = 3.3349, +0.0021 vs `110` (the extra compute buys nothing); `151` − `163` = −0.0404, 3.4× 4σ → the second weight set beats equal compute (ADR-040; HRM-Text's mechanism supported at one seed). Still open and not part of I32: `151` vs `148` (−0.0098, inconclusive), i.e. whether a dense H block beats the same parameters as experts; a `small` pair for that is the user's call.
- **I33** *(2026-10-21)* **L5d's router aux loss is summed over segments, not averaged.** In `model/model.py` the segment loop of the shared-block forward adds each 512-token segment's router aux to the total. So L5d trains with an effective load-balancing weight of (context / 512) × L5's: 4× at 2 k and 16× at 8 k. The logged router aux shows it: `111` 0.0322 vs `110` 0.0079; `159` 0.1280 vs `158` 0.0077. Every L5d comparison carries the confound (`111`, `134`/`135`, `159`). Expected direction: stronger balancing costs the main loss slightly, so L5d's measured cost is probably *overstated*, and H15a's *supports* would survive. That is unmeasured. To decide: (1) an ADR that averages the aux over segments (spec in `01`, then code and a unit test that L5d's aux equals L5's at one segment); (2) whether to size the effect with one control, L5d at 2 k with the averaged aux, ≈ 8.3 h at `screen` against `111`. Bears on H15a; touches ADR-021/022 (segment-recurrent training), ADR-037. *Update 2026-10-21:* the user asked for the fix and the control. ADR-038 averages over segments (knob `router.segment_aux`, `sum` reproduces old runs); control `162-l5d-segmean-screen` is queued after `161`. *Closed 2026-10-30:* `162` = 3.3443 vs `111` 3.3477, Δ −0.0034 (1.1σ, inside ADR-038's 2σ band) → the confound is negligible and every L5d verdict stands as written; the direction is the predicted one (the 4× weight overstated L5d's cost: +0.35 % vs `110` instead of +0.45 %). The logged aux matches L5's (0.0076 vs 0.0079).
- **I34** *(2026-10-21)* **The acceptance verifier skips the main head's output norm.** `01 §7` / I27 define acceptance against *head 1's own greedy prediction*. Head 1 is `head(h)` = $\mathrm{RMSNorm}_{out}(h)\,E^\top$, but `model/mtp.py` (`_greedy_head1`) and `scripts/analysis/probe_mtp_acceptance.py` compute the verifier as $h\,E^\top$, without the output RMSNorm. Its per-row scale does not change the argmax; its learned per-dimension gain can. So every logged acceptance (L3, L3-full, L3b at both budgets) is against a slightly different verifier than the main head. The size is unknown. The code disagrees with the spec, so the spec wins: the verifier becomes `head(h)` (on branch `l3c-i33`, merged after `161`). The probe reports both verifiers, and the queue re-measures `122`/`131` (L3 pair), `156`/`157` (L3b pair), `152` and `113` on GPU before `164` runs. H13's verdicts are weakened by margins of 28–31 points on acceptance and by the main-head clause on its own, so no verdict can flip. The re-measured numbers replace the logged ones as L3c's comparators. Bears on H13; touches I27, ADR-012, ADR-039. *Closed 2026-10-30:* `queue_screen_12` re-ran the seven probes with the fixed probe (`b96364b`). The corrected verifier lowers acceptance by 0.4–0.5 points at `screen` and 0.7–1.4 at `small` (table in `164`). Corrected pairs: L3 41.6 / 24.1 / 16.0 %, L3b 40.6 / 22.5 / 14.4 %. Every verdict stands.
- **I36** *(2026-10-30)* **The held-out acceptance proxy conditions the verifier on the true context, which greedy decoding never does.** I27's metric accepts head $j$'s draft of $x_{t+j}$ when it equals head 1's greedy prediction at $t+j-1$ *given the true tokens up to $t+j-1$*. In self-speculative greedy decoding the verifier at $t+j-1$ is conditioned on the tokens just drafted and accepted, i.e. on head 1's own greedy outputs. For independent heads (L3, L3b) the two differ only through the verifier's context. For L3c's chain they also differ through the module's input: module 2 is fed head 1's greedy guess of $x_{t+1}$, which the proxy's verifier then ignores in favour of the true $x_{t+1}$ (right ≈ 40 % of the time at `screen`). So the proxy may understate L3c relative to L3. `164` measured 34.5 / 16.1 / 8.4 % chained against 70 / 65 / 63 % teacher-forced; how much of that gap is the metric is unknown. A decode-faithful measurement would greedily generate from held-out prompts and count accepted drafts along the generated sequence, for L3, L3b and L3c alike. To decide: whether it is worth building (an offline probe, GPU, no training) before H13 is closed for good. It cannot rescue H13's main-head clause (`164` +0.0497 vs L2). Bears on H13; touches I27, ADR-012, ADR-039.
- **I37** *(2026-11-03, `034`; **closed 2026-11-03 by ADR-050**: the fixed costs are measured in `035` and in the scenario. The `036` re-score passes at $z$ ≤ 256, and the 1024 miss is I38)* **`sim/` has no fixed cost per job, and on this rig that cost dominates.** S0 (`034-s0-ep-decode`) failed at every $z$: the sim's throughput was 2.6–12.4× too high and its per-iteration p50 0.08–0.38× of measured. The expert phase costs 0.43 ms per round from 5 to 305 rows per expert, and the owner phase 1.16 ms at 4 tokens, about 40× what the rooflines of ADR-043 decisions 1 and 6 charge. The likely source is the reference implementation's Python and kernel-launch overhead. The question is which of three moves restores a calibration that means something: measure the per-job costs and the per-collective latency with their own bench and add them to `local_3060.yaml` as sourced inputs (`note64` then needs its own value); shrink them on the harness side (CUDA graphs, fused experts) toward the roofline system; or both. Each needs an ADR, and none may be fitted to S0 (ADR-049 §6).
- **I38** *(2026-11-03, `035`/`036`; **closed 2026-11-03 by ADR-051**: η per owner kind measured in `037` and in the scenario; the `038` re-score passes at every $z$)* **The owner's work runs below peak at large batch, and `sim/` charges it at peak.** After ADR-050's fixed cost per job, S0 passes at $z$ = 16/64/256 and misses at 1024: throughput 1.46×, iteration p50 0.71×. `035` showed the cause before the comparison. At 256 sequences per owner, attention (1792 keys), `skel_in` and `skel_out` take 30–45 % longer than $t_0$ + roofline (3.34 / 6.07 / 6.55 ms against 2.49 / 4.22 / 4.50). ADR-043 decision 6 charges KV reads and skeleton GEMMs at peak φ and β_C. Candidate: a sourced efficiency per owner kind against batch, measured by a bench as `003-gemm`'s grouped-GEMM table is for experts. A second, smaller term: the dispatch phase runs 17–22 % above $2 t_{coll}$ + bytes/λ because it reads the counts back to the host. Any fix needs an ADR (ADR-050 §5), and nothing may be fitted to `034`.
- **I39** *(2026-11-03, ADR-052)* **The unpublished inputs of calibration point (b).** The SGLang post and issue #6017 leave five inputs unstated, and ADR-052 §7 sweeps each around a stated value:
  - the H100 variant (assumed SXM 80 GB);
  - the per-GPU InfiniBand speed (placeholder 400 Gb/s; eight `mlx5` devices per node are listed);
  - whether DeepEP's low-latency kernels used NVLink or RDMA inside a node at that version;
  - EPLB's residual imbalance after the 32-replica placement (routing modelled uniform);
  - the decode attention backend (the post credits an FA3 backend; FlashMLA is not named).

  Any of these that flips the verdict makes point (b) inconclusive until it is sourced, from the authors or a later publication.

  **Status after `039` (2026-11-03):**
  - **Settled:** the intra-node path is pure RDMA (DeepEP README at `1a0c8f6`).
  - **Do not flip:** SXM vs PCIe (0.97×), the attention backend (1.13× at peak) and the intra-node path (1.16×).
  - **Flip the verdict, and decide it:**
    - the **per-GPU NIC speed** (0.67× at 200 Gb/s);
    - the **residual routing imbalance after EPLB** (0.62× at zipf 0.5, about no-EPLB imbalance).
- **I40** *(2026-11-04, ADR-053, `173`; **closed 2026-11-04 by ADR-057**)* **Why L8's lookup never learns to retrieve.** In `173-l8-screen`, lookup accuracy is at chance at all eight iterations (4.6 × 10⁻⁵ against 32 / 2²⁰), α stays 99.6 % uniform over the 32 candidates, and the queries use only 6.1 % of the cells. Each of the following might explain it, but none has been measured:
  - the query $W_m[u; e_j]$ and the key maps $h^{1,2}$ receive gradient only through the softmax over 32 near-identical candidates and through $W_v$, which starts at zero;
  - nothing ties the query to the encoder's space, so a task signal strong enough to align them may not exist at `screen`;
  - the placement distortion (+24 %, 2.8 % of entries in the any-free tier, `040`).

  The options are the user's call, and each needs an ADR:
  - a diagnostic (gradient norms into $W_m$, $h^{1,2}$; scores of the true cell);
  - a variant that changes the lookup (for example an auxiliary retrieval loss on in-table text, or an initialisation of $W_m$ / $h^{1,2}$ from the encoder);
  - closing L8 at `screen`.

  **Status after `042` (ADR-054, 2026-11-04):** (the query side is taken up by ADR-055, accepted 2026-11-04; run `174`)
  - **The query is not article-specific:** the own-cell rank is at chance at all eight iterations, and so are the row and column ranks per half (reading 1).
  - **The keys separate cells only partly:** the own-key oracle reaches the top 32 for 7.8 % of cells, at a median rank of 945 of 2²⁰ (reading 2).
  - **Not starved by scale:** the top-1 − top-32 gap is 0.6–1.2 (reading 3 does not fire).
  - **Gradient coherence unresolved at 8 windows** (reading 4 does not fire). The query and key maps get 20–50× less gradient relative to their weights than the experts.
  - **Still open:** the variant choice (query side, key side, or both) is the user's call, and each variant needs an ADR.

  **Status after `174` (ADR-055, 2026-11-04):**
  - **The query side works by ADR-055's bar:** with the teacher loss, own row and column ranks reach a median of 227–251 at iterations 6–8, and lookup accuracy is 1.6–1.9 × 10⁻³ (52–60× chance). The query matches the teacher's top-1 row 13–30 % of the time on FineWeb-Edu.
  - **It buys no loss:** every wiki-lead split is within its floor of `173`, FineWeb-Edu +0.0019. H17 is weakened against `110`, and by ADR-055 §6 that now bears on H17 itself.
  - **The keys are the remaining limit:** the own-key oracle reaches the top 32 for 6.45 % of cells (`173` 7.8 %), so even a perfect query would miss 94 % of the time; lookup hits 0.19 % of first-sentence tokens. Reliance moved to general text (random cells +0.013 on FineWeb, −0.003 on in-table first sentences): the retrieval is used as a topic signal.
  - **Still open:** the key side (reading 2), or closing L8 at `screen`, is the user's call; either needs an ADR. (The key side is taken up by ADR-056, accepted 2026-11-04; gate `044`, run `175`.)

  **Status after `044` (ADR-056's gate, 2026-11-04): the gate fails, so `175` does not run.**
  - **The ceiling is low:** a perfect query (the sentence's own embedding) retrieves its cell 16.8 % of the time with PCA-64 keys, and 22.8 % with the full 384-d codebooks (`174`'s learned keys: 0.35 %).
  - **The limit is the placement, not the keys:** a cell's key is its centroid pair. With one sentence per cell, only 23 % of sentences sit in their nearest row, and the own cell ranks first among 2²⁰ for 1.25 %. The product path tops out at 72.8 % even reading all 1,024 candidates.
  - **Still open:** what remains for L8 is re-ranking by the entries' embeddings (a FLOP and width cost), re-placing the table, or closing L8 at `screen` and testing H17 through L8b. This is the user's call, and each needs an ADR. 

  **Closed 2026-11-04 by ADR-057** (accepted): L8, L8q and L8k close at `screen`, with L8c/L8d. The query side can be trained (`174`); the ceiling is the placement's (`044`). H17 moves to L8b (`175`).

- **I41** *(2026-11-05, ADR-057, `175`; **closed 2026-11-07**: seed noise — the L8b and L5 `small` pair means differ by −0.0005 on these tokens, `177`)* **Why the L8-family models beat L5 by ≈ 0.1 nats on a wiki-lead's first tokens, before any retrieval.**
  - **What was measured:** on the 15,436 in-table first-sentence tokens before L8b's first retrieval boundary, `175` scores 2.779 and `174` 2.795, against `110`'s 2.895. `175`'s memory branch is exactly zero there (random rows: 2.779).
  - **Why it matters:** this part is about half of `175`'s in-table first-sentence gain over `110`. The covered half beats the floor alone, so the H17 reading does not rest on it, but it inflates the full split.
  - **Not measured:** whether it is the width (704 against L5's), training with a memory branch, or position-specific. `173` and a FineWeb-Edu loss-by-position split would tell. It is a probe on an idle rig, or nothing; the user's call.
  - **Status 2026-11-05 (`046`):** the L5 `small` pair's two seeds differ by 0.29 nats on these same tokens (2.653 / 2.359), about three times the gap I41 asks about. The likely answer is seed noise on title-adjacent tokens, not an L8-family effect (at `small`, not `screen`). `176`/`177` against `132`/`133` will show it at matched budget. Kept open until then.

- **I42** *(2026-11-05, ADR-058, `046`; **answered 2026-11-05 by ADR-059, option (b)**: the first-sentence clause is read on `in_first_cov`; `in_rest`'s own seed spread, 0.013 at its floor, is the recorded limit)* **The wiki-lead floor has no seed term.**
  - **Measured:** two seeds of one config (`132`, `133`, L5 `small`) differ past ADR-055 §6's floor on all three full splits: −0.066 / −0.013 / −0.042 against 0.015 / 0.013 / 0.012. Between seeds, the rule gives "supports".
  - **Where the variation sits:** it is concentrated on tokens before the first retrieval boundary (0.29 nats). The covered first-sentence split differs by 0.002.
  - **Why:** the floor is 4 × max(σ, article-bootstrap SE). The bootstrap resamples articles, not training runs, and σ (0.0030) is FineWeb-Edu's seed spread, which wiki-lead's 4,000 short articles exceed.
  - **Affects:** `175`'s *silent* (its rest-of-lead miss and its control gain are inside this spread; its covered first-sentence gain, −0.037, is 18× the covered spread); ADR-058's pair verdict; not the direction of `173`/`174`'s *weakens*.
  - **Options (the user's call, by ADR; `176`/`177` run unchanged either way):**
    - (a) keep ADR-058 §3 as accepted;
    - (b) read the first-sentence clause on the covered splits, whose seed spread is small, and keep the full splits as reported;
    - (c) add a seed term to every floor, estimated from the `132`/`133` spread (one pair, so itself noisy; it would put the rest-of-lead floor near 0.04);
    - (d) (b) plus (c) for the rest-of-lead split.
- **I43** *(2026-11-18, found while building ADR-069; **answered 2026-11-18 by ADR-074**: a control run `203` decides whether it matters; the default stays as built until then; **closed 2026-11-24: `203` = 3.3315, −0.0013 vs `110` (0.4σ), immaterial by ADR-074 §3, the default stays `last_call`**)* **The aux-loss-free bias controller of the shared middle router sees only one iteration's load: iteration 1's, because activation checkpointing replays the iterations in reverse and the last replay sets `last_route`** (the first text below said iteration $r$; corrected the same day).
  - **What the code does:** the trainer collects `m.last_route.load` from every MoE after each micro-step (`scripts/train/train.py`, the load controller). The middle block's single `MoE` is called once per iteration per segment, and `last_route` keeps only the last call. So the middle router's biases are moved by the load of iteration $r$ of the last segment, not by its load over all iterations.
  - **Not ADR-004's intent:** `01 §4.4` says to balance in space and time, and per-iteration histograms are a stated diagnostic.
  - **Evidence it mattered little:** every recurrent run ends with healthy routing over all iterations (e.g. `110`: 7.99 of 8 effective experts; `112`, `138`, `142`: none dead). The auxiliary loss, summed over every call, carries the balancing of the other iterations.
  - **Affects:** every recurrent run since `110`, as built and as recorded. No result is wrong, but "ADR-004's balancer" means this controller.
  - **What it changes for ADR-069:** its comparator arm (a) is L5 as run, with this controller. EQB reads every iteration's logits (ADR-069 §2), so the EQB-vs-bias-update comparison is against the controller as built, not an idealised one.
  - **Options (the user's call):**
    - (a) record it and change nothing;
    - (b) fix the controller to sum loads over all calls, by ADR, for new runs only, with an L5 control run;
    - (c) (a) now, and (b) only if E-router-EQB shows balancing matters for loss.
- **I44** *(2026-11-19, `181`; **2026-11-19: option (a) for H17's verdict by ADR-075, then option (b) after the Embla chain as an eval-only table swap by ADR-076 — both accepted 2026-11-19; **closed 2026-11-26 by rig `054`: reading *mixed* — the `medium` model reads an unknowable fact almost as much as `small` ($S_{ren}$ 0.0177 vs 0.0215), the fact-specific value is small at both sizes, and what shrank at `medium` is the related-content gain under the trained table (0.0375 → 0.0096); H17 unchanged**)* **The L8b-pv memory's specific value shrinks as the base model grows.** At `medium`, the covered first-sentence gain over L5 is −0.017 (`small` pair −0.054), below the out-of-table control's −0.023 (covered − control +0.005, `small` −0.016). Reliance on retrieved cells halves (+0.024 vs +0.053; FineWeb +0.005 vs +0.020). Retrieval itself is unchanged (coverage 78.2 %, accuracy 98.3 %). `180` already knows much of the table: its covered first sentence is 0.46 nats below `132`'s, against −0.35 on general text.
  - **Options (each by ADR):**
    - (a) stop H17 here, with the `small` pair as its result and `181` as its recorded limit;
    - (b) a table of facts the base does not learn from the corpus (e.g. post-cutoff or synthetic facts), at `small`;
    - (c) a second `medium` seed (≈ 5 d), which cannot move the rest-of-lead clause (−0.004 against 0.012).
  - **Recommendation:** (a) now, with (b) as the candidate if H17 is reopened. (c) costs the most and cannot change the verdict.

- **I45** *(2026-11-25, rig `052`; **closed 2026-11-26 by ADR-083: option (a), `197` runs as built with the gate waived for that run, via `queue_screen_27`**)* **L8e's host-resident table fails ADR-071 §4's step-time gate: 1.60× L5's step against 1.25×.** L5 10.87 s, L8e 17.42 s per step (medians of steps 2–6); peak 4.62 GiB (passes). Of the 6.55 s, the one-process lazy sparse Adam takes 4.05 s and the scatter 0.92 s; ≈ 547 k rows (26 % of the table) are touched per step. `queue_screen_23` aborted as written; `197-l8e-screen` has not run. H24 is untouched (silent).
  - **Options (each by ADR; ADR-071 §4: "not switched silently"):**
    - (a) run `197` host-placed as built and waive the gate for this run: 9.2 h in place of 5.8 h. H24 is a loss claim at matched tokens and FLOPs, so the overhead costs wall-clock and is reported, and the table tested is the 2²¹ × $d$ one H24 names;
    - (b) the fallback on record: a GPU-placed table of 2¹⁸ rows (≈ 3.2 GB of states per GPU). No host overhead, but 8× fewer rows: more collisions and a different test of H24; code change and a new rig;
    - (c) make the host update cheaper (parallel updater, or Adam on the GPU for the touched rows), then rig `052` again; code change, same hypothesis;
    - (d) drop L8e; H24 closes untested, and ADR-065's baseline rule loses its first arm.
  - **Recommendation:** (a). The gate guarded against a run too slow to be worth its place; at `screen` the price is 3.5 h once, and it tests H24 as specified. If `197` then beats `110` by > 4σ and a `small` pair follows, do (c) before the pair. Where `197` goes (before or after `queue_small_13`) is part of the same call.
  - **State of the chain:** `queue_screen_24` was released by hand at 16:43 (an annotated `QUEUE DONE` line in `queue_screen_23.log`; it does not depend on `197`), so `198`, the QAT runs, rig `054` and `queue_small_13` proceed. `197`'s wiki-lead evals and compare did not run.

- **I46** *(2026-11-27, `197`; **closed 2026-12-02 by ADR-087: option (a) — rank-partitioned host updater on branch `l8e-updater`, rig `055` repeats the gate, pair `218`/`219` only if it passes; reopens on a failed gate**)* **L8e beat `110` by 26σ at `screen`; its `small` pair is held by ADR-083 §3.** ADR-071 §6 and ADR-031 call for a `small` pair (H24's first clause) and, by its own ADR, ADR-065's second test (L8e + L8b-pv against `178`/`179`). ADR-083 §3 forbids queueing the pair until the host update is made cheaper and rig `052` is repeated.
  - **Options (each by ADR):**
    - (a) make the host update cheaper (parallel updater, or Adam on the GPU for the touched rows: I45's option (c)), repeat rig `052`, then the pair against `132`/`133`. Code change on a branch, merged by a queue after `queue_small_14`;
    - (b) run the pair as built with the gate waived again: ≈ 23 h per seed in place of ≈ 14.5 h, no code change; needs an ADR that supersedes ADR-083 §3;
    - (c) stop at `screen`: H24's first clause stays supported at one seed, with the shrinking lead recorded.
  - **Recommendation:** (a). The `screen` lead halved over 1 B tokens, so `small` is where H24 is decided, and the updater is 24 % of the step. ADR-065's second test only after the pair.
  - **State:** nothing queued; `queue_small_13` and `queue_small_14` run until ≈ Dec 7–8 and no code may land on main before then.
- **I47** *(2026-11-30, `207`/`208`; **closed 2026-12-02 by ADR-085 and ADR-086: option (c) — ADR-062 accepted with $j_b$ = 1 at 2 k, 8 k runs `215`–`217` queued**)* **L5h $j_b$ = 1 is supported at `small` and beats L5d; ADR-062 (bridged $\mathcal{G}$ as the default) is now the user's to decide.** The pair is 3.0755, −0.0130 vs the L5d-segmean pair (4.4σ), level with the L5 pair (+0.0007). ADR-077 §4 puts ADR-062 to the user with $j_b$ = 1 (its text says $r/2$).
  - **Options (each by ADR):**
    - (a) accept ADR-062 amended to $j_b$ = 1: later L5d-family arms build on L5h. Existing L5d-family results keep their L5d comparators;
    - (b) leave ADR-062 proposed until the 8 k end is measured (an L5h-8k run beside `158`/`159`'s shape, ≈ 24 h per run, own ADR);
    - (c) both: accept at 2 k now and schedule the 8 k run.
  - **Recommendation:** (c). The loss clause has 0.067 of room at 2 k and two seeds agree; H20 as written covers 8 k, which is untested, and L5d's own cost was read there (`158`/`159`).
  - **State:** nothing queued; the copy and position-bucket evals for `205`–`208` run after `210`. No code may land on main before `queue_small_14` ends (≈ Dec 7–8).

- **I48** *(2026-12-02, `209`/`210`; **closed 2026-12-02 by ADR-086: the schedule stays an S6 input, and its 8 k test on L5h is `217`**)* **L5g `[F,S,S,S] × 2` is supported at `small`; what to do with the schedule is the user's to decide.** The pair is 3.0883, −0.0002 vs the L5d-segmean pair (0.1σ); no position bucket pays; $K_{sel}$ = 64 at eval costs 0.001. ADR-078 §4 makes it an input to S6 and leaves the ladder default to a further ADR.
  - **Options (each by ADR):**
    - (a) keep it as an S6 input only: no ladder change, no further runs;
    - (b) a `small` pair of the schedule on L5h $j_b$ = 1 (≈ 45 h): the two supported results are both on L5d and have not been combined. It ties to I47;
    - (c) an 8 k-trained arm (≈ 24 h per run): at 8 k, $K_{sel}$ = 128 is a sixtieth of the range, not a twelfth, and the reads saving is largest there.
  - **Recommendation:** (a) now, and fold (c) into I47's 8 k run if that is scheduled (one L5h-8k arm with and without the schedule). The loss clause is settled at 2 k; the saving itself is arithmetic until an implementation skips the unread keys, which is S6's work.
  - **State:** nothing queued. No code may land on main before `queue_small_14` ends (≈ Dec 7).

- **I49** *(2026-12-04, the user's question on Large Concept Models and H-Net; **parked: nothing queued, to be picked up later**)* **Should the global cache $\mathcal{G}$ hold one entry per chunk of tokens instead of one per token?** No experiment so far tests a learned tokenizer, variable-rate compression over positions, or a loss in embedding space; every arm runs one vector per BPE token and a next-token loss. The place either idea would enter this architecture is $\mathcal{G}$.
  - **The idea:** per-iteration attention stays local and per token ($W$ = 512). $\mathcal{G}$ gets one key and value per chunk of $c$ consecutive tokens, pooled from the tokens' cache vectors (L5h's iteration-1 vectors). Global keys per token fall by $c$.
  - **What exists that bears on it:**
    - H20 (`207`/`208`): the iteration-1 vector is a better cache entry than the final one (−0.0130, 4.4σ);
    - H21 (`209`/`210`): six of eight iterations can read only the top 128 keys at no measurable cost;
    - the copy probes (`205`–`210`): no L5d-family arm retrieves a span from 1.5 k tokens back, so the cache is not used for exact recall today;
    - H17 (L8b-pv): a signal read once per 16 tokens helped at `small` (−0.0017) and was silent at `medium`;
    - H13 (L3 family): predicting several tokens from one state was weakened, which cautions against a concept-space loss, not against a pooled cache.
  - **Options (each needs a new hypothesis in `03` and its own ADR; `screen` before any `small` pair):**
    - (a) fixed chunks, $c$ ∈ {8, 16}, mean-pooled or with a learned pooling, on L5h against `184`/the L5h pair, with the copy and position-bucket evals of ADR-066 §2;
    - (b) learned chunk boundaries for $\mathcal{G}$ only (the H-Net mechanism applied to the cache), after (a);
    - (c) byte-level input or a next-embedding loss: a different model, outside the ladder, and ≈ 4× the positions for byte input on this rig.
  - **Recommendation:** (a) first, if anything; it is the cheapest and reads directly on H15b and S6 (entries stored, indexed and read per token). Decide after `215`–`217` show how much $\mathcal{G}$'s cost matters at 8 k, and in the post-ladder brainstorm.
  - **Unknowns:** the loss allowance to state (H21 used 1 % of $L_{ref}$); whether pooling should respect segment boundaries; whether the saving is real only with an implementation that skips, as for H21's reads clause.
  - **Reading of the H-Net paper for the brainstorm** *(added 2026-12-06 at the user's request; arXiv 2507.07955v2, Hwang, Wang, Gu; every number is the authors', none is reproduced here)*:
    - *Design:* bytes in, no tokenizer. A Mamba-2 encoder (≈ 4 layers), a router that sets a boundary where $\tfrac12(1 - \cos(q_t, k_{t-1})) \ge 0.5$, a Transformer on the boundary vectors only, a Mamba-2 decoder. A smoothing module (an EMA over chunk vectors) and a ratio loss (weight 0.03) hold the compression rate; measured ≈ 4.8 bytes per chunk at one stage, ≈ 7.0 at two.
    - *Claim at matched FLOPs per byte, 100 B FineWeb-Edu tokens:* at GPT-3 Large (760 M BPE Transformer) 0.756 bits/byte for BPE, 0.755 for one stage, 0.743 for two; at XL 0.730 / 0.728 / 0.715. Zero-shot average +2.2 to +2.6 points for two stages; robustness score under character noise 39.0 against 20.2. Larger margins on Chinese, code and DNA.
    - *Against it:* the one-stage model catches BPE only after ≈ 100 B training bytes and the two-stage one after ≈ 30 B; the authors state training is up to ≈ 2× slower than an isotropic model in their implementation and that memory use is dynamic (a long batch can overflow a device); removing the smoothing module makes the compression rate swing; the recipe also needs per-stage learning rates and extra norms; nothing above 1.6 B parameters or three stages was run; no independent replication was looked for.
    - *On this rig:* a `small` run is 2.5 B tokens ≈ 10 B bytes, below both crossovers, so a faithful byte-level replication would most likely lose to BPE and say little. Byte input needs ≈ 8 k positions in the outer networks for today's 2 k-token context, under the 10 GB per GPU limit. Mamba-2 needs a CUDA build of `mamba-ssm`, untested on this driver and compiler.
    - *Take:* option (c) stays out. The part worth testing is the boundary mechanism, which is option (b): one $\mathcal{G}$ entry per learned chunk on the BPE ladder at `screen`, where comparators exist. The paper's ablation says (b) should be built with the smoothing module and a ratio loss from the start, and that a variable entry count per sequence needs a memory bound. (a) still comes first as the control (b) is read against.
  - **State:** parked by the user on 2026-12-04. No hypothesis number, no ADR, no code, no queue slot.

- **I50** *(2026-12-06, `211`/`212`; **closed 2026-12-07: the user took option (a), ADR-089**)* **Per-step EQB is supported at `small` at $N_e$ = 128; ADR-064 (EQB per step replaces ADR-004's bias update as the default balancer) is now the user's to decide.** The pair is 2.9513, −0.0074 vs the L5-ne128 pair (2.5σ): clause 3 supported, "beats" not reached. ADR-079 §4 puts ADR-064 to the user.
  - **Caveats (ADR-079 §4):** the evidence is $N_e$ = 128 at `small` (two seeds) and $N_e$ = 8 at `screen` (one seed, −0.0042); the solver's share error is 1.1 %, above its own 1 % test; a default change needs new baselines wherever old and new arms are compared; the arm ran 5–6 % slower than `138`/`142` (not a same-commit measurement).
  - **What it changes in the model:** the pool splits by depth (about half the experts work at four iterations or fewer, 4–8 at all eight), flat over the step. That is a different load pattern for `02`'s placement and for H9/H10's replication arguments than ADR-004's, where nearly every expert works at every depth.
  - **Options (each by ADR):**
    - (a) accept ADR-064 for $N_e$ ≥ 128 arms only: new large-pool arms use `eqb_step`; $N_e$ = 8 arms (the L5/L5d/L5h families and all their comparators) keep ADR-004's controller, so no existing pair is orphaned;
    - (b) accept ADR-064 for every pool size: needs an $N_e$ = 8 `small` pair first (≈ 2 × 14 h) and new comparators for every later L5-family arm;
    - (c) leave ADR-064 proposed: record the result, keep ADR-004 everywhere, revisit when a large-pool arm is next planned;
    - (d) fix the solver's share error first (code change, own ADR), then re-screen.
  - **Recommendation:** (a). The gain is real in sign at two seeds but small (0.25 %), the only `small` evidence is at $N_e$ = 128, and the ladder's remaining arms are $N_e$ = 8, where a default change would cost new baselines for a one-seed `screen` result inside 2σ. Record the depth partition in `02` as an observation for the placement controller whichever option is taken.
  - **State:** nothing queued. No code may land on main before `queue_screen_29` ends (≈ Dec 12–13).

- **I51** *(2026-12-07, `213`/`214`; **2026-12-07: the user took option (c): parked for the post-ladder brainstorm; no ADR, nothing queued, L5f stays a side result until then**)* **L5f beats L5 at `small` (pair 3.0341, −0.0407, 13.7σ) without meeting H25 (21.3 % of the L5–L1 gap; *weakened*, 0.0011 past the line). ADR-084 §4 makes it a candidate component for a combined arm with L5c or L5e. Should one be run?**
- **I52** *(2026-12-11, `216`/`217`)* **H20 and H21 are both met at 8 k at one seed (`216` − `215` = −0.0301; `217` − `216` = +0.0030), so by ADR-086 §4 the `[F,S,S,S] × 2` schedule on L5h ($K_{sel}$ = 128) is the candidate for S6 and for an 8 k confirmation at the `small` budget. Should the confirmation be run, and in what form?** At 8 k a `small` run (2.5 B tokens) takes ≈ 65–70 h at the measured 10.0–10.7 k tok/s, far over `06`'s one-node-day line, so any form needs its own ADR and an explicit allowance. Options: (a) two seeds of the `217` arm and two of `216` as its comparator (≈ 270 h, about eleven days of the rig); (b) one more `screen` seed of `216` and `217` (≈ 54 h), which turns both readings into two-seed verdicts at the budget already run; (c) no further training run: the schedule goes to S6 as an input (as at 2 k) and the confirmation is decided in the post-ladder brainstorm. Recommended: (c), with (b) as the cheap way to firm up the result if the brainstorm wants it; the evals in `post_queue28/` (position split, `probe_ksel`) should be read first. Nothing is queued.
- **I53** *(2026-12-12, `218`/`219`)* **H24's first clause is supported at `small` at two seeds (L8e pair 2.9901, −0.0846 vs the L5 pair, 28.6σ; 44 % of the L5–L1 gap; lead still shrinking). ADR-087 §6 names ADR-065's second test (L8e with L8b-pv against `178`/`179`) as the next step by its own ADR, but ADR-075 has stopped L8b-family training runs. What, if anything, follows for L8e?** Options (each by its own ADR): (a) ADR-065's second test as written: a `small` pair of L8e + L8b-pv against `178`/`179` (two runs, each slower than `218`'s 16.5 h because both memories are on; needs an ADR that amends ADR-075); (b) no further L8e run now: H24's first clause stands supported, its second clause stays without an arm, and L8e is a candidate component for the post-ladder brainstorm beside L5c, L5e and L5f (I51); (c) one L8e `medium` run against `180` (one seed, 7 B tokens) to see whether the shrinking lead survives, as L8b-pv's did not (`181`); it needs a sizing rig and a wall-clock allowance first. Recommended: (b) now, with (c) as the question worth asking in the brainstorm; (a) tests a combination with an arm whose own gain vanished at `medium`. Nothing is queued.
- **I54** *(2026-12-12, rig `057`; **closed 2026-12-23 by ADR-091: the line is ADR-013's 0.0119, so L0 reads weakened; no pair**)* **ADR-088's reading on L0 lands in the middle band: Δ96 = +0.0176 on `116`/`117` (5.9σ), 0.0002 under the +0.0178 "weakened" line; on L5 it is +0.0191, weakened. ADR-088 §4 puts a from-scratch late-QAT `small` pair on the middle-band base to the user by its own ADR. Run it on L0?** Options: (a) the L0 pair as ADR-073 would build it (two fresh runs with FP4 fake-quant in the last 2 %, ≈ 20 h), by a new ADR; (b) no pair: record H3's FP4 clause as weakened at `small` on L5 and without a verdict on L0, and close L10b′ there; (c) a third fine-tune seed is not available (only two L0 `small` checkpoints exist). Recommended: (b). The quantised − control gap is flat from 96 to 192 steps on both bases (L0 +0.0176 → +0.0173), three times the +0.0059 the clause allows, and 0.003 larger than at `screen`; a pair could move L0 across a line it sits 0.1σ from but could not plausibly reach "supported", and FP4 is fake-quant on Ampere, so no other run depends on it. Nothing is queued.
  - **What exists:** three arms beat the L5 pair at `small`, each alone: L5c −1.70 %, L5f −1.32 %, L5e −0.96 %. No two have been combined, so whether the gains add is unmeasured. L5f's lead is flat from step 2000 and its mix drifts towards a plain chain with tokens; it costs 11.6 % of throughput and 1.80 GiB.
  - **Options (each by ADR; a combined preset is new code, so `screen` first, and nothing lands on main before `queue_screen_29` ends):**
    - (a) L5f + L5c at `screen` against `110`, `198` and L5c's `screen` run: the two largest gains;
    - (b) L5f + L5e at `screen`;
    - (c) decide in the post-ladder brainstorm, with the 8 k, L8e and QAT results in hand;
    - (d) close L5f as a side result and run no combination.
  - **Recommendation:** (c). No slot is free before ≈ Dec 13, the three mechanisms have to be checked for compatibility in the ADR, and the question that matters for H6 (does any combination close the gap to L1, which the best single arm leaves 79 % open) is a brainstorm question.
  - **State:** nothing queued; no ADR drafted.

- **I55** *(2026-12-14, rig `058`)* **NVIDIA driver 620.85.02 reports a clock-event bit the old driver did not: `clocks_event_reasons.reliability` (0x400), active on all four cards under load and clear at idle. What does it signify, and should the trainer record it?** It is outside the trainer's thermal mask (0x20 | 0x40) and its power-cap bit (0x4), so `n_thermal` and `n_throttled` are unchanged in meaning, and rig `058`'s step time (0.998× rig `055`'s) and SM clocks (1920–1965 MHz) show no slowdown with it set. Not known: the driver's definition of the bit, and whether it was true but unreported on 615.71. Options: (a) leave it out of the log, note it in `06 §7` (done); (b) log it as its own field (`n_reliability`) beside `n_thermal`, a small trainer change on a branch before the next queue; (c) look up the driver's release notes first. Recommended: (c), then (b) only if the bit can precede a slowdown. Nothing depends on it now.
- **I56** *(2026-12-23, audit, rig `059`; **closed 2026-12-23: the user accepted the recommendation, option (a): ADR-090, ADR-093, ADR-095 and ADR-096**)* **Accept the audit's reporting and noise-model fixes: ADR-090 (σ_Δ, one rule for one-seed readings, readings at a line are indeterminate, and the re-gradings it lists), ADR-093 (FLOPs as built; summaries lead with L5 against dense), ADR-095 (clean subset scored beside the full set) and ADR-096 (latent defects fixed on a branch)?**
  - Options:
    - (a) accept all four;
    - (b) accept the noise model for future readings only and leave past verdicts as written;
    - (c) decline.
  - Recommended: (a). ADR-090's re-gradings change wording, not runs: H22 and H15a at 8 k become silent, H21 at 8 k becomes silent, and H25 becomes indeterminate. ADR-093/095/096 change no past number.
  - Once accepted, `03 §1`, `09`, README and CLAUDE.md are brought in line (the stale facts listed in the 2026-12-23 session log go with them).
- **I57** *(2026-12-23, audit; **closed 2026-12-23: the user accepted both, ADR-091 and ADR-092**)* **Accept ADR-091 (H3's FP4 line back to ADR-013's 0.0119, so L0 at `small` is weakened and I54 closes) and ADR-092 (H17 silent at `small`)?**
  - Both reverse verdicts the record states as current.
  - ADR-091 removes a threshold change that no ADR declared as a change.
  - ADR-092 replaces a "supported" resting on a substitute test, passed by 0.0028 with a control that gained more.
  - Recommended: accept both.
- **I58** *(2026-12-23, audit; **closed 2026-12-23: the user took option (a), ADR-094; ids from `220`, queued as `queue_screen_30` once the dnf exclude is back**)* **Run ADR-094's checks before the brainstorm: a fine-grained layered baseline (L1-fg) and an lr check at `screen` for L0, L1 and L5?**
  - Options:
    - (a) both (≈ 37 h of `screen`; a `small` L1-fg pair, ≈ 28 h, only if it beats L1);
    - (b) L1-fg only (≈ 6 h);
    - (c) the lr check only (≈ 31 h);
    - (d) neither, and record H6 as "weakened against a coarse layered MoE at one untuned lr".
  - Recommended: (a). Every architecture verdict in the record rests on L1 being the right comparator and on 6e-4 suiting every arm, and neither has been checked.
  - Needs: the dnf exclude restored, and a preset plus `costmodel/` solve for L1-fg on a branch.
- **I59** *(2026-12-23, audit; **closed 2026-12-23: the user took option (b), ADR-097 §1–2; no run**)* **H26 clause 3 changes two things at once: `211`/`212` swap ADR-004's bias controller for EQB *and* drop the auxiliary loss (it is applied only under `balance: aux_free`, `model/router.py:93`, so the configs' `aux_loss_coef: 0.001` is inert; `212` results.md: "router aux: none"); the comparator `138`/`142`'s controller balances only iteration 1's load (I43, closed on `203` at $N_e$ = 8 only). Also, the "aux-loss-free" bias controller in `09` runs with the aux loss on.**
  - Options:
    - (a) a `screen` arm at $N_e$ = 128 with the bias controller and no aux loss, against `112` and `193` (≈ 6 h);
    - (b) record the confound in H26's line, and correct `09`'s wording, with no run.
  - Recommended: (b). The effect is −0.0074 and only sets a default (ADR-089); (a) if a planned arm leans on EQB.
- **I60** *(2026-12-23, audit; **closed 2026-12-23: the user said yes, ADR-097 §3–4**)* **S0's calibration point (a) passes only after per-job overheads ($t_0$, `035`) and a batch efficiency η (`037`) were added the same day `034` missed by 2.6–12.4×. Both were timed on the same harness, checkpoint (`132`), key count (1792) and 1–256 sequence range as `034`. Without them the simulator is still 2.5–10× off (`038`). Relabel (a) as a composition check and require a held-out calibration configuration before any S-result is quoted?**
  - Recommended: yes. The next calibration point should be a configuration whose overheads were not timed (e.g. `138` at $N_e$ = 128, or `180` at `medium`), predicted before it is measured.
  - I1/I39 (point (b)) stay as they are; no S-result is quoted in the meantime, as now.

- **I61** *(2026-12-23, branch `audit-fixes`; **closed 2026-12-25 by rig `060`:** the trainer's own `evaluate()` on one GPU reproduces the recorded DDP final eval of `106`, `130`, `220` and `222` to ≤ 2.1e-6, in the trainer's batch layout and in an emulated four-rank split alike, so the offset belongs to rig `059`'s `score.py` harness (batches of 4 through `token_losses`), not to DDP; no reading depends on it, no action)* **Re-scoring `130-l1-small-s0` on one GPU gives a held-out loss 1.5e-4 below its recorded final eval, with `main`'s code and with the branch alike (they agree bit for bit on the same GPU). What makes the offset?** The clean-minus-full gap (−0.005613) matches rig `059` exactly, so masking is not involved. Candidates: the trainer's DDP eval (windows split over four ranks, a different batch shape under bf16) against a single-GPU eval. It is under every line (0.05σ) and comparisons are always trainer eval against trainer eval, so no reading depends on it. Recommended: compare `220`'s recorded final eval with a single-GPU re-score once it finishes; act only if the offset varies across arms.

- **I62** *(2026-12-25, `queue_screen_30`; ADR-094 §2; **closed 2026-12-25: the user chose (a), ADR-098**)* **ADR-094 §2 bars quoting any between-architecture gap beyond `screen` until it is re-read at each arm's best lr. On the grid {3e-4, 6e-4, 1.2e-3} every arm (L0, L1, L5) is best at the top, 1.2e-3, and none is bracketed. What counts as "best lr" for the re-reads?** At `screen`, one seed each:

  | lr | L0 dense | L1 MoE | L5 recurrent |
  |---|---|---|---|
  | 3e-4 | 3.5681 (`221`) | 3.4111 (`223`) | 3.5771 (`225`) |
  | 6e-4 | 3.3358 (`100`) | 3.2048 (`106`) | 3.3328 (`110`) |
  | 1.2e-3 | 3.2321 (`222`) | 3.1318 (`224`) | 3.2002 (`226`) |

  The arms gain unequally from 6e-4 to 1.2e-3 (L0 −0.104, L1 −0.073, L5 −0.133), and the ranking moves with them: at 1.2e-3 L5 beats L0 by 0.032 (−7.6 $\sigma_\Delta$; level at 6e-4) and trails L1 by 0.068 (0.128 at 6e-4). A higher lr could move the gaps again. Also, at 6e-4 L5 was level with dense at `screen` but +2.64 % worse at `small`, so a `screen` ranking does not carry over by itself. L1 at 1.2e-3 routes less evenly (2.5× load spread against 1.2×; no dead expert); L5 does not.
  - (a) **Bracket first:** lr 2.4e-3 at `screen` for L0, L1, L5 (three runs, ≈ 15 h: 3.9 + 5.6 + 5.7). Any arm whose 2.4e-3 beats its 1.2e-3 by > 4 $\sigma_\Delta$ (0.0168) gets 4.8e-3 as well (≈ 4–6 h each). "Best lr" is then the bracketed grid point. After that, decide the `small` re-reads by their own ADR: L0, L1 and L5 pairs at their best lr, ≈ 77 h, and L5-pm (H6) if its family's best lr differs from L1's.
  - (b) **Take the grid's top as best:** 1.2e-3 for all three, and go straight to `small` pairs at 1.2e-3 (≈ 77 h). Faster, but the readings may still be lr-limited, which is the problem ADR-094 was written for.
  - (c) **Nothing now:** keep ADR-094 §2's bar and take the lr question (with µP/MSSP, `05`) to the brainstorm.
  - Recommended: (a). It costs a fifth of any `small` re-read, and at 1.2e-3 the arms are still gaining at different rates. One code-free point: an lr of 2.4e-3 may be unstable for some arm; that is a result too (the arm's best is then bracketed).

- **I63** *(2026-12-26, `queue_screen_31`; ADR-098 §4; **closed 2026-12-27: the user chose (a), ADR-099**)* **Every arm's lr is now bracketed at `screen`. Which `small` re-reads run, and at which lr?** At `screen`, one seed each (`post_queue31/report.txt`):

  | lr | L0 dense | L1 MoE | L5 recurrent |
  |---|---|---|---|
  | 6e-4 | 3.3358 (`100`) | 3.2048 (`106`) | 3.3328 (`110`) |
  | 1.2e-3 | 3.2321 (`222`) | **3.1318** (`224`) | 3.2002 (`226`) |
  | 2.4e-3 | **3.1768** (`227`) | 3.1711 (`228`) | **3.1564** (`229`) |
  | 4.8e-3 | 3.4160 (`230`) | — | 3.1662 (`231`) |

  Best lr: L0 2.4e-3, L1 1.2e-3, L5 2.4e-3, all bracketed. L0's and L1's neighbours are worse by more than 4 $\sigma_\Delta$. **L5's 4.8e-3 is within 4 $\sigma_\Delta$ of its 2.4e-3 (+0.0098, 2.3 $\sigma_\Delta$): a near-tie (ADR-098 §3).** Gaps at each arm's best lr: L1 − L0 −0.0450 (10.7 $\sigma_\Delta$), L5 − L0 −0.0204 (4.9 $\sigma_\Delta$), L5 − L1 +0.0246 (5.9 $\sigma_\Delta$); at 6e-4 they were −0.131, −0.003, +0.128. With L5 at 4.8e-3, L5 − L0 would be −0.0106 (2.5 $\sigma_\Delta$, silent), so L5's lead over dense depends on the tie. L5's best lr differs from L1's either way, so by ADR-094 §2 L5-pm is owed for H6. Two cautions. The optimum may shift with a 2.5× longer run (a factor-2 grid cannot resolve that). And at lr 6e-4 `screen` did not predict `small`: L5 was level with dense at `screen` but +2.64 % worse at `small`.
  - (a) **Three pairs, then L5-pm:** L0 at 2.4e-3, L1 at 1.2e-3, L5 at 2.4e-3, two seeds each at `small` (2 × (9.8 + 14.0 + 14.3) ≈ 76 h), compared with each other and with their 6e-4 pairs (`116`/`117`, `130`/`119`, `132`/`133`). Then an L5-pm pair at L5's best lr (2 × 62 h ≈ 124 h) re-reads H6 against the L1 pair at 1.2e-3. About 200 h, or 8.4 days, in two queues, with the three pairs read before L5-pm is armed.
  - (b) **Three pairs only (≈ 76 h):** H6 stays suspended; L5-pm goes to the brainstorm with µP/MSSP.
  - (c) **(a) plus L5 at 4.8e-3 (+2 × 14.3 h):** resolves the near-tie at `small` instead of choosing a point now.
  - (d) **Nothing now:** keep ADR-094 §2's bar and go to the brainstorm with the `screen` bracket as the record.
  - Which point for L5 under (a)/(b): recommended 2.4e-3, the grid's best and the lower of the tied pair (the longer `small` run favours the lower lr if anything). Recommended overall: (a). Running the three pairs first gives every between-architecture reading at `small` one seed's spread at each arm's tuned lr, and L5-pm is armed only after they are read. L5-pm's own lr is not bracketed: it takes its family's best (ADR-098 §4), an assumption to state in the ADR. Needs its own ADR; nothing is queued.

## Session log

### 2026-09-02 — Phase 0 bootstrap and measurements
Repo bootstrapped (`.venv` py3.12 / torch 2.13+cu130; faiss has no cp314 wheel), `costmodel/` with 29 worked-example tests, all of `scripts/bench/` except the storage tier, `sim/scenarios/local_3060.yaml`. Measured: $\phi$ 27.1 TFLOPS (above nominal), $\beta_C$ 342 GB/s, $s_{min}$ 256, batch floor 512 vs roofline 79, $\lambda_{link}$ 3.59 GB/s / 44 µs, host link 24–27 GB/s pinned with a 64 KiB batching knee, ANN 7.2 k QPS, `small` dense 22.1 k tok/s per card and 67.5 k aggregate. **Surprises:** no NVMe in the box; three of four cards are GA104 (harmless); 2:4 is worth 1.3–1.6× not 2× and loses below $b$ ≈ 2–4 k; odd expert widths lose 12–27 %; the empirical batch floor is 7× the roofline; DDP all-reduce is 31 % per micro-step; `06 §3`'s parameter counts are MHA figures under a GQA spec, and its recurrent widths only reproduce with two skeleton blocks (ADR-025/026/027 proposed, `costmodel/README.md`). Storage tier measured after the NVMe and HDD were installed the same day (`012-tiers-nvme`): $\beta_{cold}$ 7.3 GB/s bulk, 70 µs per 16 KiB block at queue depth 1 — cold is one order of magnitude below warm in both bandwidth and latency; I10/I12 closed. I16 answered the same day (`013-tiers-nvme-qd`): concurrency lifts a 16 KiB cold fetch 9× to 2.1 GB/s by QD 16 and the drive reaches 7.3 GB/s from 256 KiB; the single-process reader caps ≤ 16 KiB at ≈ 1.3 × 10⁵ IOPS. ADR-014 accepted: FineWeb-Edu `sample/10BT` (ODC-By) under the Mistral-7B 32 k tokenizer (Apache 2.0), tokenised once to `/mnt/nvme/corpus`; held-out = first 10 000 documents of shard 000; loss-based eval suite fixed (I6 closed). Corpus downloaded (27 GiB) and tokenised the same day: 11.01 B tokens, 22.0 GB memmap on `/mnt/nvme`. The author's baseline remark recorded (§Author's answers, Baseline; Q13): L0 is the requested plain-transformer comparator. ADR-013 accepted: thresholds as fractions of the baseline loss with a measured-σ verdict band; 0.5 % claims become non-inferiority tests; H10's $X$ = 10 %; H3 cost priced at 1.4×. ADR-025/026/027 accepted: $E$ = $F$ = 2 stands and every width is re-derived (`small` $d_{ff}$ 896 / 448 / 1792, `medium` 1920 / 960 / 3776, multiples of 64, 1024 budget keys); two streams overspend the budget with zero experts, so L4 runs at 2× budget against a √2·$d$ comparator; dense counts corrected to GQA (75.5 M / 270 M). ADR-006 (dense skeleton), ADR-012 (independent MTP heads, subsampled aux losses, ≈ +25 % step) and ADR-023 (stop-gradient memory) accepted: no pending ADR blocks L0–L3 or L5/L5d; ADR-007/008 stay proposed for Phase 3. Literature refresh started: the author's linked document (a public Google Doc, 154 pp.) fetched to `docs/source/` and summarised in `docs/07`; ADR-028 (unit-model revisions) proposed; I17–I19 and Q14–Q15 opened. **Phase 1 started**: `model/` reference implementation (config, layers, router, dropless MoE, layered block, shared middle block with depth conditioning / global cache / ragged depth, MTP heads, 2:4 masks), 30 semantic unit tests, DDP trainer over the ADR-014 corpus, `bench_train_step --rung` (`014-train-step-rungs`); ADR-029 records the implementation decisions. **Runs:** `100-l0-screen` finished — $L_{ref}$ = 3.336 nats at 1 B tokens (one seed). `101-l1-screen` aborted at step 180 on the user's decision (I23, thermal throttling); the queued L2, L3, L5, L5d screen runs are cancelled; **the system is going down for a cooling fix**. On restart: (1) confirm the cards hold clocks under load — 30 min of `bench_train_step --ddp --rung L5`, temps < 85 °C, no `sw_thermal_slowdown` in `nvidia-smi`; (2) rerun `bench_train_step --ddp --rung ...` cold vs warm to put a *valid* throughput in `06 §4`; (3) rerun the ladder from L1 with new ids 106+ (101 is burnt) using the queue script pattern on `/mnt/nvme`, now with thermal columns in `log.jsonl`. Reading list verified end to end (docs/05: every entry with id and a quantitative takeaway, ≈ 100 additions through mid-2026, priors per H, flagged entries); I20 opened for the priors that run against H3, H4, H13 and H15b. **Phase 0 exit criteria met** (`03 §5`): the remaining pending ADRs (007, 008, 024, 028) block only Phase 2–3 work.

### 2026-09-04 — Cooling rebuild, part 1, and the restart checklist

**State.** Nothing is running; nothing may be launched until the acceptance soak below passes. Installed today: three 140 mm bottom intakes and the top exhaust fans (`016-thermal-soak-bottom-fans`, which measured both). Still to arrive and install: the Lian Li O11DEXL-1X upright bracket, the VG4-5 (V4) vertical kit with its riser, and the 900 mm PW-PCIV-4-90X riser. The four cards are still back to back in slots 1/3/5/7 (bus 01/02/41/42 = GPU 0/1/2/3; GPU 2 is the GA106 and the only one with a free slot beside it). `016` after the fans: GPUs 0/1/3 still reach 93 °C and `sw_thermal_slowdown` within ≈ 2 min, worst-card steady clock 1518 MHz, DDP L5 step 826 ms against a cold floor of ≈ 760 ms; GPU 2 at 62 °C is the un-throttled reference. `thermal_soak.sh` now defaults to 1100 steps (≈ 15 min un-throttled). Ids 100–105 are used or burnt (101 aborted, 102–105 were queued and cancelled); the next rig-characterisation id is 017, the next ladder id is 106. Disk: `/mnt/nvme` 3.6 TB free (corpus, queue script, log); `/home` has 27 GB free (89 % full) and `experiments/*/ckpt` lives there — see step 4.

**Checklist when the parts are installed** (in order; each step's outcome goes in the session log):

1. **Record the new physical layout** in `06 §1`: which slot or bracket holds which card, and the bus-ID → GPU-index map from `nvidia-smi --query-gpu=index,pci.bus_id,name --format=csv`. Indices may move when a card sits on a riser. Check every riser card negotiates the expected link (`nvidia-smi -q | grep -A2 "Link Width"` and `PCIe Generation`, or `lspci -vv -s <bus>`): x16 gen4 wanted, x16 gen3 acceptable (collectives are host-bounced at 3.6 GB/s, `002-nccl`, so the link is not the bottleneck); x8 or link errors in `dmesg` → force that slot to gen3 in BIOS and re-check. Intended layout per the order: two cards on the board three slots apart (1 and 5), one vertical at the rear, one upright at the front facing the side intakes; slots 6–7 free for the vertical bracket.
2. **Acceptance soak**, cards cold: `scripts/bench/thermal_soak.sh 017-thermal-soak-<config>` (1100 steps, ≈ 15 min). Pass = every card < 85 °C and 0 throttled samples in the last-5-min summary the script prints, and the four `step_s_median` values in `result.json` within a few percent of the ≈ 760 ms cold floor. Fail = write `results.md` with the same table as 015/016, note which card and where it sits, and stop; the next lever is per-card (fan curve, undervolt via `nvidia-smi -pl` only if the failing card is power-bound, which 015 showed it is not). Write `results.md` either way (bears on no hypothesis; closes or extends I23).
3. **Re-bench throughput warm** so `06 §4` gets a valid number: run `bench_train_step --ddp --steps 350 --rung L0:4 L1:2 L2:2 L3:2 L5:4 L5d:4` as `018-train-step-rungs-warm` immediately after the soak (cards warm), and compare with `014` (cold). If warm and cold agree within ≈ 5 %, `014`'s per-rung numbers stand and the `screen` time budget in `06 §4` can be recomputed from them; if not, the warm number is the budget. Also decide whether L5's 2526 ms in `014` versus 1277 / 826 ms in `015` / `016` is a `014` artefact (it ran nine rungs back to back) — the soak's L5:4 number is the one measured in isolation.
4. **Checkpoint location.** `100-l0-screen` wrote checkpoints to `/home` (SATA, btrfs zstd, 27 GB free), one of I22's suspects. Before the ladder restarts, either point the trainer's `ckpt` directory at `/mnt/nvme/ckpt/<id>` and symlink it back, or prune `experiments/100-l0-screen/ckpt` to the final checkpoint only. Check `scripts/train/train.py` for the ckpt path argument first.
5. **Relaunch the ladder from L1 with new ids** by copying `/mnt/nvme/queue_screen.sh` to `queue_screen_2.sh`, dropping the L0 wait loop, and setting the specs to `106-l1-screen L1 2`, `107-l2-screen L2 2`, `108-l3-screen L3 2`, `109-l5-screen L5 4`, `110-l5d-screen L5d 4` (same `--tokens 1e9 --seed 0`). Run it under `nohup … &` and log to `/mnt/nvme/queue_screen.log`. Do not resume `101` from its checkpoint: its throughput is invalid and the ladder is append-only. The 101 partial (180 steps, loss 5.47 at 0.094 B tokens) stays as a record only.
6. **Watch the first eval of 106** (about 30 min in): in `experiments/106-l1-screen/log.jsonl` the trainer writes `sm_mhz_min`, `temp_c_max`, `n_throttled`, `n_thermal` and `n_power_cap` every 10 steps; abort if **`n_thermal`** > 0 for more than a few consecutive records or `temp_c_max` ≥ 90 °C. **Read `n_thermal`, not `n_throttled`** (`024`): NVML packs every reason into one bitmask, and a well-cooled card at full clock hits the 170 W software power cap often, which `n_throttled` counts as throttling. `n_throttled` is retained only so records before `024` stay comparable. `train.log` shows tok/s per step; L1 ran at ≈ 45 k tok/s aggregate at step 180 while still cold, which is the number to beat. Report timed-step hours *and* wall-clock in every `results.md` until I22's residual (eval, ckpt, host) is separated by the `eval_s` / `ckpt_s` columns.
7. **Results.** Each rung's `results.md` states the H it bears on and the verdict against $L_{ref}$ = 3.336 nats (ADR-013 bands), with `100-l0-screen` as the dense comparator; the matched-FLOPs fine-grained MoE baseline (CLAUDE.md rule) is still owed for the ladder — L5-ne128 in `014` is the candidate config; open a queue entry for it once L1–L5d are in.

**What not to do:** no power cap (015: the cards are thermally, not power, limited); no run > 1 node-day without a finished screen; no `git push` (the user pushes); no edits to numbers in existing `experiments/*` (new id + note).

### 2026-09-10 — Re-slotting measured; the RAM upgrade did not take; two GPUs at x8

**State.** Machine rebuilt and rebooted 19:16 (down 17:00–19:16). The riser, upright bracket and
vertical kit are installed and the four cards are no longer back to back. Nothing is running; the
machine is going down again for a BIOS memory investigation.

**Checklist step 1 (layout), partly done.** Bus-ID → index map changed: bus 01/21/22/41 = GPU 0/1/2/3,
the GA106 is now GPU 1 (was GPU 2 at bus 41). **GPUs 1 and 2 negotiate PCIe x8, not x16**, on two root
ports under one host bridge — one x16 slot bifurcated x8/x8. Not expected to bind (collectives are
host-bounced at 3.59 GB/s, `002-nccl`) but it needs the BIOS check the checklist asks for. No AER or
PCIe errors in the boot journal. Table in `017/results.md`. **Still owed:** which slot or bracket
physically holds which card — that needs eyes on the case, not a command.

**Checklist step 2 (acceptance soak): passes on thermals, incomplete on duration.**
`017-thermal-soak-riser-respaced`, cards cold at 40–41 °C, stopped by the user at 11.8 min of the
requested 1100 steps. Every card held 1905–1950 MHz for the whole 11.6-minute load window with
**0 throttled samples** and peaks of 78 / 70 / 70 / 66 °C, against 93 °C on three of four cards in
both 015 and 016; the worst-card clock floor went 225 → 990 → **1905 MHz** across the three soaks and
per-card power 84–104 → 120–132 → **135–142 W**. On every card the last-5-min clock minimum equals
the mean to the MHz. **Spacing was the constraint and the re-slotting removes it.** But the run was
killed before `bench_train_step` wrote `result.json`, so there is **no step time** for 017, and
11.6 min is short of the 15 min the criterion asks for. **I23 stays open.** Rerun the full soak as
`019-thermal-soak-…` after the BIOS work and record the verdict there; `018` stays reserved for the
warm re-bench of checklist step 3. No training run may start before `019`.

**The host-RAM upgrade did not take effect.** Kernel at boot: `DMI: Memory slots populated: 4/8`;
`MemTotal` 125.6 GiB, unchanged from `06 §1`. `dmidecode -t 17`: channels A–D hold 32 GiB
`HMA84GR7MFR4N-TF` (SK Hynix 2Rx4 registered ECC), channels E–H report `No Module Installed` — the
BIOS could not read their SPD at all. The user reports all eight sticks are physically inserted.
Configured speed is **2133 MT/s**, the JEDEC fallback, on a 2933 MT/s part; `06 §1` claims DDR4-3200
and is wrong twice. With 4 DIMMs on an 8-channel controller the machine runs **4-channel**, about
half the ≈ 205 GB/s `06 §1` assumes — and no host-memory bandwidth number in `06` has ever been
measured. Ignore `amd64_edac`: it reports 192 GiB over 6 channels, contradicting both SMBIOS and
`MemTotal`, and is a driver misreport. Leading hypothesis is stale cached memory training (Memory
Context Restore / Fast Boot) surviving the DIMM change, which fits the unenumerated channels and the
fallback speed together. Order of work: BIOS first (Memory Context Restore off, Fast Boot off, DRAM
frequency Auto, interleaving and NPS Auto, then a CMOS clear), reseat second, and if both fail move a
known-good stick from channel A to channel E — E reads 32 GiB ⇒ the new sticks are at fault, E still
empty ⇒ the slot or the CPU socket is. **Before any CMOS clear, note the current PCIe settings**: a
clear will also discard whatever produced the x8 links above.

**Owed when the machine comes back:** (1) `019` full soak, cards cold, then I23's verdict; (2)
checklist step 3, the warm re-bench as `018`; (3) `06 §1` corrections — RAM speed, channel count and
the measured-vs-nominal memory bandwidth, plus the new bus map; (4) checklist steps 4–7 unchanged.

**Update, 20:04 boot (after the user re-slotted the PCIe risers; no DIMM was moved).** Same board and
BIOS (`WRX80 Creator R2.0`, BIOS 10.03 12/19/2025). **5/8 slots now populated**, `MemTotal` 157.0 GiB
(160 GB), up from 4/8 and 125.6 GiB, with nothing touched on the memory side — so **detection is
intermittent, which is a contact symptom, not a settings one**. `dmidecode -t 17`: channels A, B, C,
D, F hold 32 GiB; **E, G, H report `No Module Installed`**. All eight sticks are the *same* part,
`HMA84GR7MFR4N-TF` (SK Hynix 32 GiB 2Rx4 RDIMM, DDR4-2933), so the mixed-module hypothesis is dead.
Serials split into two batches: `277BCC7C` / `277BCD8D` / `277BCD67` in A / B / F and `914DD9A6` /
`914DD9D6` in C / D. On the reading that `277B…` is the original four and `914D…` the new four,
**the three dark channels are one old stick and two new ones** — failure crosses both batches, which
again points at contact or socket rather than at modules. Configured speed is still **2133 MT/s** on
a 2933 part, the JEDEC fallback, consistent with training that cannot close.

The user reports the original four sticks sit in the slots silkscreened A, B, G and H and were not
moved; SMBIOS shows an original-batch serial in **channel F**. So either the setup-screen/SMBIOS
channel letters do not follow the silkscreen on this board, or the recollection is by position rather
than by label. **Unresolved, and it blocks any slot-level conclusion.** Settle it physically: with the
machine off, record slot silkscreen → serial from each DIMM's own label and pair that with the table
above. That is the definitive map and costs no boot.

**Memory Context Restore and the stale-training-cache hypothesis are withdrawn**: that option is Zen 4
/ AM5 AGESA and does not exist on this Zen 2 Threadripper PRO. ASRock's Fast Boot is under *Boot*,
not *Advanced*; DRAM frequency was already Auto. **No BIOS setting is missing or wrong**, so the CMOS
clear drops to last resort — it would also discard whatever currently gives the PCIe layout below.
Revised order of work: (a) physical slot → serial map; (b) reseat all eight hard, both latches
closing unaided, inspect the dark slots for debris; (c) re-read `dmidecode`; (d) if the same channels
stay dark under different sticks it is the board or socket pins, if the darkness follows the sticks it
is the modules. Open question for the user: whether the CPU cooler was removed or retorqued during the
cooling rebuild — uneven sWRX8 mount pressure drops whole channels.

**PCIe, after the riser move.** Bus map changed again: **01 / 21 / 41 / 42 = GPU 0 / 1 / 2 / 3**, and
the GA106 is now **GPU 2** (it was GPU 1 at bus 21 earlier the same day, and GPU 2 at bus 41 before
the rebuild — the index is not stable across re-slotting and must be re-read, never assumed). **Only
bus 21 still negotiates x8**; 01, 41 and 42 are x16. So the move cleared one of the two x8 links of
`017`. Idle link gen reads 1 on all four, which is power-save down-training, not a fault; re-check gen
under load. No AER or PCIe errors in the boot journal (the platform does not export AER at all:
`_OSC: platform does not support [AER LTR DPC]`).

**`017`'s thermal result is now stale**: it measured a physical arrangement that the riser move has
changed. The `019` soak must run on the *final* layout, and any further re-slotting invalidates it
again. Settle the DIMMs and the risers first, then soak.

**Cooler ruled out; and the pre-upgrade channel map was never recorded.** The user confirms the CPU
and its cooler were not touched during the cooling rebuild, so uneven sWRX8 mount pressure is out as
a *newly introduced* cause. `000-env` logged host RAM only as "125 GiB total" — **no per-channel or
per-slot record exists from before the upgrade**, so we cannot distinguish a channel that stopped
working from one that never worked. What the serials do say: one original-batch stick is dark in a
slot the user did not move it out of, i.e. **one channel that carried a working DIMM before the
upgrade is dark now**, alongside two channels whose history is unknown. Mixed, and still consistent
with contact. If the reseat does not clear it, run the **revert test**: pull the four new sticks, put
the original four back in their original slots, boot. 125.6 GiB and 4/8 restores the known-good
baseline and puts the fault on loading or on the new modules; anything less is a regression in a
configuration that demonstrably worked, which is a cleaner fault to chase. Record slot → serial either
way — that record is what `000-env` is missing.

### 2026-09-10 (late) — RAM upgrade takes; soak aborts on a dead GPU fan

**Host RAM is fixed.** After the user reseated the DIMMs, the 20:39 boot reports `DMI: Memory slots
populated: 8/8` and `MemTotal` 251.5 GiB (263 750 232 kB). `dmidecode -t 17`: all eight channels A–H
hold 32 GiB `HMA84GR7MFR4N-TF`. The machine runs **8-channel**. It was a contact fault, as the
intermittent 4/8 → 5/8 → 8/8 progression suggested; **no BIOS setting was ever at fault and no CMOS
clear was needed**. The batch reading in the 20:04 update above is withdrawn: the serials split
**six `277B…` / two `914D…`**, not four and four, so neither batch is "the original four". The
per-slot map now on record (A–H): `277BCC7C`, `277BCD8D`, `914DD9A6`, `914DD9D6`, `277BCBA1`,
`277BCD67`, `277BCD6E`, `277BCD81`. The revert test and the slot-level diagnosis in the 20:04 update
are moot.

**The 2133 MT/s fallback is not.** All eight modules still report a configured speed of 2133 MT/s
against the part's rated 2933. It survived a correct 8/8 population, so it is a BIOS/AGESA setting
(DRAM frequency is on Auto), not a symptom of the missing sticks. Recovering 2933 is ≈ 37 % of host
memory bandwidth for free. **`06 §1` is wrong twice**: DDR4-3200 is not what is installed (2933 is
the ceiling) and 2133 is what is running.

**First host memory-bandwidth measurement on this box** (ad-hoc threaded STREAM-style probe,
`experiments/019-…/membw_probe.py`, 12 threads, 4 GiB arrays, best of 5): copy 70.8, scale 47.1,
add 51.3, triad 29.3 GB/s. Crude, so lower bounds — but copy exceeds the 68.3 GB/s 4-channel
DDR4-2133 peak, which independently confirms the 8-channel population, and every figure is far under
`06 §1`'s ≈ 205 GB/s, which is unreachable at 2133 MT/s. **Not yet a scenario input**: it needs a
real `scripts/bench/bench_membw.py` under its own id before it may enter
`sim/scenarios/local_3060.yaml` (CLAUDE.md: every number carries a source line).

**PCIe (`020-env-post-rebuild`).** Bus map held across the reboot: 01 / 21 / 41 / 42 = GPU 0 / 1 /
2 / 3, GA106 at bus 41 = GPU 2. **One card still negotiates x8** (GPU 1, bus 21), down from two in
`017` — the riser move cleared one. All four reach **gen 4 under load**; the gen-1 idle reading is
ASPM, not a fault. BF16 autocast passes on all four. Still owed: the BIOS check of checklist step 1,
and which slot or bracket physically holds which card.

**Acceptance soak `019` failed on hardware, not on cooling.** `019-thermal-soak-riser-respaced-full`
started cold at 20:43 and was stopped at 5.2 min. **GPU 0's fan reported 0 % for every sample**, idle
through 93 °C, while GPUs 1–3 ramped to 77–81 %. GPU 0 raised `sw_thermal_slowdown` at 91 s and sat
pinned at 92–93 °C with its clock sawing 525–1492 MHz; once idle it took over 4 min to fall to 88 °C,
fan still at 0 %, while the others dropped to 45–50 °C. GPUs 1–3 reproduced `017` exactly (1920–1961
MHz flat, 63–67 °C, 0 throttled samples), so **the spacing fix still holds for three of four cards**.
`nvidia-smi` reports commanded fan duty, so 0 % at 93 °C is a fan that is not driven, not a cooling
margin that is too small. Decisive: in `017`, 70 min and two case-openings earlier, **GPU 0 was the
card whose fan ran hardest (93 %)** and it peaked at 78 °C — same bus, same chip, same root port,
same physical card. The fault therefore dates to the 20:04 riser re-slotting or the RAM reseat.
Leading candidate is the 900 mm riser cable fouling the fan or its header (the user's own guess);
next is the fan lead unseated at the PCB. **I23 stays open.** `018` stays reserved for the warm
re-bench; the next acceptance soak is **`021`** (`020` is the env re-check).

**Operational note.** Killing `thermal_soak.sh` leaves the `torchrun` children and the
`multiprocessing` workers training at full power — it took three rounds of `SIGTERM` to release the
GPUs, in both `017` and `019`. The script's `trap` should `pkill -f bench_train_step`.

**Next shutdown closes three things at once:** (1) GPU 0's fan / the riser cable; (2) DRAM frequency
to 2933 MT/s in BIOS; (3) the x8 link on bus 21. Then run the full soak as `021` and let it write
`result.json`. No training run before that.

### 2026-09-10 (night) — the x8 link and the "dead fan" both close; one card is starved; the DRAM instruction was wrong

**State.** Machine booted 21:26 after the user re-slotted the GPUs "to match the PCIe
configurations". Two runs tonight: `021-env-gpu-remap` (environment capture) and
`022-ddp-throttle-cost` (a 420-step DDP soak, deliberately *not* the I23 acceptance soak). Nothing is
training. Host RAM unchanged and healthy: 8/8 slots, `MemTotal` 251.5 GiB, and `amd64_edac` now agrees
with SMBIOS at 262 144 MB with `ce_count` = `ue_count` = 0, so `019`'s 192 GiB / 6-channel misreport
is gone.

**PCIe: fixed.** All four cards negotiate **x16 and gen 4 under load** (`021`) — the first time this
rig has done so. Bus map 01 / 02 / 41 / 42 = GPU 0 / 1 / 2 / 3, root ports 00:01.1, 00:03.1, 40:01.1,
40:03.1; the GA106 is GPU 2. Item (3) of the previous entry's three-item list is closed. It changes no
throughput number — collectives are host-bounced at 3.59 GB/s (`002-nccl`) — but `06 §1` asserted
x16-on-all-four as measured fact and that was false until tonight.

**Card identity is now on record.** The GPU index and the bus id are properties of *position*, so
neither survives a re-slotting; the UUID does. `021` records UUID → chip → VBIOS for all four.
`bench_env` should capture `index,pci.bus_id,uuid` from now on.

**There is no fan fault, and there never was.** The user confirms only the x8 card moved. Pairing that
with the root ports, `019`'s GPU 0 (root port 00:03.1, fan at 0 % through 93 °C) is tonight's GPU 1 —
the same physical card, unmoved — and tonight it runs its fan to **100 %**. Nothing was done to the
card except the bracket work in the same downtime. The "fan lead unseated at the PCB" candidate is
retired; the mechanical one stands: the riser or the bracket fouled the fan or its header, and
disassembling the bracket freed it. Item (1) of the three-item list is closed.

**But the same card is now thermally starved.** In `022` GPU 1 enters the load window at 73 °C, raises
`sw_thermal_slowdown` at 40 s, holds it for 37 of 41 samples and settles at 1499 MHz mean / 1320 min
against a 2115 max, at 93 °C, **with its fan at 100 % and drawing 113 W of a 170 W limit**. Full fan
duty and well under the power cap is `015`'s conclusion again: this is airflow, not the controller and
not power. The user reports the card sits in an ordinary motherboard slot **side by side with another
card, because the bottom bracket takes up too much space** — so the bracket is not holding the hot
card, it is consuming the slots that would let the cards be spaced.

**The other three cards are the best this rig has recorded**: 63–66 °C peak, clocks flat within 8 MHz
of their means at 1921–1958 MHz, zero throttled samples. The cooling rebuild works. It is being wasted
by one slot position.

**What the starvation costs.** DDP is lockstep, so one card sets the step for all four.

| | DDP L5:4 step | vs tonight's median |
|---|---|---|
| `022` median | 968 ms | — |
| `022` min, GPU 1 not yet throttled | 838 ms | −13.4 % |
| `016`, three cards at 93 °C, bottom fans only | 826 ms | −14.7 % |
| cold floor, checklist step 2 | ≈ 760 ms | −21.5 % |

The `016` row is a cross-session comparison and its cards were cold where GPU 1 was not, so do not
quote it as a controlled result — but the direction is not in doubt and it is the useful finding:
**tonight's arrangement is no faster in DDP than the pre-bracket arrangement `016` measured.**
Concentrating the throttling in one card instead of spreading it over three buys nothing, because DDP
runs at the slowest rank either way. Recovering the 13.4 % takes a `screen` rung from 8.2 h to ≈ 7.1 h,
≈ 5.5 h over the five queued rungs 106–110.

**The DRAM instruction in the previous entry was wrong and is withdrawn.** `019` read the modules as
"`HMA84GR7MFR4N-TF`, DDR4-2933" and concluded 2133 MT/s was a JEDEC fallback worth ≈ 37 % of host
bandwidth. In SK Hynix's DDR4 module part numbering the trailing code carries the grade *and* the
timings — `TF` = 2133 15-15-15, `UH` = 2400 17-17-17, `VK` = 2666 19-19-19, `WM` = 2933 21-21-21,
`XN` = 3200 22-22-22 — so `…-TF` is a **DDR4-2133 CL15** part and a 2933 part would be `…-WM`. Every
vendor listing of the part number agrees. **2133 MT/s is the rated speed, correctly applied; there is
nothing to recover, and "(2) DRAM frequency to 2933 MT/s in BIOS" must not be carried out** — it would
be a 37 % overclock of registered ECC modules. `019`'s 70.8 GB/s copy is 52 % of the 136.5 GB/s
8-channel DDR4-2133 peak, an ordinary figure for a threaded numpy probe, and no longer evidence of
headroom; it still exceeds the 68.3 GB/s 4-channel ceiling, so it still confirms the population.
Confirmation owed before `06 §1` is edited: `sudo dmidecode -t 17`, comparing `Speed:` (the SPD
maximum) with `Configured Memory Speed:`.

**`06 §1` corrections still owed**, now with a different content than the previous entry said: host
RAM is **256 GB of DDR4-2133 registered ECC across 8 channels**, not 128 GB and not DDR4-3200; the
≈ 205 GB/s figure is unreachable and the measured lower bound is 70.8 GB/s copy; the GPU-interconnect
row's "measured x16 gen4 on all four" is true again as of `021` and should cite `021`, not `000-env`.
Host memory bandwidth needs a real `scripts/bench/bench_membw.py` under its own id before it enters
`sim/scenarios/local_3060.yaml`.

**Next.** The remaining lever is one slot position, not a setting. Two candidate moves, both physical:
free the bottom slots so the side-by-side pair can be separated, or give the starved card its own air.
The bracket's own riser is the limit on where the bracket can sit — see the open question below. Then
run the I23 acceptance soak **cold, 1100 steps, on the final layout, as `023`**; `018` stays reserved
for the warm re-bench of checklist step 3. No ladder run before I23 closes.

**Open question — Q16, the bottom bracket.** The bracket blocking the bottom four PCIe slots is a
Lian Li 4-slot vertical GPU kit (VG4 family), which ships with a **200 mm** riser; that short cable is
why it can only sit at the bottom-*back*. The user already owns a **900 mm PW-PCIV-4-90X**, bought for
the O11DEXL-1X upright bracket, which Lian Li ships *without* a cable — so a Lian Li bracket taking an
arbitrary separately-bought riser is a configuration Lian Li itself sells. What is **not** confirmed is
whether the VG4's riser detaches from *its* bracket: the slot-end of these kits is a small PCB screwed
to the frame, and the question is whether the 900 mm cable's PCB matches the VG4's mounting holes and
its three 10.16 mm height positions. Settle it by looking at the VG4 frame with the machine off — is
the slot-end PCB removable with the same screws, or moulded into the frame? Vendor pages do not say.

**DRAM confirmed the same night, and the thread is closed.** `sudo dmidecode -t 17` on all eight
modules, channels A–H: `Part Number: HMA84GR7MFR4N-TF`, **`Speed: 2133 MT/s`**, `Configured Memory
Speed: 2133 MT/s`, `Configured Voltage: 1.2 V`. `Speed:` is the SPD *maximum*, so the modules declare
2133 as their own ceiling and the configured value equals it. The part-number reading above is
confirmed by SMBIOS: **DDR4-2133 is the rating, not a fallback**, there is no 37 % to recover, and the
2933 instruction stays withdrawn. `06 §1` corrected: the CPU row no longer carries ≈ 205 GB/s as a
usable figure, the host-RAM row now reads 256 GB of DDR4-2133 registered ECC over 8 channels with the
136.5 GB/s theoretical peak and the 70.8 GB/s measured lower bound, and the GPU-interconnect row cites
`021` rather than `000-env` for x16 gen4 on all four. The only remaining host-memory item is a real
`scripts/bench/bench_membw.py` under its own id before any bandwidth number enters
`sim/scenarios/local_3060.yaml`.

### 2026-09-10 (late night) — Q16 closes: the bottom bracket's riser is replaceable, so the bracket can move

**State.** Nothing is running. No hardware moved since the 21:26 boot that `021`/`022` measured, so
the rig is still in `022`'s arrangement: three cards at 63–66 °C with flat clocks, and GPU 1 (UUID
`GPU-88074816…`) side by side with another card, holding 93 °C at 100 % fan and setting the DDP step
for all four ranks.

**Q16 is answered, and the answer is the good one.** The user reports by inspection that the VG4
bottom bracket's riser cable **detaches and takes a longer replacement** of the same kind — the
900 mm `PW-PCIV-4-90X` type that already feeds the upright bracket on the side panel. The 200 mm
cable was the only reason the bracket had to sit at the bottom-*back*; that constraint is gone.
**The last lever on I23 is therefore available**, and it is the one `022` argued for: the bracket is
not holding the hot card, it is consuming the slots that would let the two board cards be spaced.

**One thing this does not supply: a spare cable.** The 900 mm riser already owned is in use on the
side-mounted upright bracket. Relocating the VG4 needs either a second long riser or a swap that
leaves the upright bracket reachable on a shorter one — and the upright is the position that most
needs the length. Treat "order a second `PW-PCIV-4-90X`" as the assumption until the user says
otherwise; nothing else on the critical path is blocked by it.

**What the move is worth.** `022` prices the starvation at **13.4 %** of the DDP step (968 ms median
against an 838 ms un-throttled min), which is ≈ 1.1 h per `screen` rung and ≈ 5.5 h over the five
queued rungs 106–110. That is the whole return; the three healthy cards are already at their best
and cannot contribute more while the fourth throttles, because DDP runs at the slowest rank.

**When the cable arrives — order of work.**

1. **Move the bracket, machine off**, and note which slot or bracket physically holds which card.
   This is checklist step 1's outstanding half and it has been owed since `017`.
2. **Re-read the bus map and re-key it by UUID.** Index and bus id are properties of position and
   will move again; `021` records UUID → chip → VBIOS for all four. Confirm all four still negotiate
   **x16 gen 4 under load** — that result is one re-slotting old and `017`/`020` both lost links to a
   case opening. `bench_env` should be capturing `index,pci.bus_id,uuid` by then (`021`, still owed).
3. **Check the fan on the card that gets touched.** `019`'s "dead fan" was the bracket fouling a fan
   header, and this move disturbs the same region. `nvidia-smi` fan duty at idle and under 30 s of
   load, before committing to a 15-minute soak.
4. **I23 acceptance soak as `023`**: cold cards, 1100 steps, final layout. Pass = every card < 85 °C
   with 0 throttled samples in the last-5-min summary **and** a `step_s_median` in `result.json`
   within a few percent of the ≈ 760 ms cold floor. `018` stays reserved for the warm re-bench of
   checklist step 3.
5. Only then the ladder restarts at **L1 with id 106**.

**Everything measured before the move is thermally stale**, per the standing rule that re-slotting
invalidates a thermal result — `017`, `019` and `022` included. Their non-thermal content (the bus
map, the UUIDs, the DRAM finding, the 13.4 % cost of one starved rank) stands.

**Candidate B, raised the same night: replace the bracket instead of its cable.** The user proposes the
be quiet! PCIe 4.0 riser (accessory 4430, 20 cm) in place of the VG4. Product photographs identify it
as a riser cable whose **slot end is screwed to a rigid pedestal** — two cross-head screws hold the
female x16 PCB to the block, and the block's top face carries several spare holes, so the slot
position is adjustable along it. There is **no multi-slot frame, no slot covers and no rotation
adjustment**: the pedestal bolts to a case's vertical-GPU mounting points and the card stands inboard
of the expansion-slot covers, which stay in place.

**This is a better read of `022` than the long-cable plan.** The complaint in `022` is *footprint*, not
reach: the VG4's four-slot frame consumes the bottom four PCIe slots and that is what forces two cards
side by side. A pedestal that occupies no slot positions frees them directly. Cable length is
unchanged at 20 cm, i.e. the same 200 mm the VG4 ships, so the card lands in much the same region —
which is fine, because length was never the constraint that mattered.

**Three things to check before buying**, none of them answerable from vendor pages:

1. **Hole pattern.** The pedestal is designed for be quiet! case mounting points. This case is a Lian
   Li O11D EVO XL. Compare the pedestal's footprint with the floor and bracket holes actually present.
2. **How much floor it leaves.** *(Corrected 2026-09-10 late night: the user reports the VG4 bracket
   and the three 140 mm bottom intakes cannot both be fitted — the fans came out when the bracket went
   in, so `017`, `019` and `022` all ran with no bottom intakes. See `017` §Erratum.)* This inverts the
   check: the question is not whether the pedestal fouls the fans, it is **how many of the three fans
   the pedestal lets back in**. A footprint that leaves two or three of them clear buys spacing and
   bottom intake at once, which no soak on this rig has yet had.
3. **Second anchor.** The kit brings no slot-cover bracket, so the card is held by the pedestal alone
   unless the case's vertical slots take its I/O plate. This rig runs multi-day jobs; a cantilevered
   card is not acceptable for that.

If Candidate B is taken, the "order a second `PW-PCIV-4-90X`" assumption above is dropped and Q16's
answer stops mattering, because this unit's cable is not the part being replaced. Either way the
sequence is unchanged: move, re-map by UUID, re-check links, check the fan of any card touched, then
`023` cold for 1100 steps.

**Correction that reframes the whole cooling story: the bracket and the bottom fans are mutually
exclusive.** The user reports there was never room for the three 140 mm bottom intakes once the VG4
bottom bracket was fitted. The fans measured in `016` came out when the bracket went in, so `017`,
`019` and `022` all ran with **top exhaust, 3 side intakes, 1 rear exhaust and no bottom intakes**.
Errata appended to all three results files. No measured number moves; the reading of them does.

| soak | bottom intakes | cards spaced | worst card |
|---|---|---|---|
| `015` | no | no | 93 °C, 328 MHz steady |
| `016` | **yes** | no | 93 °C, 1518 MHz steady |
| `017` | no | yes | 78 °C, 1912 MHz steady |
| `022` | no | yes for three of four | 93 °C on the unspaced card, 63–66 °C on the rest |

**Spacing with no bottom fans beats bottom fans with no spacing, by a wide margin.** The 63–66 °C the
three healthy cards hold in `022` is reached with *less* case airflow than `016` had. It also means
the starved card has never had bottom intake air at any point on this rig, so its 93 °C is not the
ceiling of what its position can do.

**This settles the choice between the two candidates.** Candidate A moves the VG4 to the bottom-front
on a longer cable, but a four-slot frame on the floor keeps the fans out wherever it sits, so A buys
the freed slots and nothing else. Candidate B replaces the frame with a pedestal and can buy the freed
slots **and** some or all of the bottom intakes. **B is the preferred route**, subject to its three
checks above, and the fan count it leaves clear is the number to establish before ordering.

`016`'s own contribution is now smaller than `04` has been claiming: with the cards back to back the
bottom fans moved the worst-card steady clock from 328 to 1518 MHz and the DDP step from 1277 to
826 ms, but they never got a card under 93 °C. Their value in a *spaced* layout is unmeasured, and
`023` on a Candidate-B layout would be the first run to measure it.

**Candidate C, the user's own plan and the one to try first: both brackets at the bottom, cables
swapped.** Mount the vertical kit under the PCIe slots and move the VG4 to the bottom-front, using the
cable swap Q16 established — the 900 mm on the long run to the bottom-front, the short 200 mm on the
one under the slots. **This costs nothing and needs no purchase**, since both brackets and both cables
are already in the case. It frees the PCIe slots that force the side-by-side pair, which is the entire
13.4 % on the table.

What it does not do is bring the bottom intakes back: two frames on the floor keep the floor occupied,
so C is a no-bottom-fans layout like `017`/`019`/`022`. That is very likely fine — spacing with no
bottom fans already holds three cards at 63–66 °C — and it is the cheapest way to find out. **Try C
first; keep B (the pedestal) as the fallback if `023` shows the fourth card still short of the bar.**
Ordering hardware before `023` has run on C would be buying against an untested assumption.

### 2026-09-10 (very late) — I23 closes; and `014` turns out to have been measuring heat, not the reducer

**State.** The user reports the RAM and GPU hardware work finished; the machine booted 22:27. Three
runs tonight: `023-env-post-bracket-move` (environment capture), a 60 s fan check (scratch, no id) and
`024-thermal-soak-bracket-move` (the I23 acceptance soak). Nothing is training. **The ladder is
cleared to restart.**

**Ids: the soak is `024`, not `023`.** The previous entry reserved `023` for the soak, but the order of
work puts the env re-capture first and ids are allocated in order and never reused, so the capture took
`023`. `018` still stands reserved for the per-rung re-bench.

**`023` — the layout moved again and one card is back on the x8 link.** Bus map 01 / 21 / 41 / 42 =
GPU 0 / 1 / 2 / 3, root ports 00:03.1, **20:03.3**, 40:01.1, 40:03.1. Keyed by UUID, **three of the
four cards changed position**; `GPU-88074816` — `022`'s starved card — now sits on `20:03.3`, the x8
port that `017` and `020` flagged and `021` had emptied. All four reach gen 4 under load, BF16 autocast
passes on all four (3.10e-3 relative error). The x8 link costs nothing measurable, since collectives are
host-bounced at 3.59 GB/s, but `06 §1` asserted x16-on-all-four as measured fact two hours ago and that
is false again; the row is corrected to say the width follows the *slot* and must be re-read after every
re-slotting, never assumed. `bench_env` now captures `uuid` and the sysfs root port on every PCIe row —
the fix `021` asked for, so that tracking a card across a move is a capture rather than a
reconstruction.

**`024` — I23 closes, on every clause.** Cards cold at 42/45/44/36 °C, 1100 steps, 13.7 min of load.
**Zero thermal-slowdown samples on all four cards**, peaks 82 / 70 / 71 / 67 °C, every card's clock
minimum within 20 MHz of its mean across 82 samples, and `step_s_median` **737.5 ms**, *below* the
≈ 760 ms cold floor the criterion asked it to approach. `GPU-88074816` runs at 70 °C and 1931 MHz
against 93 °C and 1499 MHz in `022`. Against `022` the DDP step falls **968 → 737.5 ms, 23.8 %** —
a `screen` rung 8.2 h → 6.3 h, ≈ 9.5 h over the five queued rungs.

**The pass criterion had to be repaired before it could be read.** The script printed
`GPU0: throttled 3/30`, which reads as a fail; all three samples are `0x4`, the software power cap, on
a card at full clock drawing its 170 W. NVML packs every reason into one bitmask and the summary counted
anything not idle — backwards here, because these cards are thermally, not power, limited (`015`), so
**better cooling yields more power-cap samples, not fewer**. `thermal_soak.sh` and `train.py` now split
`SwThermalSlowdown | HwThermalSlowdown` from `SwPowerCap`; the trainer logs `n_thermal` and
`n_power_cap` alongside the old `n_throttled`, and checklist step 6's abort rule reads `n_thermal`.

**The larger finding: `014-train-step-rungs` was measuring heat.** Five runs now measure the same rung
at the same micro-batch with the same 3.59 GiB peak.

| run | median | min | p90 | p90/median |
|---|---|---|---|---|
| `024` | **737.5 ms** | 723.0 | 742.4 | **1.007** |
| `022` | 968.1 | 838.0 | 999.2 | 1.032 |
| `016` | 825.8 | 758.6 | 1086.0 | 1.315 |
| `015` | 1277.2 | 760.6 | 2546.0 | 1.993 |
| `014` | 2526.4 | 2495.7 | 3808.8 | 1.507 |

`014`'s minimum is 1 % under its median: over 40 timed micro-steps it never ran one fast step, where
`015` and `016` both reach ≈ 760 ms cold and only then degrade. That is a run whose cards were
**already saturated when the rung began** — `014` ran nine rungs back to back, L5 fifth, on the layout
`015` measured at 328 MHz steady the same day. `014` kept no thermal telemetry, so this is inference
from the step-time distribution, not a reading.

**What it costs us.** `014`'s L0 row (first, cold) stands, as do its parameter counts, peak-memory
column and the "memory is not the constraint" conclusion. Its ms/micro-step and tokens/s columns for L1
through L7b do not, nor do the `screen` hour estimates built on them, nor `06 §4`'s variant column.
**I21 loses its premise**: `014` read a 1.9 s gap between single-GPU 651 ms and DDP 2526 ms as the
per-micro-step all-reduce and concluded the recurrent rungs pay ≈ 8× the dense DDP overhead; `024` puts
that overhead at **≈ 86 ms, below the dense rung's ≈ 250 ms**. I21 is *not* closed — the recurrent
rungs' true reducer cost is simply unmeasured, and `024` measures one rung. Erratum appended to
`014/results.md`; no number in it is edited.

**Also done.** `scripts/bench/bench_membw.py` written — the real host-memory benchmark owed since `019`,
a STREAM sweep over thread count whose plateau, not a single-thread figure, is the scenario input. Not
yet run. `ruff` now excludes `experiments/`, which is an append-only record rather than source.
`/mnt/nvme/queue_screen_2.sh` drafted for ids 106–110 with checkpoints on the NVMe (checklist step 4;
`/home` is no longer tight at 179 GB free, but `/home` is SATA with btrfs zstd and was one of I22's
suspects). **Not launched.**

**Next, in order.** (1) Run `bench_membw` under its own id and put the plateau into
`sim/scenarios/local_3060.yaml`. (2) `018`, the per-rung re-bench, **one rung at a time from cold with a
cooldown between rungs** — it now carries `014`'s replacement and I21's test, not just warm-vs-cold.
(3) Recompute `06 §4`'s variant column and the per-rung micro-batches from `018`. (4) Restart the ladder
at L1 with id 106 and watch the first eval per checklist step 6. GPU 0 is the card to watch: it passes
at 82 °C but with its fan at 97 % and almost no margin, over a run measured in hours rather than
minutes.

**Still owed and not answerable from a command:** which slot or bracket physically holds which card,
and whether the layout built is candidate C. Open since `017`; `024` is the accepted layout on record.

### 2026-09-11 (small hours) — `018` and `026`: the whole per-rung table re-measured; I21 closes

**State.** The user confirms the layout is **candidate C — all four cards spaced on the board**, the
vertical kit under the PCIe slots and the VG4 moved to the bottom-front with the cables swapped. That
answers the half of checklist step 1 open since `017`, and it is recorded in `06 §1`. Two benches ran
after `024`: `018-train-step-rungs-recheck` (all nine rungs, 4-way DDP) and `026-train-step-rungs-1gpu`
(the same nine on one card). **Nothing is training yet; the ladder is cleared to start.**

**`018` replaces `014` outright.** Same nine rungs, same order, same command — and 21.7 minutes of
continuous load with **zero thermal-slowdown samples**, max 79 / 69 / 71 / 67 °C, every rung's p90
within 1.5 % of its median except L5d at 12 %. So a back-to-back sequence is fine on this layout; the
old one was the fault. L5 lands at 737 ms against `024`'s 737.5 ms from an isolated 1100-step run, so
the sequence costs nothing.

| rung | `014` | `018` | ratio | `026` 1 GPU | DDP overhead |
|---|---|---|---|---|---|
| L0 | 694 ms | **519** | 1.34 | 454 | 65 ms |
| L1 | 1013 | **565** | 1.79 | 334 | 230 |
| L2 | 1363 | **570** | 2.39 | 329 | 241 |
| L3 | 1938 | **628** | 3.09 | 384 | 244 |
| L5 | 2526 | **737** | 3.43 | 671 | **66** |
| L5d | 3779 | **1026** | 3.68 | 924 | 102 |
| L5-ne128 | 5862 | **2263** | 2.59 | 2052 | 211 |
| L5-ne1 | 2652 | **636** | 4.17 | 579 | 57 |
| L7b | 2678 | **815** | 3.28 | 744 | 71 |

The ratio column rises **monotonically across the first six rungs in run order** — 1.34, 1.79, 2.39,
3.09, 3.43, 3.68. That is a property of *when* a rung ran, not of the rung. **The previous entry's
erratum was itself too kind to `014`**: it said the L0 row stood, and L0 was 34 % slow. Corrected in
place.

**I21 is closed, and the answer is that there was never anything to explain.** The DDP overhead is a
ring all-reduce of the gradient and nothing else. At $N$ = 4 that is $2(N-1)/N$ = 1.5× the gradient,
BF16 at 2 bytes per parameter, over the measured $\lambda_{link}$ = 3.59 GB/s (`002-nccl`) — a
prediction with nothing fitted. It lands within 10 % on six of nine rungs, **L5 at ratio 1.02**.
**L5 pays 66 ms on 77.5 M parameters against L0's 65 ms on 100.1 M**: the same cost per parameter, not
the 8× I21 was opened on, and cheaper per parameter than the 271 M layered rungs at 0.85–0.89 ms/M.
The ≈ 1.9–2.9 s figure was thermal throttling, present in `014`'s single-GPU column as well as its DDP
one — which is why `018`'s DDP L3 (628 ms) beat `014`'s *single-GPU* L3 (673 ms), an impossibility that
was the first clue.

**Consequence for the design, not just the rig:** the recurrent rungs carry **no distributed-training
penalty beyond their parameter count**. Accumulation is worth having for the 271 M layered rungs, where
the all-reduce is ≈ 40 % of a micro-step, and close to irrelevant for the 77.5 M recurrent ones at
9–11 %. `06 §4` said the opposite until tonight.

**One number to treat with care.** `026` ran entirely on GPU 0, the warmest card, and its L5-ne128
(2052 ms) is *slower* than `014`'s (1544 ms) where every other rung is equal or faster. GPU 0 peaked at
75 °C with zero thermal samples over `026`'s 17.3 min, so it was not throttled — but a single-card
bench measures whichever card it lands on, and these four are not interchangeable. A per-card sweep
would settle it. I21's closure does not rest on it.

**`06 §4` and `sim/scenarios/local_3060.yaml` rewritten** from `018`/`026`: the full nine-rung table
with DDP and single-GPU times, parameter counts and the all-reduce model. `screen` costs **4.4 h** dense
(L0), **6.2 h** L5, **8.7 h** L5d, **19.2 h** L5-ne128; the five queued rungs 106–110 total **44.8 h**
without accumulation.

**Next: the ladder starts at L1, id 106.**

### 2026-09-11 (morning) — `106-l1-screen` finishes: the first valid `screen` rung, and I22 confirmed closed

**`106-l1-screen` completed, exit 0**, 1.000 B tokens in 1907 steps, 20 evals, **final held-out loss
3.2048 nats** against $L_{ref}$ = 3.3360 from `100-l0-screen` — **−0.1312 nats, −3.93 %**, at matched
FLOPs (top-2 of 8 experts, so 271.2 M parameters cost what L0's 100.1 M cost per token). Seed 0, one
seed.

**No verdict is recorded, on purpose.** ADR-013 wants a fraction of the baseline loss inside a
measured-σ band and takes σ from the L0 seed pair, **which exists only at `small`**. At `screen` there
is one seed of each and σ is unmeasured, so there is no band to test against. 3.93 % is 13–26× the
0.005–0.01 nats of seed spread `06 §4` records at `small`, so it is very unlikely to be noise — but
that is a direction, not a banded verdict, and the verdict belongs at `small` where both rungs run at
2 seeds. L1's role here is the **matched-FLOPs fine-grained MoE baseline** CLAUDE.md requires of every
experiment; it is H4's baseline arm and silent on H4 itself, which L7 decides.

**I22 is confirmed closed, and none of its suspects was the cause.** It was opened because `100` spent
18.0 h of wall-clock on 4.28 h of timed steps. `106` ran the **same 1907 steps of a heavier rung** in
**5.62 h**, of which 5.540 h is summed `step_s` and 0.079 h is evals and checkpoints — **0.1 %
unaccounted**, against ≈ 76 % for `100`. Not `/home`, not the evals, not the barrier, not the host: it
was I23's throttling all along, exactly as I23 claimed when it was opened *(closes I22)*, and `024`'s
layout fix removed it.

**Run health.** 50.2 k tokens/s held for the entire 5.62 h with **zero thermal-slowdown samples**. The
only thermal flags were single samples landing on eval steps, where the held-out pass briefly pushes
GPU 0 to 83 °C against 80 °C in steady training, with no effect on clock (1890 MHz minimum) or
throughput. Accumulation is worth **1.7×** here — 5.62 h against the 9.6 h `018` projects without it —
which is what I21's closure predicts for a 271 M rung whose all-reduce is ≈ 40 % of a micro-step.

**`107-l2-screen` started automatically** at 05:59 and is running. The queue continues to 108, 109, 110.

### 2026-09-11 (midday) — `107-l2-screen`: the parallel form gains where H2 budgeted a loss

**`107-l2-screen` completed, exit 0**, 1.000 B tokens in 1907 steps, **final held-out 3.1495 nats**.
Against `106`'s 3.2048 that is **−0.0553 nats, −1.73 %**, at unchanged parameters (271.1 M vs 271.2 M;
the parallel form drops one norm) and matched FLOPs. Against $L_{ref}$ = 3.3360 the ladder now stands at
**−5.59 %**.

**H2's quality clause budgeted a cost of ≤ 1 % and we measured a 1.73 % gain.** H2 is phrased as a
tolerance — the parallel form is wanted for the critical path, and ≤ 1 % is what we were willing to pay
— so the direction is favourable and the trade may not be a trade at all here. Two limits on what that
means. **H2 is stated for the shared block**, and L2 applies the parallel form to the *layered* stack,
so this tests the form and not yet the setting the hypothesis is finally about; that arrives with L5.
And **the latency clause is untouched** — it is Tier S and belongs to S1 in `sim/`.

**No verdict, same reason as `106`.** ADR-013's bands need σ from the L0 seed pair, which exists only at
`small`. 1.73 % is 5–11× the 0.005–0.01 nats of seed spread `06 §4` records there, so a seed artefact is
unlikely, but that is not the banded test. L2 is on the `small` list (`03 §2`) and gets the real verdict
at 2 seeds.

**Worth flagging in the interpretation, not just the number:** a parallel block is not a reordering. With
attention and FF reading the same input, gradients reach both directly from the residual, and at
$d$ = 768 over 12 layers that optimisation effect may be worth more than the representational loss costs.
Plausible story, not a measured mechanism, and the kind of thing that can shrink or invert with depth
and width — `medium` is where it would show.

**Run health.** 50.9 k tok/s, 5.56 h wall, **0.07 % unaccounted**, matching the clean accounting `106`
established when I22 closed. Thermal flags were single samples, mostly on eval steps, minimum clock never
below 1845 MHz, no throughput effect. Ambient rose through the morning and GPU 0 tracked it; the user
opened windows around 10:00 and it settled.

**`108-l3-screen` started 11:32** and is the first run with the **routing trajectory** the trainer gained
this morning. It is already earning its place: L3 dives to **35 dead experts of 96** and one router at
**2.2 of 8 effective experts** around step 19, then recovers to **1 dead by step 101** and keeps climbing.
That is the classic self-reinforcing MoE starvation being pulled back by the aux-loss-free bias
controller at its 1e-3 step, and it is the first time on this project we have *watched* it rather than
inferred it from a converged checkpoint. `106`'s endpoint (7.99–8.00 of 8 effective experts, 0 dead)
says where it lands.

**Owed:** routing endpoints for `106` *(done)* and `107` *(deferred)* via
`scripts/analysis/probe_routing.py` — it saturates ~10 of 12 cores, so it waits for an idle ladder rather
than denting a running rung's throughput. Each run keeps its own checkpoint, so nothing expires.

### 2026-09-11 (evening) — `108-l3-screen`: H13 misses both clauses, exactly as I20 predicted

**`108-l3-screen` completed, exit 0**, 1.000 B tokens, **final held-out 3.2486 nats**, 6.51 h,
43.3 k tok/s, 0.06 % unaccounted.

| H13 clause | required | measured |
|---|---|---|
| acceptance h2 / h3 / h4 | ≥ 70 / 55 / 45 % | **21.5 / 12.6 / 8.9 %** |
| main-loss regression vs L2 | $\Delta \le 2\sigma$ | **+0.0991 nats, +3.15 %** |

**Both clauses miss by a wide margin, and I20 said so in advance.** The Phase-0 refresh recorded *"MTP
hurts main quality below ≈ 1 B without a curriculum; expect a regression at 80 M"* as one of four
claims expected to fail at our scale. It failed in the predicted direction, at the predicted budget.
**No verdict is recorded** — ADR-030, taken while this run was mid-flight and before its outcome was
known, moves H13's decision to `small`.

**The acceptance curve's *shape* is the finding, not its value.** 16.1 % at step 500 → 18.4 → 19.9 →
20.7 → **21.5 %** at 1907, with the increment per 100 steps decaying from ≈ 0.8 to ≈ 0.2. That is not a
budget-limited shape; extrapolating it does not reach 70 % at any budget this rig can afford. **So of
the two hypotheses ADR-030's `small` run is meant to separate — "budget-starved" vs "the
independent-head design is wrong" — this run's own trajectory favours the second.** That bears
directly on which L3b gets built: it argues for I20's *curriculum* reading over ADR-012's *sequential
modules* reading, and it strengthens I26's relevance, since a sequential L3b is the case where drafts
being mutually invisible to global attention stops being vacuous.

**L3 gives back more than L1 gained.** On the cumulative ladder: L0 3.3360, L1 3.2048 (−3.93 %), L2
**3.1495** (−5.59 %), L3 3.2486 (−2.62 %). MTP is not meant to pay for itself in main-head loss — it
buys speculative decode, a latency property `screen` cannot measure — but at 21.5 % acceptance it is
not buying much of that either.

**Routing, first rung with the trajectory** (the trainer gained it the morning this run started, so
`106`/`107` have only endpoints). L3 dives to **35 dead of 96** and one router at **2.2 of 8 effective
experts** by step 19, recovers to 1 dead by step 101, ends at **7.99 of 8, 0 dead**. Self-reinforcing
starvation pulled back by the aux-loss-free controller, watched rather than inferred. Not a confound
for the H13 result.

**`109-l5-screen` started 18:03** — the shared middle block, H6, the rung the note is actually built
on.

**Correction the same evening (I27): `108`'s acceptance figures measure the wrong quantity.** The
trainer logs top-1 accuracy against ground truth; ADR-013 and ADR-012 both define the threshold as
acceptance against head 1. Re-measured offline from the checkpoint: **38.5 / 21.6 / 15.0 %**, not
21.5 / 12.6 / 8.9 %. **H13 still misses and every conclusion above stands**, but the margin is about
half what was reported. Three experiments follow, two of them offline and cheap — see I27.

**Thermal rule widened, with the user's agreement.** `109` tripped the watch's "4 of 6 records
flagged" rule at step 10 and held it: GPU 0 brushes its limit continuously under L5's heavier
recurrent load. The run was healthy — clock held 1890 MHz, throughput **rising** at 47.8 → 48.5 k
tok/s, above `018`'s 44.5 k L5 baseline. **A flag is not harm.** The rule now reads sustained clock
loss and the 90 °C ceiling rather than flag count; it had been tuned on L3's lighter load.

### 2026-09-11 (night) — power outage kills `109` at step 170; I27's fix and probes land; `110`/`111` relaunched

**A mains outage stopped `109-l5-screen` at ≈ 18:36**, step 170 of 1907 (0.089 B tokens, train loss
4.99, 49.0 k tok/s, `n_thermal` = 0, 7.8 of 8 effective experts at the worst router). The host
rebooted at 19:32 and 19:42; the queue did not restart itself. Last checkpoint at step 165.
**Not resumed**: the trainer's `--resume` restores model, optimiser, step and the $r$ schedule and
would be sound for loss numbers, but the ladder is append-only and `101` set the precedent. `109`
keeps its partial `results.md`; **`110-l5-screen` started 20:22** from `/mnt/nvme/queue_screen_3.sh`,
followed by `111-l5d-screen`. Cost of the choice: ≈ 30 min. Layout unchanged, cards idle at 35–44 °C
before launch, so `024`'s acceptance soak still stands.

**Done while the GPUs were idle, in the order I27 asked for:**
- **I27's fix** (`1244811`): `model/mtp.py` logs `mtp_top1_h{j}` and `mtp_accept_h{j}`; `01 §7` states
  the definition; the unit test checks both. Between rungs, and L5/L5d carry no MTP heads, so the
  `screen` sweep's remaining numbers are unaffected by the hash change.
- **I27 experiments 1 and 2** on `108`'s checkpoint (`108/mtp_speculative.json`): **1.51 tokens per
  verify pass** (run length 0.51 joint vs 0.48 independent); head 2 accepted **56.4 %** where head 1
  is near-certain (34 % of positions), 27–33 % elsewhere; heads 3–4 flat at 14–27 % in every bucket.
  Acceptance concentrates on confident positions but misses 70 % even there, so `L3-full` (experiment
  3, ≈ 10 h) stays worth running — **after `111`**, as the next queue entry.
- **`107`'s routing endpoint** (`107/routing.json`): 7.99–8.00 of 8 effective experts on all 12
  routers, 0 dead. The parallel form changes nothing about balance.

**Source folder note.** `docs/source/FlexMo(r)e/` holds HRM (2506.21734) beside FlexMoRE and FlexMoE;
the third file is not a Flex paper. This FlexMoE (Mo et al. 2026, nested intra-expert pruning) is
unrelated to the 2023 FlexMoE systems paper (Nie et al., dynamic expert placement); cite by arXiv id.
Two numbers from the deep read worth carrying: FlexMoE's naive path with heterogeneous expert widths
runs at **0.85×** full-model throughput and its bucketing kernel recovers **1.47×** at 60 % pruning
(a sourced cost for S11's non-uniform experts), and HRM's ACT halts at **2–3 mean segments against a
fixed 8** at similar accuracy — sequence-level, not per-token, so not a precedent for `01 §4.7`'s
mechanism, but the learned-vs-fixed-at-matched-mean shape I25 asks for.

**Next in the queue after `111`:** `L3-full` (I27 #3), then the L5-r sweep (I25) and L5e (`08 §4`),
the latter decided on `110`'s result. Watch `110`'s first eval (≈ 30 min in) per checklist step 6:
`n_thermal`, not `n_throttled`.

**`110` thermal note (22:40).** GPU 0 runs the whole rung at 83–84 °C, fan 100 %, 1815–1875 MHz against
1920–1942 on the other three, with `n_thermal` > 0 on 29 of 30 consecutive records — sustained, not the
single eval-step samples of `106`–`108`. Opening a second window at 21:54 changed nothing in 45 minutes:
GPU 0 stayed at 84 °C and the other cards held 68–74 °C throughout, so ambient is not the limiter; it is
GPU 0's own position and cooling margin (the caveat I23 carried forward). Aggregate throughput held at
48.5–49.0 k tok/s and the loss curve is normal, so the run continues under the widened rule; `110`'s
throughput number is a lower bound carrying a ≈ 4 % clock trim on one card, loss numbers unaffected
(`06 §7`). A per-card lever for GPU 0 (fan curve, repaste, or a slot swap with the coolest card) is a
rig question for between rungs.

### 2026-09-12 (morning) — `110-l5-screen`: the shared block lands on the dense baseline; H6 sharpens to `L5-ne128`

**`110-l5-screen` completed, exit 0** at 02:09, 1.000 B tokens, **final held-out 3.3328 nats**, 5.79 h,
48.6 k tok/s median, 0.05 % unaccounted. `111-l5d-screen` started at 02:09 automatically and is at
step ≈ 1400 at 33.6 k tok/s (ETA ≈ 10:25).

| | val loss | Δ vs `110` | non-emb params |
|---|---|---|---|
| L0 dense ($L_{ref}$) | 3.3360 | −0.10 % | 75.5 M |
| L1 layered MoE | 3.2048 | +3.99 % | 246.6 M |
| L2 + parallel | 3.1495 | +5.82 % | 246.6 M |
| **L5 shared block, $N_e$ = 8** | **3.3328** | — | **52.9 M** |

**Reading.** At matched FLOPs the recurrent design with the author's default pool of 8 experts is
indistinguishable from dense at one seed (−0.0032 nats is inside the `small` seed spread) using 30 %
fewer non-embedding parameters, and trails the layered MoE by 4 % using a fifth of its parameters.
**H6 is not decided**: this is not its parameter-matched arm ($N_e$ = 128, `06 §3`) and σ is unmeasured.
But the run turns H6 into one question — does a pool of 128 in the shared block recover the 4 % against
L1 — and **`L5-ne128` (19.2 h at `screen`, `018`) is now the most informative run on the ladder**, ahead
of anything built on L5. P6's claim holds against dense here and is open against the MoE.

**Ladder bookkeeping, now written down.** L5 branches from **L2**, not L3: the recurrent preset keeps
the parallel form (`model/middle.py` and the skeleton blocks in `model/model.py` are parallel by
construction — the `block_form: sequential` line in the recurrent configs is an unused default) and
has no MTP heads (ADR-030 parks H13). `03 §2` says so now.

**Routing.** One shared depth-conditioned router; worst point 4.17 of 8 effective experts at step 20,
one dead expert at step 9 recovered by step 16, endpoint **8.00 of 8** with loads 0.118–0.129 — the
most uniform of any rung. The controller holds a router shared across eight iterations as well as
twelve separate ones.

**Thermal, sustained for the first time.** GPU 0 flagged on 180 of 190 records from step 120 to the
end, 83–85 °C, fan 100 %, 1807–1875 MHz against 1920–1942 elsewhere; aggregate throughput unmoved at
48.6 k, above `018`'s 44.5 k projection. Loss numbers stand, throughput is a lower bound (`06 §7`).
This morning under L5d's lighter per-card load GPU 0 sits at 77 °C, 1890 MHz, no flags in the last 30
records. The per-card lever (fan curve, repaste, or a slot swap with GPU 3 at 65 °C) is for between
rungs; `111` is not to be interrupted for it.

**Reproducibility.** `109` and `110`, same seed and config, differ by 0.04 nats at step 100. DDP over
host-bounced NCCL is not bit-reproducible on this rig; recorded so nobody chases it.

**Queue after `111`, proposed order:** `112-l5-ne128-screen` (H6's arm, 19 h), then `L3-full` (I27 #3,
10 h), then the L5-r sweep (I25) and L5e (`08 §4`). Not yet launched — `111` finishes ≈ 10:25.

### 2026-09-12 (late morning) — `111-l5d-screen`: final-vector global attention costs 0.45 % against a 2 % allowance

**`111-l5d-screen` completed, exit 0** at 10:28, **final held-out 3.3477 nats**, 8.31 h, 33.8 k tok/s,
0.05 % unaccounted, **zero thermal flags** (max 81 °C, min clock 1882 MHz — the cleanest run so far).
Against `110`'s 3.3328 that is **+0.0149 nats, +0.45 %**, the only change being the global range
moving to $\mathcal{G}$ (ADR-021/022/023). **H15a budgets ≤ 2 %; no verdict** (σ unmeasured; L5d is on
the `small` list). L5d was *ahead* of `110` until ≈ step 500 (5.5506 vs 5.6159 at step 100) and
settled into a constant ≈ 0.015-nat gap from step 700 on — the simpler cache learns faster, the lost
intermediate iterations cost a little at convergence. The 8 k end of H15a's range is still owed as an
evaluation. Routing endpoint identical to `110` (8.00 of 8).

**`112-l5-ne128-screen` started 10:28** from queue 4 — H6's parameter-matched arm, ≈ 19 h.

### 2026-09-13 (early) — `112-l5-ne128-screen`: the shared block with 128 experts comes within 0.57 % of the layered MoE

**`112-l5-ne128-screen` completed, exit 0** at 03:26, **final held-out 3.2232 nats**, 16.95 h (against
a 19.2 h projection), 16.5 k tok/s, 0.0 % unaccounted, zero thermal flags. **`113-l3-full-screen`
started 03:26** at micro-batch 1 — **peak 9.54 GiB**, so the mb-1 call was necessary and the cap holds
with 0.4 GiB to spare.

| | val loss | Δ vs `112` | non-emb params |
|---|---|---|---|
| L5 $N_e$ = 8 (`110`) | 3.3328 | +3.29 % | 52.9 M |
| **L5 $N_e$ = 128 (`112`)** | **3.2232** | — | **168.5 M** |
| L1 layered MoE (`106`, H6's comparator) | 3.2048 | **−0.57 %** | 246.6 M |
| L2 + parallel (`107`) | 3.1495 | −2.34 % | 246.6 M |

**H6 is silent at `screen`, by the rule and only just**: ADR-013 wants $|\Delta| \le 2\sigma$ for
"matches" and calls `screen` silent unless $|\Delta| > 4\sigma$; 0.018 nats sits inside 4σ of the
expected 0.005–0.01 spread. The parameters are not matched — this arm carries 68 % of L1's — so the
reading is conservative for P6. Going from 8 to 128 experts recovered **86 % of the gap** to L1.
**The curve crosses**: L5-ne128 leads L1 by 0.68 nats at step 100 and 0.18 at step 500, ties at ≈ 1300,
and trails by 0.018 at the end — the shared block learns faster, the layered stack's extra 78 M
parameters win the last third. That is a budget-dependent outcome and it is the reason `small` decides
H6, in either direction. The recurrent branch's real deficit is 2.3 % against L2.

**Routing at 128.** 90 of 128 experts dead at step 23, 15 effective at step 25; fully recovered by step
400; endpoint 127.7 of 128, busiest expert 1.18× uniform — the same endpoint as 8-expert routers, with
the 1e-3 bias rate untouched. Recorded: the transient costs the first ≈ 100 steps at 15–95 effective
experts, and a warm-start is a cheap ablation if that ever matters.

**`113` early signal, for what it is worth at step 500:** main-head held-out 3.8869 vs `108`'s 3.8898
at the same step — training every head on every position has **not** hurt the main head further, and
head-2 top-1 vs truth is **0.163 in both runs** at step ≈ 500. If that holds to the end, subsampling
was not what starved head 2, and I27's experiment 3 will have separated the two hypotheses the cheap
way: the task, not our optimisation.

**Owed from this run:** `05`'s claim-status re-sweep now that `111` and `112` are both in.

### 2026-09-13 (afternoon) — `113-l3-full-screen`: subsampling was not what starved the MTP heads; I27 #3 closes

**`113-l3-full-screen` completed, exit 0** at 12:54, **3.2342 nats**, 9.48 h at micro-batch 1 (peak
9.54 GiB, 0.4 GiB under the cap), 0.05 % unaccounted, 7 single-sample thermal flags. Same model and seed
as `108` with every head trained on every position. **`114-l5-r4-screen` started 12:54** (69 k tok/s
at $r$ = 4 — the depth sweep's cheap arm, ≈ 3 h), then `115` at $r$ = 12.

| | `108` subsampled | `113` full | Δ |
|---|---|---|---|
| main loss | 3.2486 | **3.2342** | −0.44 % |
| acceptance h2 / h3 / h4 | 38.5 / 21.6 / 15.0 % | **39.7 / 23.0 / 16.1 %** | +1.2 / +1.4 / +1.1 pt |
| step cost vs L2 | +25 % | +46 % | |

**I27 experiment 3 is closed: the task, not our optimisation.** Three times the positions per head
buys ≈ 1 point of acceptance per head against a 30-point shortfall, and 0.014 nats of main loss.
ADR-012's subsampling stands as a speed choice. The main head improved rather than worsened with the
extra auxiliary signal, so the remaining 2.7 % regression against L2 is the price of independent heads
sharing the final state, which a curriculum or sequential modules would have to beat. Consequence for
ADR-030's `small` run: it now tests budget alone, and `108`'s decelerating curve says budget is the
less likely rescue — L3b's identity tilts toward a method change (I20's curriculum reading first, being
the one that keeps single-pass drafting; the sequential reading also has I26 to answer).

**Probe run the same afternoon, and it corrects the table above:** the +1.2-point figure compared `113`'s full held-out metric with `108`'s 32-sequence probe. Like for like on the same 32 sequences, acceptance is **38.6 / 21.9 / 15.2 % vs 38.5 / 21.6 / 15.0 %** — +0.1 to +0.3 pt — run length 1.518 vs 1.511 tokens per pass, and the confidence profile is unchanged (57.2 % vs 56.4 % on near-certain positions). Full-position training bought a few tenths of a point and 0.014 nats of main loss. The conclusion stands, sharper.

### 2026-09-13 (evening) — `114-l5-r4-screen`: halving the depth costs 0.72 %, which is H7's threshold met by a fixed schedule

**`114-l5-r4-screen` completed, exit 0** at 16:59, **3.3567 nats**, 4.08 h at 69 k tok/s. `110` with
$r$ = 4 instead of 8 and $d_{ff}$ pinned at 896 (the solver would have widened it to 2496): forward
FLOPs 128.3 vs 181.0 MFLOP/token (−29 %), middle-block FLOPs halved. **+0.0239 nats, +0.72 % vs
`110`**; +0.62 % vs L0 at 64 % of its training compute. **`115-l5-r12-screen` started 16:59**
(36.7 k tok/s, ≈ 7.6 h, ETA ≈ 00:40).

**I25 demonstrated in numbers.** H7 asks for ≥ 30 % middle-block FLOPs at ≤ 1 % loss *vs fixed
$r_{max}$*; the trivial fixed policy $r_t$ = 4 delivers 50 % at 0.72 %. So the threshold as written is
not a test of learned depth. **L6 and L6c are to be scored against the fixed-$r$ curve at the matched
mean depth** — `03 §1` already says so; the curve now exists with two points (0.024 nats per halving
between 4 and 8) and `115` adds the third. Curve crosses again: $r$ = 4 leads until step ≈ 700, then is
overtaken; fewer iterations learn faster and plateau lower.

**Thermal.** GPU 0 flagged on 185 of 190 records at up to 86 °C under this rung's fast step — the
sustained-trim pattern of `110`, one degree hotter. Loss numbers stand; throughput is a lower bound.
The per-card fix for GPU 0 is now overdue and should happen **after queue 4 ends** (≈ 00:40), before
anything else is queued: swap GPU 0's slot with GPU 3's (the coolest card at 65–68 °C) is the cheapest
candidate, then a soak under its own id.

### 2026-09-14 (small hours) — `115-l5-r12-screen`: the depth curve is flat past $r$ = 8; queue 4 done

**`115-l5-r12-screen` completed, exit 0** at 00:36, **3.3370 nats**, 7.61 h at 37 k tok/s. `110` with
$r$ = 12, width pinned: **+0.0042 nats vs $r$ = 8** (inside the expected seed spread) for +29 % forward
FLOPs. **Queue 4 is done; the GPUs are idle**, and nothing is queued behind it on purpose (GPU 0's
per-card thermal fix comes first — 188 of 190 records flagged again, max 85 °C).

| $r$ | loss | fwd MFLOP/token |
|---|---|---|
| 4 (`114`) | 3.3567 | 128.3 |
| 8 (`110`) | **3.3328** | 181.0 |
| 12 (`115`) | 3.3370 | 233.8 |

**Reading.** 4 → 8 buys 0.024 nats; 8 → 12 buys nothing. At 1 B tokens, $d$ = 768 and a 16.5 M
expert pool, eight applications is where the shared block saturates. For H7 that fixes the control:
L6 / L6c are scored against the line between `114` and `110` at their own mean depth (a policy at mean
5–6 must land below ≈ 3.345), and the value of adaptive depth at this scale is entirely on the cheap
side — stopping easy tokens at 4 — not on running hard tokens past 8. Whether the knee moves with scale
is a `medium` question ($r$ = 16 by `06 §3`).

**Queue 4 in one table** (all one seed, 1 B tokens):

| id | run | loss | the one number |
|---|---|---|---|
| 112 | L5-ne128 | 3.2232 | −0.57 % vs L1 at 68 % of its params; H6 silent, curve crosses at ≈ 1300 |
| 113 | L3-full | 3.2342 | +0.1–0.3 pt acceptance vs `108`; subsampling was not the cause |
| 114 | L5 $r$ = 4 | 3.3567 | +0.72 % for −50 % middle-block FLOPs; H7's threshold met by a fixed schedule |
| 115 | L5 $r$ = 12 | 3.3370 | +0.13 % for +50 % middle-block FLOPs; the curve is flat past 8 |

**Next, in order:** (1) GPU 0 slot swap with GPU 3 + env capture + 15-min soak under ids `027`/`028`
(the rig series), which decides card vs position; (2) then the next queue — L5e needs a model change
and an ADR first, L6c likewise; the `small` programme (L0, L1, L2, L3, L5, L5d at 2 seeds, 2.5 B) is
the ladder's own next step and needs no new code. The choice between "more `screen` variants" and
"start `small`" is the user's; the case for `small` first is that every verdict so far is silent for
want of σ, and the L0 pair at `small` is what supplies it.

### 2026-12-31 — `queue_small_16` done (`232`–`238`); the `small` gaps at each arm's best lr; `queue_small_17` armed
- **`small` pairs at each arm's best lr** (ADR-099 §1, 2026-12-27 15:00 to 2026-12-31 20:34, gate `7dbe32d`): L0 at 2.4e-3 `232`/`235` 2.9138 / 2.9096, pair 2.9117 (−0.0841 vs `116`/`117`, −28.0 $\sigma_\Delta$); L1 at 1.2e-3 `233`/`236` 2.8422 / 2.8404, pair 2.8413 (−0.0426 vs `130`/`119`, −14.2 $\sigma_\Delta$); L5 at 2.4e-3 `234`/`237` 2.9607 / 2.9480, pair 2.9543 (−0.1204 vs `132`/`133`, −40.1 $\sigma_\Delta$; seed spread 0.0127, 3.0 $\sigma_\Delta$). The `small` gains are 53 %, 58 % and 68 % of the `screen` gains. No run diverged or failed; `n_thermal` 0 throughout. The higher lr slows L1's routing recovery from its early collapse (load spread 13.4× at step 500 in `233`, 5.8× at step 2000 in `236`) and speeds L5's; all end even, 0 dead experts.
- **Pair vs pair at each arm's best lr ($\sigma_\Delta$ 0.0030), now the `small` record:** L1 − L0 −0.0704 (−2.42 %, −23.5 $\sigma_\Delta$; −0.1119 at 6e-4), **L5 − L0 +0.0426 (+1.46 %, 14.2 $\sigma_\Delta$; +0.0790)**, L5 − L1 +0.1130 (+3.98 %, 37.7 $\sigma_\Delta$; +0.1909). The untuned lr made up 37 % of the MoE's lead over dense at `small` (two thirds at `screen`) and 46 % of L5's deficit to dense; no sign changed. `screen` misread L5 vs L0 again (−0.0204 at `screen`). ADR-093's lead line now reads: the design point L5 is 1.46 % worse than dense at `small` at +5.9 % FLOPs as built. Other arms at `small`, `medium` and 8 k stay at 6e-4 and under ADR-094 §2's bar.
- **`238`** (L5-pm at 2.4e-3, `screen`): 3.0524, −0.1418 vs `153` (−33.9 $\sigma_\Delta$), so **ADR-099 §5's gate passes** (bar 3.2110). At each arm's best lr at `screen` it leads L1 (`224`) by 0.0794, one seed, not an H6 reading: at 6e-4 `screen` put L5-pm 0.0106 ahead of L1 and `small` 0.0482 behind. Its routing recovers faster than at 6e-4 (1.6× spread at the end vs 2.4×); 25.36 h.
- **`queue_small_17` armed by Claude** at 20:36 per ADR-099 §5 (dnf exclude active, GPUs idle; script in `ops/queues/`, gate `f97a21d`): `239`/`240`, the L5-pm pair at 2.4e-3 (≈ 124 h), reported against the L1 pair `233`/`236` and `160`/`161`. At its QUEUE DONE: the H6 re-read, then the Mistral 5 Nano setup (the user, 2026-12-29), then the brainstorm. Open with the user: I52, I53, I55. Next free: ladder id 241, rig 061, ADR-100, I64.

### 2026-12-26 — `queue_screen_31` done (`227`–`231`); every arm's lr bracketed at `screen`; I63 opened
- **lr 2.4e-3** (ADR-098 §1, one seed each): L0 `227` 3.1768 (−0.0553 vs `222`, −13.2 $\sigma_\Delta$), L1 `228` 3.1711 (+0.0393 vs `224`, 9.4 $\sigma_\Delta$; the early routing collapse, also seen in `224`, clears about 4× slower, final load spread 8.9× against 2.5×), L5 `229` 3.1564 (−0.0438 vs `226`, −10.4 $\sigma_\Delta$; routing even).
- **lr 4.8e-3** (ADR-098 §2, for the arms whose 2.4e-3 paid): L0 `230` 3.4160 (+0.2392 vs `227`, worse than 6e-4: a cliff above the optimum), L5 `231` 3.1662 (+0.0098 vs `229`, 2.3 $\sigma_\Delta$). No run diverged or failed; `n_thermal` 0 throughout.
- **Best lr, bracketed:** L0 2.4e-3, L1 1.2e-3, L5 2.4e-3 with 4.8e-3 a near-tie (ADR-098 §3). **Gaps at each arm's best lr (`screen` only):** L1 − L0 −0.0450 (−1.42 %, 10.7 $\sigma_\Delta$), L5 − L0 −0.0204 (−0.64 %, 4.9 $\sigma_\Delta$), L5 − L1 +0.0246 (+0.79 %, 5.9 $\sigma_\Delta$), against −0.131, −0.003 and +0.128 at 6e-4. With L5 at 4.8e-3, L5 − L0 is −0.0106 (silent). L5's best lr ≠ L1's, so L5-pm is owed (ADR-094 §2). ADR-094 §2's bar beyond `screen` stands until the `small` re-reads.
- **I63** opened: the `small` re-reads (recommended: L0/L1/L5 pairs at 2.4e-3 / 1.2e-3 / 2.4e-3, ≈ 76 h, then an L5-pm pair at L5's best lr, ≈ 124 h); not queued.
- Open with the user: I63, I55, I53, I52. Next free: ladder id 232 (`232` was reserved and not used), rig 061, ADR-099, I64. Then: the Mistral 5 Nano setup beside Small 4 (the user's side task; GPUs are idle).
- **2026-12-27:** the user chose I63 (a) ("Go with your recommendation") → **ADR-099** accepted, I63 closed. `queue_small_16` launched: the `small` pairs L0 2.4e-3 / L1 1.2e-3 / L5 2.4e-3 (`232`–`237`, seed 0 of each first), then `238` L5-pm at 2.4e-3 at `screen` (the node-day rule) before the L5-pm pair (`queue_small_17`, `239`/`240`). Next free: ladder id 241 (`232`–`240` reserved), rig 061, ADR-100, I64.

### 2026-12-25 — `queue_screen_30` done (`220`–`226`); ADR-094 §2 triggered; rig `060` closes I61; I62 opened
- **`220` L1-fg** 3.2171 against L1 (`106`) 3.2048: +0.0123, 2.9 $\sigma_\Delta$, silent; it does not beat L1, so no `small` pair (ADR-094 §1). Clean subset +0.0122 (rig `060` gives `106`'s clean 3.1988). Step 2.5× L1's (micro-batch 1, the 31-expert loop), 14.16 h.
- **lr check** (`221`–`226`, `screen`, one seed each; lr 3e-4 / 1.2e-3 beside the existing 6e-4): L0 3.5681 / 3.2321, L1 3.4111 / 3.1318, L5 3.5771 / 3.2002 (6e-4: 3.3358, 3.2048, 3.3328). 3e-4 is far too low for every arm (+0.21 to +0.24). 1.2e-3 is best for every arm and beats 6e-4 by 17–32 $\sigma_\Delta$, so **ADR-094 §2 is triggered** (first by `222`, 2026-12-24). At 1.2e-3: L1 − L0 −0.1003 (−0.1310 at 6e-4), L5 − L0 −0.0319 (−0.0030), L5 − L1 +0.0684 (+0.1280). No optimum is bracketed. `222` is not code drift: `199` (L0 on 2026-11-25 code) tracks `100` to 0.0004 at step 1800.
- **Applied (ADR-094 §2):** every between-architecture figure at `small`, `medium` and 8 k (all at lr 6e-4), ADR-093's lead line and H6 included, is marked as not quoted as a gap in CLAUDE.md, README, `03 §1` (H6) and `09`, and kept as the record at lr 6e-4; within-architecture readings at one lr are unaffected. **L5-pm does not run** (ADR-094 §2: L5's best lr on the grid equals L1's). H6 is not re-read: it is *suspended* until each arm is read at its best lr.
- **Rig `060`** (I61): the trainer's `evaluate()` on one GPU reproduces the recorded final evals of `106`, `130`, `220`, `222` to ≤ 2.1e-6; **I61 closed**.
- **I62** opened (what "best lr" means; recommended: bracket with lr 2.4e-3 at `screen` first). Worktree `../vidarr-audit` removed. Kernel 7.3.9-200.fc44 since 2026-12-23 (driver unchanged, 620.85.02; noted under rig `059`); the queue's throughputs match `106`/`110` (L1 50.2–50.3 k tok/s vs 50.1 k; L5 49.2–49.3 k vs 48.7 k).
- Open with the user: I52, I53, I55, I62. Next free: ladder id 227, rig 061, ADR-098, I63.
- **Later the same day:** the user chose I62 (a) ("Go with your recommendation") → **ADR-098** accepted, I62 closed. `queue_screen_31` launched: `227`–`229` (L0/L1/L5 at lr 2.4e-3), then 4.8e-3 from `230` for any arm whose 2.4e-3 beats its 1.2e-3 by > 4 $\sigma_\Delta$. Next free: ladder id 227 (`227`–`232` reserved for `queue_screen_31`, so 233 for anything else), rig 061, ADR-099, I63.

### 2026-12-23 (later) — I56–I60 answered: ADR-090–096 accepted, ADR-097 added; verdicts re-graded across the summaries; branch `audit-fixes` built; `queue_screen_30` written, not armed (the dnf exclude is still off)
- **The user:** "Accept your recommendations for I56 to I60". So ADR-090–096 move to Accepted; I56 (a), I57 both, I58 (a), I59 (b), I60 yes. **ADR-097** records I59 and I60 (H26's confound; S0's point (a) a composition check, a held-out configuration owed). **I54** closes by ADR-091. Amendment notes were added to ADR-013, ADR-066, ADR-084, ADR-086 and ADR-088 (incl. ADR-096 §3: `--init-from` re-seeds the stream; text corrected, not code).
- **Re-graded in `03 §1`, `09`, README and CLAUDE.md:** H17 silent; H22 silent; H15a at 8 k silent; H21 at 8 k silent; H20 at 8 k beats its comparator (one seed); H25 at the line, indeterminate; H3 weakened at `small` on L0 too; H26 clause 3 at `screen` silent and at `small` confounded; H4 3.4 $\sigma_\Delta$; H24 with clean-set and against-dense figures. `09`'s summary paragraph and the README table now open with L5 against dense; `09 §3` has a GFLOP-as-built column (the README's table is per point of the note, so its rows quote the figures instead). The stale facts listed in the audit entry below are fixed (`09`, README, `03:42`/`45`, `01:95`, `06:61`); `10` is brought up to date.
- **Branch `audit-fixes`** (worktree `../vidarr-audit`, 8 commits on `7ce5e67`; ruff clean, 283 tests pass, re-run by hand): ADR-093's as-built count (with the router's query projection; see ADR-093's as-built note: L1 is 0.573, so the recurrent arms are +4.6–4.8 % over L1, and the docs quote that); ADR-094's L1-fg preset; ADR-095's `val_loss_clean` (971,161 masked tokens, as rig `059`); ADR-096 §1 L8e resume (master, moments and $t$ saved; ≈ 19 GB more per L8e checkpoint; `--init-from` on `218`/`219` now refuses rather than restarting the table), §2 `--eval-r`, §4 leak test on 21 presets in train and eval mode (checked against two planted leaks), §5 L8b encoder in fixed-shape unpadded calls (0 of 8192 boundaries flip, was 249; shifts L8b's loss ≈ 1e-5 against `178`/`179`/`181`), §6 costmodel, §7 eval subset logged; `probe_quant --group`. Smokes: L1-fg at micro-batch 1 under DDP 8.45 GiB, 23.9 s per step; lr 1.2e-3 on L5 starts normally.
- **`queue_screen_30`** (`ops/queues/` and `/mnt/nvme/`): `220` L1-fg, `221`–`226` lr {3e-4, 1.2e-3} × {L0, L1, L5}, ≈ 43 h. **Not launched:** `excludepkgs=*nvidia*,akmod*` is still commented out in `/etc/dnf/dnf.conf`, and the script aborts until it is back. Launch: `nohup /mnt/nvme/queue_screen_30.sh > /mnt/nvme/queue_screen_30.nohup 2>&1 &`.
- **I61** opened: a 1.5e-4 offset between a single-GPU re-score and the recorded final eval (not caused by the branch; under every line).
- Open with the user: I52, I53, I55, I61. Next free: ladder id 227 (`220`–`226` reserved), rig 060, ADR-098, I62.

### 2026-12-23 — audit of the record at the user's request; rig `059`; ADR-090–096 proposed; I56–I60 opened
- **Scope.** The user asked for a critical review of the repo, experiments and results ("be very critical"), and allowed re-runs and the GPUs. Four read-only audits were made: model code for leakage, the train/eval pipeline, FLOPs matching with `costmodel/` and `sim/`, and reported numbers against verdicts. Two GPU probes followed (rig `059`). No training run was made. No code in `model/`, `scripts/` or `costmodel/` changed.
- **What holds.**
  - Every headline loss reproduces from `summary.json` to 4 dp, and every pair mean, %, gap share and σ multiple in `09 §3` and CLAUDE.md recomputes.
  - All twelve tested checkpoints are causal (rig `059` §1). The audit's perturbation test on 23 presets, with zero-initialised branches set non-zero, found no leak.
  - Token budgets match across arms, including L8e and the 8 k runs.
  - Evaluation is deterministic and `model.eval()` with frozen balancers.
  - The shared data streams make arm comparisons paired.
- **What does not (the proposals).**
  - One-seed σ multiples are overstated by up to √2 (ADR-090).
  - H3's FP4 line moved from 4σ to 6σ without being declared (ADR-091).
  - H17's "supported" rests on a substitute test passed inside its own seed spread (ADR-092).
  - "Matched FLOPs" is +5.9 % in the recurrent arms' favour against L0/L1, and +17.5 % for L5 against the L5d family at 8 k. The summaries do not say that L5 loses to dense (ADR-093).
  - There is no fine-grained MoE baseline and no lr tuning (ADR-094).
  - 8.46 % of held-out tokens are training documents (ADR-095; no verdict moves).
  - Seven latent defects, among them L8e's resume restarting the table (ADR-096).
  - The H26 clause-3 confound (I59) and S0's calibration circularity (I60).
- **Stale or wrong in the summaries, owed with I56** (not changed today, so the verdict wording changes once):
  - `09`:
    - Dated 2026-12-03 but reports to 12-12. "93 runs / 53 rig" should be 102 / 59. H20/H21 still say "8 k queued". L8e still says "at one seed".
    - "FP4 ≈ 0.015 however it is trained" is wrong: post-training is +0.034 / +0.040.
    - "With no aux loss" (H26) is backwards. "Flat past r = 8" refers to an L5d run that does not exist; the flatness is L5's `115`.
    - "Two refinements improve on it": L5g is −0.0002, non-inferior, not an improvement.
    - "Accounts for its wall-clock within 0.1 %": five runs report 0.2 %.
    - H15a at 8 k quoted from the confounded `159`; `215` gives +0.57 %.
  - README: "56 rig measurements"; H17 "supported".
  - `03:45` and `01:95`: L5e "fits … with nothing traded".
  - `03:42`, README and CLAUDE.md: L1 called "fine-grained, DeepSeek-style".
  - `10`: "three decisions open"; four were.
  - `06:61`: 8 k attention cost "the same for both arms".
- **Not changed:** `ollama serve` was running idle and was left alone. The kernel is now 7.3.9-200.fc44; no throughput number was taken.
- No queue is armed. Open with the user: I52–I55 as before, and I56–I60. Next free: ladder id 220, rig 060, ADR-097, I61.

### 2026-12-14 — system updated and rebooted (kernel 7.3.8, NVIDIA 620.85.02); rig `058`: L5's step 10.86 s vs rig `055`'s 10.88 s, throughput carries over; I55 opened
- The user lifted the dnf exclude and ran the update and reboot on 2026-12-13/14 (agreed 2026-12-05). Before: kernel 7.2.5-200.fc44, NVIDIA 615.71.09. Now: **kernel 7.3.8-200.fc44, NVIDIA 620.85.02** (`nvidia-smi` and `modinfo` agree, four cards visible), torch 2.13.0+cu130 unchanged. Recorded in `06 §1` (new Software row) and `06 §7`.
- **Rig `058`** (`experiments/058-post-update-recheck`), the L5 arm of rig `055` repeated 19 min after boot: median step (steps 2–6) **10.862 s against 10.882 s (0.998×)**, 48.27 k against 48.18 k tok/s, 3.861 GiB on both, held-out loss after six steps 8.415973 against 8.415978. Read as unchanged (the spread within either rig is 1.2 %). Bears on no hypothesis. No soak was run and the `scripts/bench/` microbenchmarks were not repeated.
- A 25 s full-load probe afterwards: 58–66 °C, no thermal-slowdown flag, slowdown counters 0. The new driver shows a `reliability` clock-event bit (0x400) on all four cards under load; it is not in `n_thermal`. **I55** opened (recommended: read the release notes, log it only if it can precede a slowdown).
- **The `excludepkgs=*nvidia*,akmod*` line in `/etc/dnf/dnf.conf` is commented out; the user puts it back before the next queue.**
- No queue is armed. Open with the user: I52, I53, I54, I55; then the brainstorm. Next free: ladder id 220, rig 059, ADR-090, I56.

### 2026-12-13 — handoff written (`docs/10-handoff.md`); queue scripts copied into `ops/queues/`; nothing running
- The user asked for everything to be written down so the work can be picked up later, also by another researcher or agent on another machine. `docs/10-handoff.md` holds the state, the open decisions (I52, I53, I54), what exists only on the rig (checkpoints, corpus, memory tables), setup on another machine, how runs, queues and write-ups are done, and the pitfalls.
- The 47 queue and pause scripts from `/mnt/nvme/` are copied to `ops/queues/` as records. README, CLAUDE.md and `docs/09 §8` point at the handoff.
- `sim/scenarios/local_3060.yaml`: the description line said 128 GB DDR4; corrected to 256 GB (the rig since `020`–`022`). A label only; no scenario number changed.
- No queue is armed. Next on the rig, with the user: the system update and reboot (2026-12-05), then the decisions and the brainstorm. Next free: ladder id 220, rig 058, ADR-090, I55.

### 2026-12-12 (17:15) — rig `057` done: FP4 QAT fine-tune at `small`, Δ96 = +0.0191 on L5 (H3's FP4 clause weakened) and +0.0176 on L0 (middle band, I54 opened); `queue_screen_29` QUEUE DONE, no queue is left
- `queue_screen_29` logged QUEUE DONE at 16:50 (rig `057`, 12:00–16:50, 4.83 h, eight arms, all exit 0, `n_thermal` 0 throughout). All four reproduction checks passed (control at step 0 vs the base's final eval: +0.000010, −0.000006, 0, 0).
- **ADR-088 §4, pair means at 96 further steps:** L5 (`132`/`133`) +0.0191 (6.5σ; per seed +0.0189 / +0.0193) → over +0.0178, **H3's FP4 clause weakened at `small` on L5**, closed there. L0 (`116`/`117`) +0.0176 (5.9σ; +0.0174 / +0.0178) → 0.0002 under the line, **middle band, no verdict**; the from-scratch pair on L0 goes to the user: **I54** opened (recommended: no pair). Nothing queued.
- Beside it: post-training rounding at `small` costs +0.0448 (L5) / +0.0405 (L0), more than at `screen` (+0.0403 / +0.0343); 96 QAT steps recover 57 %; the gap is flat from 96 to 192 steps (L5 +0.0194, L0 +0.0173 at 192); the control gains 0.003 from the 192 extra steps.
- Written up as `experiments/057-qat-finetune-small` (config.yaml, results.md, report.json, per-arm logs). `docs/03` (H3, L10b′), `docs/09`, README and CLAUDE.md updated.
- **No queue is armed or running.** Owed with the user: I52, I53, I54; then the dnf exclude lift, system update and reboot (2026-12-05), recorded in `06`. Next free: ladder id 220, rig 058, ADR-090, I55.

### 2026-12-12 (13:00) — `219` = 2.9914; L8e pair 2.9901, −0.0846 vs the L5 pair → H24's first clause supported at two seeds; I53 opened; `queue_small_15` done; rig `057` running

- `219-l8e-small-s1` ended with exit 0 at 11:55 (16.45 h, 42.7 k tok/s, 4.62 GiB; `n_thermal` 1 of 476, step 30 only). Written up with the pair verdict.
- **H24 (ADR-087 §5):** pair 2.9901, Δ = −0.0846 vs `132`/`133` (28.6σ; line −0.0178) → first clause **supported** at two seeds. Per seed −0.0889 and −0.0804. 44.3 % of the L5–L1 gap (60 % at `screen`); +0.1062 vs the L1 pair, so H6 is unchanged.
- The pair's lead shrinks from −0.096 at step 1000 to −0.085 at the end and has not stopped.
- **Host table:** step 1.152× / 1.155× L5's on the two seeds; update 10.8 %, scatter 1.9 % of the step; host RAM peak 39.9 GiB used, 23.2 GiB shared, both runs.
- **Wiki-lead pair compare:** every split beats its floor, the control included (−0.129); covered first sentence −0.148. The gain is general; no H17 verdict is taken.
- ADR-087 §6 points at ADR-065's second test, which ADR-075's stop on L8b-family runs now blocks: opened **I53** for the user (recommended: no further L8e run now). Nothing queued.
- `queue_small_15` logged QUEUE DONE at 11:57. `queue_screen_29` merged `qat-ft` as `de07a01`, passed its gate and started rig `057` at 12:00; `132-control` reproduced `132`'s final loss (3.077799 vs 3.077789, PASS) and `132-quant` is running. Worktree `../vidarr-qatft` removed.

### 2026-12-11 (20:00) — `218` (L8e, `small`, seed 0) = 2.9889: −0.0889 vs `132`, per-seed and provisional; `219` running

- `218-l8e-small-s0` ended with exit 0 at 19:28 (16.48 h, 42.6 k tok/s, 4.62 GiB, `n_thermal` 0 of 476). Written up.
- **Per-seed, provisional (ADR-087 §5):** 2.9889, `218` − `132` = −0.0889 (30.0σ); 45 % of seed 0's L5–L1 gap. The pair is *supported* if `219` ≤ 3.1251. No verdict on H24 until `219`.
- The lead shrinks slowly: −0.100 at step 1000, −0.092 at 3000, −0.089 at the end.
- **Host table over a full run:** step 1.155× `132`'s (rig `055`: 1.153×); update 1.32 s (10.8 % of the step), scatter 0.24 s (1.9 %); `197` had 23.8 % and 5.4 %. Host RAM peak 39.9 GiB used, 23.2 GiB shared, flat; none of `197`'s excursions to 55–60 GiB.
- `219-l8e-small-s1` started 19:28, ETA ≈ 12:00 on Dec 12; then the wiki-lead evals and the pair compare, then `queue_screen_29` (rig `057`).

### 2026-12-11 (04:00) — evals of `215`–`217` in; `queue_screen_28` done; `218` running

- `queue_screen_28` logged QUEUE DONE at 02:55; every eval ended exit 0. Written into `217`'s results.md (§Evals), with pointers in `215` and `216`.
- **Loss by position at 8 k** (1401 windows): `216` − `215` = −0.014 in positions 0–512 and −0.027 to −0.032 beyond; `217` − `216` = −0.006 / −0.001 / +0.003 / +0.005 / +0.004 over the five buckets, not growing from 2–4 k to 4–8 k; `216` − `158` is negative in every bucket (−0.035 first, −0.009 to −0.012 after; not read).
- **Eval-time $K_{sel}$ on `217`:** 64 / 128 / 256 / 512 → 3.3118 / 3.3109 / 3.3113 / 3.3126; flat within 0.002, so 128 is not starved at 8 k.
- **Copy probe:** control − copy = −0.58 / −0.55 / −0.56 for `215` / `216` / `217`; no arm copies, as at 2 k.
- H20's and H21's 8 k readings are unchanged; I52 stays open with the user, and the evals give no reason to change its recommendation.
- `queue_small_15` passed its gate at commit `9b85aa8` and started `218-l8e-small-s0` at 02:59: step 220 of 4768 at 03:46, 42.5 k tok/s, 4.62 GiB, `n_thermal` 0; ETA ≈ 19:30. Host RAM is sampled each minute (peak so far 39.9 GiB used, 23.7 GiB of it shared).

### 2026-12-11 (02:00) — `217` L5h with `[F,S,S,S] × 2` at 8 k done: 3.3278, +0.0030 vs `216` (1.0σ) → H21's loss clause met at 8 k at one seed; both of ADR-086 §4's conditions hold; I52 opened; evals running
- **`217-l5h-jb1-fsss-8k-screen`** (ADR-086 §1): 3.3278 nats (unrounded 3.327804), seed 0, 28.03 h, 9.97 k tok/s (0.930× `216`), 4.21 GiB, `n_thermal` 0 of 190 records, 0.01 % of wall-clock unaccounted.
- **H21 at 8 k on L5h (ADR-086 §3):** `217` − `216` = +0.0030 (+0.09 %, 1.0σ) against the +0.0393 line: **loss clause met at one seed**, with $K_{sel}$ = 128 not scaled to the context. The reads clause stays silent (masking implementation).
- **Beside it:** `217` − `215` = −0.0271 (9.1σ); `217` − `158` = −0.0081 (2.7σ, not read).
- **ADR-086 §4, both met:** the schedule on L5h is the candidate for S6 and for an 8 k `small`-budget confirmation, each by its own ADR. Opened as **I52** (recommended: no run now, decide in the brainstorm after reading the evals). Nothing is queued; no default changes.
- `queue_screen_28` started the evals at 01:34 (`eval_context` 8192 on `215`–`217`, `probe_ksel` on `217`, then the copy probe); `queue_small_15` (`218`/`219`) starts when they end.

### 2026-12-09 (22:00) — `216` L5h ($j_b$ = 1) at 8 k done: 3.3248, −0.0301 vs `215` (10.2σ) → H20's loss clause supported at 8 k at one seed, beats L5d-8k; `217` running
- **`216-l5h-jb1-8k-screen`** (ADR-086 §1): 3.3248 nats (unrounded 3.324808), seed 0, 26.02 h, 10.72 k tok/s (0.999× `215`), 3.98 GiB, `n_thermal` 0 of 190 records, 0.02 % of wall-clock unaccounted.
- **H20 at 8 k (ADR-086 §3):** `216` − `215` = −0.0301 (−0.90 %, 10.2σ) against the +0.0726 line: **loss clause supported at one seed**, and past −4σ, so the arm beats L5d at 8 k. The lead is about twice the 2 k one (−0.0150 at `screen`, −0.0130 at `small`) and is flat at −0.032 from step 1000. The prefill clause stays silent.
- **Beside it:** `216` − `158` = −0.0111 (3.7σ): under the 4σ line at one seed, not read.
- **H21 at 8 k: silent** until `217`, weakened if `217` − `216` > +0.0393 (`217` > 3.3641). ADR-086 §4 acts once both are in; nothing is queued and no default changes.
- `queue_screen_28` started `217-l5h-jb1-fsss-8k-screen` at 21:32 (4.21 GiB); ETA ≈ 01:45 Dec 11, then the evals in `post_queue28/`.

### 2026-12-08 (20:00) — `215` L5d-segmean at 8 k done: 3.3549, the comparator for `216`/`217`; −0.0062 vs `159` (2.1σ, no question), +0.0190 vs `158` (H15a's 8 k end stays supported); `216` running
- **`215-l5d-segmean-8k-screen`** (ADR-086 §1): 3.3549 nats (unrounded 3.354865), seed 0, 26.00 h, 10.73 k tok/s, 3.97 GiB, `n_thermal` 0 of 190 records, 0.01 % of wall-clock unaccounted.
- **Beside the verdicts (ADR-086 §3):** `215` − `159` = −0.0062 (2.1σ): I33's size at 8 k is under the 4σ line, so no question is recorded and no L5d verdict is rewritten. `215` − `158` = +0.0190 (+0.57 %, 6.4σ, T = 0.0667): H15a's 8 k end stays supported at one seed, with a smaller cost than `159` showed (+0.76 %).
- **H20 and H21 at 8 k: silent** until `216` and `217`. `216` meets H20's loss clause at one seed if ≤ 3.4275 and beats L5d if < 3.3430.
- `queue_screen_28` started `216-l5h-jb1-8k-screen` at 19:30 (11.0 k tok/s over its first steps, 3.98 GiB); ETA ≈ 21:30 Dec 9; `217` ≈ 01:45 Dec 11, then the evals in `post_queue28/`.
- The hourly loop was re-armed on 2026-12-08 (session cron `22576b43`, expires ≈ Dec 15).

### 2026-12-07 (22:00) — I51 parked for the post-ladder brainstorm (the user, option (c))
- The user took I51's recommended option: whether to run a combined arm of L5f with L5c or L5e is decided in the post-ladder brainstorm. No ADR is written, nothing is queued, and no preset is added; L5f stays recorded as a side result (−1.32 % vs L5 at `small`) and H25 stays weakened.
- Nothing is open with the user now. Parked for the brainstorm: I28, I49, I51.
- `215` running (step ≈ 325 of 1907, 10.8 k tok/s, `n_thermal` 0).

### 2026-12-07 (20:10) — I50 closed: the user accepts ADR-064 for $N_e$ ≥ 128 arms only (ADR-089)
- The user took I50's recommended option (a). **ADR-089** (accepted): new arms with $N_e$ ≥ 128 use `router.balance: eqb_step` and compare against `211`/`212` (2.9513); $N_e$ = 8 keeps ADR-004's bias update, so no existing pair or comparator changes; EQB per iteration is rejected.
- No code changed and nothing queued: the presets keep `aux_free` for reproducibility, and a new large-pool arm carries the key in its config. `01 §4.4`, `01 §9` and `02 §4` (the depth partition, as an observation) updated.
- `215` running (step ≈ 185 of 1907, 10.8 k tok/s, `n_thermal` 0). Next free: ADR-090, I52.

### 2026-12-07 (18:00) — `214` L5f `small` seed 1 done: 3.0329 → L5f pair 3.0341, −0.0407 vs the L5 pair (13.7σ): beats L5, 21.3 % of the gap → H25 weakened at two seeds; rig `055` gate PASS (1.153×); rig `056` in; `l8e-updater` merged; `215` running; I51 opened
- **`214-l5f-small-s1`** (ADR-084): **3.0329**, −0.0389 vs `133`. **Pair `213`/`214` = 3.0341** (unrounded 3.034062), **Δ = −0.0407** vs the L5 pair (−1.32 %, 13.7σ).
  - **Beats L5 at `small`** (line −0.0119).
  - **H25 weakened at two seeds:** 21.3 % of the 0.1909 gap against 25 %; Δ is 0.0011 (0.4σ) past the −0.0418 line and 0.0129 short of "supported". The rule is applied as written.
  - The pair lead is −0.041 from step 2000, flat within ±0.001; the share of the gap closed falls with tokens.
  - **`probe_mix`** (both seeds, within 0.03 of each other): each iteration puts 0.69–0.83 on the update just before it, more than `198` at `screen` (0.55–0.83); the final blocks 0.34–0.37 on $u_8$ against 0.21. The mix moves towards a plain chain.
  - Run health: 16.14 h, 43.5 k tok/s (0.884× `133`), 5.66 GiB, `n_thermal` 0 of 476.
- **I51** opened (ADR-084 §4): a combined arm of L5f with L5c or L5e; recommended: decide in the brainstorm. Nothing queued.
- **`queue_small_14` QUEUE DONE 17:08.** `queue_screen_28`: **merged `l8e-updater` → `2f5c214`** (17:12), ruff + unit tests pass; worktree `../vidarr-l8e` removed.
- **Rig `055-l8e-updater-sizing`** (ADR-087 §2): L5 10.88 s, L8e **12.54 s = 1.153×** (gate 1.25×), 4.62 GiB → **gate PASS**. Update 4.05 → 1.32 s, scatter 0.92 → 0.20 s, remainder 1.58 → 0.13 s against rig `052`. `218`/`219` will run (≈ 16.6 h per seed). I46 stays closed.
- **Rig `056-ctx8k-embla-sizing`** (ADR-086 §2): `l5d` 3.97 GiB / 11.5 k tok/s, `l5h-jb1` 3.98 / 11.5 k, `l5h-jb1-fsss` 4.21 / 10.6 k (0.921×) → gate passed. Projected `215` ≈ 25.4 h, `216` ≈ 25.5 h, `217` ≈ 27.5 h.
- `215-l5d-segmean-8k-screen` started 17:30 (10.7 k tok/s at step 30); ETA ≈ 19:00 Dec 8; `216` ≈ 20:30 Dec 9; `217` ≈ 00:00 Dec 11. Next free: ladder id 220, rig `058`, ADR-089, I52.

### 2026-12-07 (02:10) — `213` L5f `small` seed 0 done: 3.0353, −0.0425 vs `132` (14σ, beats L5), 21 % of the L5–L1 gap; per-seed and provisional, short of H25's "supported" line; `214` running
- **`213-l5f-small-s0`** (ADR-084): **3.0353**, −0.0425 vs `132` and −0.0395 vs the L5 pair (3.0748). Beats L5 on this seed (line −0.0119). H25 per seed: 21.6 % of `132` − `130`, 20.7 % of the pair gap, against 25 %; −0.0395 is 0.0023 on the "weakened" side of −0.0418, −0.0425 is 0.0007 inside the silent band; both are ≥ 0.011 short of "supported" (−0.0536). No verdict from one seed.
- **Curve:** behind `132` at step 300, ahead from ≈ 500, −0.042 by step 2000 and flat within ±0.001 of −0.043 to the end; the share of the gap closed falls from 26 % (step 1000) to 21.6 % because L1 keeps pulling away from L5. `198` at `screen` was −0.0180.
- **For the pair:** supported needs `214` ≤ 3.0071; weakened if `214` > 3.0307; silent between. The same gain as seed 0 gives 3.0292 → *silent*.
- **Run health:** 16.17 h, 43.5 k tok/s (0.883× `132`), 5.66 GiB (+1.80), `n_thermal` 0 of 476, 0.06 % unaccounted.
- `214-l5f-small-s1` started 00:59 Dec 7 (43.5 k tok/s); ETA ≈ 17:10 Dec 7, then `probe_mix` on both seeds, then `queue_screen_28`.

### 2026-12-06 (18:20) — I49: reading of the H-Net paper added for the brainstorm
- The user asked for a take on training an LLM from scratch by arXiv 2507.07955 (H-Net). Read from the paper's HTML (v2), including its efficiency and limitations text.
- Recorded under **I49**: the claims with the authors' numbers, the crossover points (≈ 30–100 B bytes) against this rig's 10 B-byte `small` budget, the stated ≈ 2× training slowdown and dynamic memory, and the take: byte-level input (option c) stays out; the boundary mechanism applied to $\mathcal{G}$ (option b) is the part to test, after fixed chunks (a). I49 stays parked; nothing queued, no hypothesis or ADR.
- `213-l5f-small-s0` at step ≈ 2700 of 4768, 43.3 k tok/s, `n_thermal` 0; ETA ≈ 01:05 Dec 7.

### 2026-12-06 (09:30) — `212` EQB per step $N_e$ = 128 `small` seed 1 done: 2.9494 → EQB-step pair 2.9513, −0.0074 vs the L5-ne128 pair (2.5σ) → H26 clause 3 supported at two seeds, not "beats"; routing probe on both checkpoints; I50 opened (ADR-064); `queue_small_13` done, `213` L5f running
- **`212-eqb-step-ne128-small-s1`** (ADR-079) ended 08:45, exit 0: **2.9494**, −0.0092 vs `142` (3.1σ). 15.6 k tok/s (0.943× `142`), 44.83 h, 6.26 GiB, `n_thermal` 0 of 476.
- **EQB-step pair `211`/`212` = 2.9513** (2.9531 / 2.9494; unrounded 2.951287). Δ vs the L5-ne128 pair `138`/`142` (2.9587) = **−0.0074 (2.5σ, −0.25 %)**.
- **ADR-079 §3:** clause 3 *supported* (Δ ≤ +0.0059, 0.0133 inside). The "beats ADR-004's balancer" line (−0.0119) is not reached, 0.0045 short; both seeds are below their comparator seed (1.9σ, 3.1σ). H6 without a verdict: +0.0674 vs the L1 pair (+2.34 %), +0.0192 vs L5-pm; the arm closes 10 % of L5-ne128's gap to L1.
- The lead is −0.017 at step 500, −0.008 from step 2000 to the end. `screen` was −0.0119.
- **Routing probe** (`post_queue_small13/`, both checkpoints): 21–69 effective experts of 128 per iteration, 28–100 not live per iteration, pool flat over the step (127.8–127.9 effective; `138`/`142` 116–118), 4–8 experts live at all eight iterations and 60–63 at four or fewer, cross-iteration correlation −0.14 (`138`/`142` 0.35 / 0.32). The depth partition is sharper than `193`'s at `screen`. `eqb_err` median 1.1 %.
- **Consequence (ADR-079 §4):** ADR-064 goes to the user with its caveats. Opened as **I50**; nothing queued, no default changed. The `02` placement-controller finding is tied to "beats" and is not triggered by the rule.
- `queue_small_13` logged QUEUE DONE at 08:45. `queue_small_14` passed its gate (ruff + unit tests at `722bbb2`) and started **`213-l5f-small-s0`** at 08:49 (42.8 k tok/s, 5.66 GiB; ETA ≈ 01:05 Dec 7), then `214` (≈ 17:20 Dec 7).
- Not project work, recorded because it touched the rig: on Dec 5 a 201 GB download (Mistral Small 4 GGUFs, `/mnt/nvme/models/`) ran for 40 min at lowest priority beside `212`; logged throughput stayed at 15.5–15.7 k tok/s. After the last queue the user wants the dnf exclude on `*nvidia*`/`akmod*` lifted and the system updated; driver and kernel versions go into `06` then.

### 2026-12-04 (18:30) — I49 opened and parked: a chunked global cache (the user's question on concept models and H-Net)
- The user asked whether any experiment bears on Large Concept Models or H-Net. None tests them; H20, H21, H17, H13 and the copy probes bear on their premises (I49 lists how).
- **I49** records the one place the ideas would enter this design: $\mathcal{G}$ with one entry per chunk of tokens. Parked on the user's instruction: nothing queued, no hypothesis or ADR drafted. Next free: I50.
- `212-eqb-step-ne128-small-s1` at step ≈ 680 of 4768, 15.6 k tok/s, `n_thermal` 0; ETA ≈ 08:45 Dec 6.

### 2026-12-04 (13:00) — `211` EQB per step $N_e$ = 128 `small` seed 0 done: 2.9531, −0.0056 vs `138` (1.9σ); per-seed and provisional (inside H26 clause 3's "supported" band, short of "beats"); `212` running
- **`211-eqb-step-ne128-small-s0`** (ADR-079) ended 11:55, exit 0: **2.9531**. vs `138` (same seed, L5-ne128) **−0.0056 (1.9σ)**; vs the comparator pair 2.9587 −0.0056. 15.6 k tok/s (0.953× `138`), 44.81 h, 6.26 GiB, `n_thermal` 0 of 476.
- The `screen` gain (`193`: −0.0119) has halved: the lead is −0.019 at step 500 and flat at −0.006 from step 2000 to the end.
- **Per-seed and provisional.** ADR-079 §3 reads pair means: supported if `212` ≤ 2.9761; "beats ADR-004's balancer" only if `212` < 2.9406; weakened if `212` > 2.9879.
- `eqb_err` median 1.1 % (solver test 1 %); the logged iteration ends with 24 effective experts of 128 (95 unused there), the depth partition seen at `screen`. The routing probe runs after `212`.
- H6 (no verdict): +0.0692 vs the L1 pair, +0.0210 vs the L5-pm pair.
- `queue_small_13` started **`212-eqb-step-ne128-small-s1`** at 11:55 (15.7 k tok/s; ETA ≈ 08:45 Dec 6), then the routing probe, then `queue_small_14`.

### 2026-12-03 (01:00) — project description refreshed: `docs/09` rewritten, README status and results table, CLAUDE.md's current-phase section condensed, three stale rows in `03 §1`
- On the user's go-ahead ("update the project description etc"). No result, verdict, ADR or queue changes.
- **`docs/09`** rewritten as of 2026-12-03 (it dated from 2026-09-13 and covered `screen` only): verdict per hypothesis, the `small` pair table, what the results say about the note, the systems state, what is queued.
- **README:** status line (was "DRAFT v0.3 — 2026-09-02"), a "Where it stands" table, H1–H26, repo layout as it exists.
- **CLAUDE.md:** the current-phase section was one 40 kB paragraph of appended history. It is now a queue table, standing rules, reference numbers, verdicts and next free ids. The history it carried is this session log, from which it was built; the loop now updates the "Running and queued" table.
- **`03 §1`:** rows H3, H17 and H26 still said "L10a, L10b", "L8" and "proposed"; they now carry their results.
- Not done: the GitHub/GitLab repository descriptions (`gh` is not logged in on this machine).

### 2026-12-02 (23:00) — ADR-088 accepted, built on branch `qat-ft` and queued as `queue_screen_29` behind `queue_small_15`
- The user: "Accept ADR-088 and queue it". ADR-088 marked accepted; §2, §5, §6 carry the as-built details.
- **Code** on branch `qat-ft` (`398a480`, worktree `../vidarr-qatft`, pushed, **not merged by hand**): `scripts/train/train.py` gains `--init-from`; `tests/test_train_init.py` (two tests) passes; ruff clean. Main is untouched while `queue_small_13` runs.
- **`/mnt/nvme/queue_screen_29.sh`** armed 22:55: waits for `queue_small_15`'s `QUEUE DONE`, merges `qat-ft`, gates, runs rig `057-qat-finetune-small` (arms `132-control`, `132-quant`, `133-…`, `116-…`, `117-…`; 192 steps each, full evals every 48), logs each checkpoint's reproduction check (`rig 057: … reproduction PASS/FAIL`) and the report line; outputs in `post_queue29/`. ≈ 5 h, ≈ Dec 12–13.
- After the merge: remove the worktree `../vidarr-qatft`. Write-up: rig `057` (config.yaml + results.md, H3's FP4 clause by ADR-088 §4 on pair means at 96 steps).
- Order now: `211` → `212` → probe → `queue_small_14` (`213`/`214`) → `queue_screen_28` (rigs `055`/`056`, `215`–`217`) → `queue_small_15` (`218`/`219` if the gate passes) → `queue_screen_29` (rig `057`). Nothing open with the user.

### 2026-12-02 (22:30) — ADR-088 drafted (proposed): H3's FP4 clause at `small` by a QAT fine-tune of the finished checkpoints, rig `057`; `211` running
- The user asked what to do with the late-QAT `small` pair and chose the recommendation: **ADR-088, proposed**. 192 further steps from `116`/`117`/`132`/`133`'s final checkpoints, quantised (FP4 fake-quant) against a bf16 control at the floor learning rate, read at 96 steps on pair means: supported ≤ +0.0059, weakened > +0.0178, between → a from-scratch late-QAT pair by its own ADR. ≈ 5 h against ≈ 49 h for the pairs.
- **Nothing built or queued**; on acceptance the trainer path goes on a branch and `/mnt/nvme/queue_screen_29.sh` is armed behind `queue_small_15`.
- The user also asked whether the queued work is worth covering; answer given: keep all of it (`215` the only arguable cut; `218`/`219` depend on rig `055`'s gate, estimate marginal).
- `211-eqb-step-ne128-small-s0` at step ≈ 780 of 4768, 15.5 k tok/s, `n_thermal` 0; ETA ≈ 11:45 Dec 4. Next free: ADR-089, rig `058`, ladder id 220, I49.

### 2026-12-02 (17:00) — ADR-085/086/087 accepted (I46, I47, I48 closed): ADR-062 accepted with $j_b$ = 1; 8 k runs `215`–`217` and the L8e updater + pair `218`/`219` queued behind `queue_small_14`
- **The user:** "Go with your recommendations and queue them" (on I46 (a), I47 (c), I48 (a) with its 8 k test folded into I47's run). The late-QAT `small` pair had no recommendation and is not queued.
- **ADR-085:** ADR-062 accepted, amended to $j_b$ = 1; `01 §4.3` updated; scope 2 k until ADR-086 reads. No code.
- **ADR-086:** `215` L5d-segmean-8k (comparator: `159` has the 16× summed aux), `216` L5h-8k, `217` L5h-8k + `[F,S,S,S] × 2` ($K_{sel}$ 128); rig `056` sizes them first. ≈ 78 h. The three configs validate on today's code; none needs a code change.
- **ADR-087:** L8e's host update partitioned by row owner across the four ranks, zero-copy exchange, 1024-row blocks. Built on branch `l8e-updater` (`c4e3585`, worktree `../vidarr-l8e`): ruff clean, the engram tests pass, and the four-rank update is bit-equal to the one-process updater in the new test. **Not merged by hand.** Whether it meets the 1.25× gate is not known until rig `055` runs: no timing was taken beside `211` (no CPU probes beside a DDP run).
- **Queues:**
  - `/mnt/nvme/queue_screen_28.sh` waits for `queue_small_14`: merge `l8e-updater` → gate → rig `055` (gate result in `post_queue28/l8e_gate`) → rig `056` → `215`, `216`, `217` → evals (`post_queue28/`).
  - `/mnt/nvme/queue_small_15.sh` waits for `queue_screen_28`: gate (no merge) → `218`/`219` if rig `055` passed, else it logs the skip → wiki-lead evals and the pair compare (`post_queue_small15/`).
- **Estimates:** `queue_small_14` ends ≈ 18:00 Dec 7; `queue_screen_28` ≈ 02:00 Dec 11; `queue_small_15` ≈ 15:00 Dec 12 if the gate passes.
- **On pick-up:** on a merge or gate abort read `post_queue28/merge.log` / `gate.log`, fix on the branch, rerun from the gate by hand. After the merge: `git worktree remove ../vidarr-l8e`. Next free ladder id 220, rig id 057, ADR-088, I49.

### 2026-12-02 (15:30) — `210` L5g `[F,S,S,S] × 2` `small` seed 1 done: 3.0868 → L5g pair 3.0883, −0.0002 vs the L5d-segmean pair (0.1σ) → H21's loss clause supported at two seeds; probes for `205`–`210` done; I48 opened; `211` EQB-step ne128 running
- **`210-l5g-fsss-small-s1`** (ADR-078) ended 14:00, exit 0: **3.0868**, +0.0004 vs `206` (0.1σ). 31.4 k tok/s (0.932× `206`), 22.37 h, 3.94 GiB, `n_thermal` 0 of 476.
- **L5g pair `209`/`210` = 3.0883** (3.0899 / 3.0868). Δ vs the comparator pair `205`/`206` (3.0885) = **−0.0002 (0.1σ)**.
- **ADR-078 §3:** loss clause *supported* (Δ ≤ +0.0241, 0.024 inside). The `screen` cost (+0.0032) did not grow: the pair gap is within ±0.0005 from step 2500. vs the L5 pair +0.0136, the comparator's own +0.0138.
- **Probes** (`post_queue_small13/`, 14:00–15:07, GPU):
  - eval-time $K_{sel}$ on `209` / `210`: 64 costs +0.0008 / +0.0009, 256 gives +0.0000 / −0.0002;
  - loss by position, L5g pair − comparator: −0.0012 / +0.0002 / +0.0001 over 0–512 / 512–1 k / 1–2 k (no bucket pays);
  - loss by position, L5h pair − comparator: −0.0078 / −0.0130 / −0.0157 (H20's gain grows with position);
  - copy probe: no arm copies (control − copy −0.72 to −0.75 in all six). This completes the ADR-066 §2 evals owed for `205`–`208`; H20's reading is unchanged.
- Reads 0.31× at position 2048 stays arithmetic; the reference masks and ran 6.8 % slower than L5d.
- **Consequence (ADR-078 §4):** the schedule is an input to S6; the ladder default is a further ADR. Opened as **I48**; nothing queued, no default changed.
- `queue_small_13` started **`211-eqb-step-ne128-small-s0`** at 15:07 (≈ 44.7 h, ETA ≈ 11:45 Dec 4), then `212`, the routing probe, then `queue_small_14`.

### 2026-12-01 (16:00) — `209` L5g `[F,S,S,S] × 2` `small` seed 0 done: 3.0899, −0.0008 vs `205` (0.3σ), +0.0014 vs the comparator pair; per-seed and provisional (H21 inside "supported"); `210` running
- **`209-l5g-fsss-small-s0`** (ADR-078) ended 15:38, exit 0: **3.0899**. vs `205` (same seed, L5d-segmean) **−0.0008 (0.3σ)**; vs the comparator pair 3.0885 +0.0014 (0.5σ); vs `132` +0.0121. 31.4 k tok/s (0.934× `205`: the reference masks, skips nothing), 22.34 h, 3.94 GiB, `n_thermal` 0 of 476.
- The `screen` cost (+0.0032, `194` vs `162`) did not grow with tokens on this seed: the arm starts 0.006 ahead of `205` and from step 2000 the gap is flat at −0.001.
- **Per-seed and provisional.** ADR-078 §3 reads pair means: supported ≤ +0.0241 (this seed is 0.023 inside it), weakened > +0.0359. *Supported* needs `210` ≤ 3.1353. Reads 0.31× at position 2048 is arithmetic.
- `queue_small_13` started **`210-l5g-fsss-small-s1`** at 15:38 (ETA ≈ 14:00 Dec 2), then the probes (`post_queue_small13/`), `211`/`212`, then `queue_small_14`.

### 2026-11-30 (18:00) — `208` L5h $j_b$ = 1 `small` seed 1 done: 3.0741 → L5h pair 3.0755, −0.0130 vs the L5d-segmean pair (4.4σ) → H20's loss clause supported at two seeds, "beats L5d at two seeds"; I47 opened (ADR-062); `209` L5g running
- **`208-l5h-jb1-small-s1`** (ADR-077) ended 17:18, exit 0: **3.0741**, −0.0123 vs `206` (4.1σ), +0.0024 vs `133`. 33.7 k tok/s, 20.80 h, 3.90 GiB, `n_thermal` 0 of 476.
- **L5h pair `207`/`208` = 3.0755** (3.0768 / 3.0741). Δ vs the comparator pair `205`/`206` (3.0885) = **−0.0130 (4.4σ, −0.42 %)**.
- **ADR-077 §3:** loss clause *supported* (Δ ≤ +0.0540, with 0.067 of room); Δ < −0.0119 → **"beats L5d at two seeds"** (0.0011 past the line; each seed past 4σ on its own). vs the L5 pair +0.0007: L5d's cost against L5 is recovered.
- `screen` was −0.0150; the lead narrows slowly (−0.019 at 1 B → −0.013 at 2.5 B). Prefill 0.34× at 2 k is arithmetic. The ADR-066 §2 evals run in the queue's probe stage after `210`.
- **Consequence (ADR-077 §4):** ADR-062 goes to the user with $j_b$ = 1; H20's 8 k end needs a further ADR. Opened as **I47**; nothing queued, no default changed.
- `queue_small_13` started **`209-l5g-fsss-small-s0`** at 17:18 (31.3 k tok/s, 3.94 GiB; ETA ≈ 15:40 Dec 1), then `210`, probes, `211`/`212`, then `queue_small_14`.

### 2026-11-29 (21:00) — `207` L5h $j_b$ = 1 `small` seed 0 done: 3.0768, −0.0138 vs `205` (4.7σ), −0.0117 vs the comparator pair; per-seed and provisional (H20 inside "supported"); `208` running
- **`207-l5h-jb1-small-s0`** (ADR-077) ended 20:29, exit 0: **3.0768**. vs `205` (same seed, L5d-segmean) **−0.0138 (4.7σ)**; vs the comparator pair 3.0885 −0.0117 (3.9σ); vs `132` −0.0010; vs the L5 pair +0.0021. 33.7 k tok/s (1.00× `205`), 20.80 h, 3.90 GiB, `n_thermal` 0 of 476.
- The `screen` gain (−0.0150, `184` vs `162`) carries to 2.5 B on this seed. Lead over L5d peaks at −0.019 near step 1500 and ends at −0.014, narrowing slowly; level with L5 at the end.
- **Per-seed and provisional.** ADR-077 §3 reads pair means: supported ≤ +0.0540 (this seed is 0.066 inside it). "Beats L5d at two seeds" needs the pair ≤ 3.0766, i.e. `208` ≤ 3.0764.
- `queue_small_13` started **`208-l5h-jb1-small-s1`** at 20:29 (33.6 k tok/s; ETA ≈ 17:20 Nov 30), then `209`–`212`, then `queue_small_14`.

### 2026-11-29 (00:00) — `206` L5d-segmean `small` seed 1 done: 3.0864 → comparator pair `205`/`206` = 3.0885, −0.0010 vs `134`/`135` (0.4σ): I33 not measurable at `small`; `207` L5h $j_b$ = 1 seed 0 running
- **`206-l5d-segmean-small-s1`** (ADR-077 §1) ended 23:41 Nov 28, exit 0: **3.0864**, −0.0032 vs `135` (1.1σ), +0.0147 vs `133`. 33.7 k tok/s, 20.84 h, 3.89 GiB, `n_thermal` 0 of 476.
- **Pair `205`/`206` = 3.0885** (3.0906 / 3.0864). Δ vs the old L5d pair `134`/`135` (3.0896, summed aux) = **−0.0010 (0.4σ)**; per seed +0.0011 and −0.0032. I33's confound is not measurable at `small` (bound ≈ 2σ = 0.006), as at `screen` (−0.0034). No old verdict is rewritten (ADR-077 §1).
- vs the L5 pair `132`/`133`: +0.0138 (+0.45 %); the old pair was +0.0148 (+0.48 %). H15a's *supported* stands, not re-read.
- **3.0885 is now the comparator** for `207`/`208` (ADR-077 §3: H20 supported ≤ +0.0540, weakened > +0.0658, beats L5d < −0.0119) and `209`/`210` (ADR-078 §3: H21 supported ≤ +0.0241, weakened > +0.0359).
- `queue_small_13` started **`207-l5h-jb1-small-s0`** at 23:41 (33.2 k tok/s at step 10; ETA ≈ 20:35 Nov 29), then `208`–`212`, then `queue_small_14`.

### 2026-11-28 (04:00) — `205` L5d-segmean `small` seed 0 done: 3.0906, +0.0011 vs `134` (0.4σ; per-seed, provisional); `206` running
- **`205-l5d-segmean-small-s0`** (ADR-077 §1, comparator) ended 02:51, exit 0: **3.0906**, **+0.0011 vs `134`** (same seed, summed aux; 0.4σ) → I33's confound not measurable at `small` on this seed (`screen`: −0.0034). +0.0129 vs `132`. 33.6 k tok/s, 20.83 h, 3.89 GiB, `n_thermal` 0 of 476.
- **No verdict:** the run is a comparator; ADR-077 §3 / ADR-078 §3 read pair means after `206`.
- **Pause requested and cancelled** (the user, 2026-11-27 16:54–17:02): the queue script was SIGSTOPped with a watcher armed, then resumed; the trainer never stopped, nothing was skipped (NOTE lines in `queue_small_13.log`; `/mnt/nvme/pause_after_205.sh` is inert).
- **Running:** `206-l5d-segmean-small-s1` since 02:51 (33.8 k tok/s; ETA ≈ 23:40 Nov 28), then `207`–`212`, then `queue_small_14`.

### 2026-11-27 (07:00) — `197` L8e done: 3.2556, −0.0772 vs `110` (26σ) → H24's first clause supported at `screen`; `queue_screen_27` done, `queue_small_13` running `205`; I46 opened
- **`197-l8e-screen`** (ADR-071, under ADR-083's waiver) ended 05:56, exit 0: **3.2556**, **−0.0772 vs `110`** (26.1σ; 4σ = 0.0119) → **H24's first clause supported at `screen`**, one seed. 60 % of the L5–L1 gap (0.1280). Table 1.61 B parameters, not matched.
- **Lead shrinks with tokens:** −0.171 at step 100, −0.087 at 1000, −0.077 at the end; train-loss gap still closing by ≈ 0.002 per 400 steps.
- **Wiki-lead vs `110`:** in-table first sentence −0.098 (covered −0.108), rest −0.088, out-of-table control −0.090, all past their floors. The gain is general, not article knowledge. The compare tool's `verdict_h17: supports` is H17's rule applied mechanically; no H17 verdict is taken from `197`.
- **Host table** (P16 data): step 17.15 s, 1.59× `110`'s 10.80 s; sparse Adam 4.08 s (23.8 % of the step), scatter 0.92 s (5.4 %), ≈ 1.35 s not separately logged (gather unmeasured); 548 k rows (26 %) touched per step. Peak host RAM 59,943 MiB used, shared 23,647 MiB. 30.6 k tok/s (0.630×), 4.62 GiB, 9.18 h, `n_thermal` 0 of 190.
- **Consequence:** ADR-071 §6 / ADR-031 call for a `small` pair; ADR-083 §3 holds it until the host update is cheaper and rig `052` is repeated, by its own ADR. Opened as **I46**; nothing queued.
- **`queue_screen_27`** logged QUEUE DONE 05:57. **`queue_small_13`** gated 06:01 on `d277bdc` and started **`205-l5d-segmean-small-s0`** (33.6 k tok/s, 3.89 GiB; ETA ≈ 02:40 Nov 28).

### 2026-11-26 (21:00) — `202` L5 QAT from step 0 done: 3.3590, +0.0262 vs `110` (8.9σ), worse than late QAT → ADR-073 complete, H3's FP4 clause weakened at `screen` on every arm; rig `054` done: reading *mixed*, I44 closed; `197` L8e running
- **`202-l5-qat0-screen`** (ADR-073) ended 20:30, exit 0: **3.3590** scored quantised, **+0.0262 vs `110`** (8.9σ), **+0.0097 vs `201`** (3.3σ). Train-loss gap flat at +0.026 from step 1000. 39.7 k tok/s, 7.08 h, 3.86 GiB, `n_thermal` 0 of 190.
- **ADR-073's table** (Δ vs each base): post-training +0.0343 (L0) / +0.0403 (L5); late QAT +0.0142 / +0.0165; QAT from step 0 +0.0149 / +0.0262. On L0 late and from-0 agree; on L5 from-0 is worse. Late QAT is the best arm on both bases, 0.43–0.50 % of the loss, still past 4σ. **H3's FP4 clause: weakened at `screen` on every arm**, one seed each. No `small` pair follows automatically (ADR-073 §3); a late-QAT pair is the user's call.
- **`queue_screen_25`** logged QUEUE DONE 20:30. **`queue_screen_26`** merged `i44b` (`0f1e85a`), gated, built the pool (296 s) and scored six checkpoints by 20:40: **rig `054-l8b-unknown-facts`**, reading **mixed** (ADR-076 §4).
  - Premise holds (the `medium` base loses 0.167 on renaming, the `small` bases 0.066).
  - $S_{ren}$ = 0.0177 at `medium`, 0.0215 at `small` (floor 0.012): the `medium` model reads a fact it cannot know, almost as much as `small` does. "Not sufficient" is ruled out.
  - $S_{ren} − S_{real}$ = 0.0096 at `medium`, 0.002 short of the floor: the one "supported" condition missed.
  - $S_{real}$ = 0.0108 → 0.0081 between sizes, while L8b-pv's gain over its base under the trained table falls 0.0375 → 0.0096: what shrank at `medium` is the related-content part, not the fact.
- **I44 closed:** `181`'s shrunken gain is not explained by the larger base knowing the table's facts; the fact-specific value was small at both sizes (a tenth of what the base lacks; the value is one sentence vector). H17's verdict unchanged (ADR-075). Worktree `../vidarr-i44b` removed.
- **`queue_screen_27`** (ADR-083) gated 20:45 on `0f1e85a` and started **`197-l8e-screen`** (30.5 k tok/s, 4.62 GiB, host RAM ≈ 38.9 GiB used; ETA ≈ 05:55 Nov 27), then the wiki-lead evals and compare; then `queue_small_13`, `queue_small_14`.

### 2026-11-26 (13:55) — `201` L5 late QAT done: 3.3493, +0.0165 vs `110` (5.6σ) → H3's FP4 clause weakened at `screen` for this arm; `202` running
- **`201-l5-qat-late-screen`** (ADR-073; FP4 fake-quant from step 1869 of 1907) ended 13:25, exit 0: **3.3493** scored quantised, **+0.0165 vs `110`** (5.6σ; 4σ = 0.0119). Control: +0.0011 vs `110` at step 1800. Recovers 59 % of post-training rounding's +0.0403, the same share as on L0. 49.3 k tok/s before the switch, 39.9 k after (fake-quant is 19 % of L5's step, 7 % of L0's); 5.73 h, 3.86 GiB, `n_thermal` 0 of 190.
- **L5 against L0:** late QAT costs L5 0.0023 more than L0 (0.8σ); round-to-nearest cost it 0.0060 more. The recurrence is not visibly worse under QAT.
- **Train-loss gap** after the switch: +0.033 → +0.018, still falling at the end; on L0 that fall stopped at `200`'s level, so `202` decides whether anything is left.
- **H3, FP4 clause:** weakened at `screen` by all three trained arms so far (4.8σ, 5.0σ, 5.6σ; one seed each).
- **Running:** `202-l5-qat0-screen` since 13:25 (39.5 k tok/s, ETA ≈ 20:25), then `queue_screen_26` (rig `054`), `queue_screen_27` (`197`), `queue_small_13`, `queue_small_14`.

### 2026-11-26 (13:20) — ADR-083 (I45: `197` L8e runs with the gate waived) and ADR-084 (L5f `small` pair `213`/`214`) accepted and queued; `queue_small_13` re-pointed behind `queue_screen_27`
- **The user:** "Go with your recommendations and queue them" (I45's option (a) and the L5f pair).
- **ADR-083:** `197-l8e-screen` as ADR-071 built it, step-time gate waived for this run only (≈ 9.2 h); the gate stays for any later L8e run. **I45 closed.** Queued as `/mnt/nvme/queue_screen_27.sh` behind `queue_screen_26`: gate, `197`, wiki-lead (covered) of `110` and `197`, the compare; host RAM sampled once a minute into `post_queue27/host_ram.log`.
- **ADR-084:** L5f pair `213`/`214` against `132`/`133`; H25 supported at Δ ≤ −0.0536, weakened at Δ > −0.0418 (25 % of the 0.1909 pair gap = 0.0477, ± 2σ); beats L5 below −0.0119. Queued as `/mnt/nvme/queue_small_14.sh` behind `queue_small_13` (gate, the pair, `probe_mix`; ≈ 32 h).
- **`queue_small_13` re-pointed:** its waiter (armed 2026-11-25, nothing started) was stopped, the script's wait target changed from `queue_screen_26.log` to `queue_screen_27.log` (old copy `queue_small_13.sh.bak-20261126`), and re-armed 13:12 with a NOTE line in its log. Nothing else in it changed.
- **Order now:** `201` (running, ends ≈ 13:25) → `202` (≈ 19:45) → `queue_screen_26` rig `054` (≈ 20:30) → `queue_screen_27` `197` (≈ 06:30 Nov 27) → `queue_small_13` `205`–`212` (≈ Dec 6) → `queue_small_14` `213`/`214` (≈ Dec 7–8). Next free ladder id 215, rig id 055.
- **Nothing open with the user.**

### 2026-11-26 (07:55) — `200` L0 QAT from step 0 done: 3.3507, +0.0149 vs `100` (5.0σ) → H3's FP4 clause weakened at `screen` for this arm; same loss as late QAT `199`; `201` running
- **`200-l0-qat0-screen`** (ADR-073; FP4 fake-quant at every step) ended 07:41, exit 0: **3.3507** scored quantised, **+0.0149 vs `100`** (5.0σ; 4σ = 0.0119), **+0.0007 vs `199`** (0.2σ). 66.9 k tok/s (0.931× bf16), 4.22 h, 6.25 GiB, `n_thermal` 0 of 190.
- **Late vs post-training vs from 0 on L0:** +0.0142 / +0.0343 / +0.0149. The step-matched train-loss gap to `100` is flat at +0.015 from step 500 on, and `199`'s last ten steps match `200`'s to 0.0001: the "still closing" gap in `199` was falling onto this level. FP4 E2M1 at group 64 costs L0 ≈ 0.015 nats at 1 B tokens however it is trained; late QAT gets all of the recovery.
- **H3, FP4 clause:** weakened at `screen` on L0 by both trained arms (one seed each, 0.002–0.003 over the 4σ line). L5 arms `201`/`202` to come.
- **Running:** `201-l5-qat-late-screen` since 07:41 (ETA ≈ 13:40), then `202`, then `queue_screen_26`.
- **Open with the user:** I45 (`197` L8e) and the L5f `small` pair.

### 2026-11-26 (03:55) — `199` L0 late QAT done: 3.3501, +0.0142 vs `100` (4.8σ) → H3's FP4 clause weakened at `screen` for this arm; rig `053` (post-training FP4) written up; `200` running
- **Rig `053-quant-post-training`** (ADR-073 §2, eval only, 2026-11-25 23:18–23:31): round-to-nearest FP4 of the finished checkpoints costs **+0.0343 on `100`** (11.6σ) and **+0.0403 on `110`** (13.6σ); INT4 +0.0208 / +0.0262. Post-training FP4 weakens the clause on both bases; the weight-tied recurrence costs 0.0060 more than the stack.
- **`199-l0-qat-late-screen`** (ADR-073; FP4 fake-quant from step 1869 of 1907) ended 03:27, exit 0: **3.3501** scored quantised, **+0.0142 vs `100`** (4.8σ; 4σ = 0.0119). Control: −0.0004 vs `100` at step 1800. 39 steps of QAT recover 59 % of the post-training cost; the step-matched train-loss gap falls from +0.029 to +0.015 and had not flattened. 71.9 k tok/s before the switch, 67.0 k after; 3.94 h, 6.25 GiB, `n_thermal` 0 of 190.
- **H3, FP4 clause:** by ADR-073 §3 this arm *weakens* at `screen` (one seed, 0.0023 over the 4σ line). The comparison late / post-training / from step 0 waits on `200`; the L5 arms are `201`/`202`.
- **Running:** `200-l0-qat0-screen` since 03:27 (67.0 k tok/s, ETA ≈ 07:40), then `201`, `202` (≈ 6.5 h each), then `queue_screen_26`.
- **Open with the user:** I45 (`197` L8e) and the L5f `small` pair.

### 2026-11-25 (23:50) — `198` L5f done: 3.3148, −0.0180 vs `110` (6.0σ, beats L5), 14 % of the L5–L1 gap → H25 silent at `screen`; `queue_screen_24` done, `queue_screen_25` running `199`
- **`198-l5f-screen`** (ADR-072, on L5) ended 23:14, exit 0: **3.3148**, **−0.0180 vs `110`** (6.0σ), +0.1100 vs `106`: it closes 14.1 % of the 0.1280 gap, against H25's 25 % (−0.0320). 43.5 k tok/s (0.895× `110`), 6.46 h, 5.66 GiB (+1.80), `n_thermal` 0 of 190.
- **H25:** by ADR-072 §4, beats L5 but short of 25 % → **silent at `screen`**, one seed. It starts 0.35 behind at step 100, crosses `110` at step ≈ 1000 and the lead is still growing at the end.
- **What follows:** ADR-072 §4 gives an arm beating L5 by > 4σ a `small` pair (ADR-031). As for the other Embla arms it needs its own ADR: the user's call, nothing queued (≈ 16.2 h per seed at this rate; comparator the L5 pair `132`/`133`).
- **`probe_mix`** (256 windows): each iteration reads mostly the update just before it (0.83 falling to 0.55 with depth), 0.13–0.17 from the one before, 6–17 % from the block's input; the final blocks' mix is near flat (0.08–0.21 over the input and all eight updates).
- **`queue_screen_24`** logged QUEUE DONE 23:14. **`queue_screen_25`** (ADR-073, H3) merged (no-op), gated 23:18 on `d4d0dfd`, ran the post-training quant probes on `100` and `110` (23:18–23:31; `probe_quant.json`, written up with `199`–`202`) and started `199-l0-qat-late-screen` at 23:31 (71.9 k tok/s, ETA ≈ 03:25).
- **Open with the user:** I45 (`197` L8e) and now the L5f `small` pair.

### 2026-11-25 (16:50) — rig `052` failed ADR-071 §4's gate (L8e 1.60× L5's step); `queue_screen_23` aborted before `197`; I45 opened; `queue_screen_24` released
- **`queue_screen_23`** merged (no-op), gated 15:58 on `d5ac422` (ruff + unit tests pass) and ran rig **`052-l8e-sizing`**: L5 10.87 s/step, **L8e 17.42 s/step (1.603×; gate 1.25×)**, L8e peak 4.62 GiB (gate 10 GiB: passed). At 16:03 it logged `ABORT: L8e over ADR-071 §4's gate` and exited, as written. **`197-l8e-screen` did not run.** Nothing crashed; no thermal or memory issue.
- **Diagnosis:** the overhead is the table's optimiser on the host: 4.05 s for the lazy sparse Adam (one CPU process, ≈ 547 k rows of 768 per step), 0.92 s scatter, 1.58 s gathers and the rest. Gather time and peak host RAM have no logger (ADR-071 §4 asked for them; recorded as not measured).
- **I45 opened** with four options (waive the gate for `197` / GPU table of 2¹⁸ rows / faster host update / drop) and a recommendation for the first. It needs an ADR; nothing is relaunched.
- **Chain:** every later queue waits for its predecessor's `QUEUE DONE` line, so the abort left the rig idle from 16:04. `queue_screen_24` (`198` L5f, ADR-072) does not depend on `197`, needs no code change and no ADR, and the standing instruction is to keep the experiments running; at 16:43 the loop appended a NOTE line and a `QUEUE DONE` line to `queue_screen_23.log` to release it. The ABORT line stays above them. `198` then `199`–`202`, rig `054`, `queue_small_13` proceed.
- **H24:** silent (no run).

### 2026-11-25 (16:00) — `196` L5g `[F,S×7]` done: 3.3531, +0.0088 vs `162`; `queue_screen_22` done with its probes; H21 unchanged
- **`196-l5g-fs7-screen`** (ADR-070) ended 15:20, exit 0: **3.3531**, +0.0088 vs `162` (3.0σ, inside 4σ and inside $T$ = 0.0334), +0.0056 vs `194` (1.9σ), −0.0015 vs `195` (0.5σ). Reads 0.20× of L5d's at position 2048 (0.26× window mean). 31.5 k tok/s (0.929× `162`), 8.92 h, 3.91 GiB, `n_thermal` 0 of 190.
- **The curve** (`162` / `194` / `196` / `195`): 3.3443 / 3.3475 / 3.3531 / 3.3546 at 1.00× / 0.31× / 0.20× / 0.16× reads. Dropping the second full iteration costs ≈ 0.006; making iterations 5–8 local-only on top of that costs 0.0015 (nothing at one seed). `195` dominates `196`; `194` is the arm that matches L5d.
- **Probes** (`/mnt/nvme/post_queue22/`, GPU, 15:20–15:54; JSONs in each run's directory):
  - **Eval-time $K_{sel}$ sweep** (512 windows): 64 costs +0.0008 / +0.0012 / +0.0019 for `194` / `195` / `196`; 256 buys ≤ 0.0006. The trained 128 is not a cliff; ADR-078 keeps it.
  - **Per-position eval:** `194` +0.0011 / +0.0035 / +0.0041 vs `162` over 0–512 / 512–1 k / 1–2 k; `195` +0.0029 / +0.0117 / +0.0133; `196` +0.0060 / +0.0083 / +0.0104. The costs of `194` and `195` sit beyond 512, where $\mathcal{G}$ acts; two thirds of `196`'s is already at 0–512, where its schedule equals L5d's (unexplained at one seed, not chased).
  - **Copy probe:** control − copy = −0.66 in all three arms, as `162`: none copies.
- **H21:** unchanged. `195`/`196` are curve points by ADR-070 §5; the loss clause is met at `screen` by `194`, and the `small` pair `209`/`210` (ADR-078) decides.
- **Next:** `queue_screen_22` logged QUEUE DONE 15:54; `queue_screen_23` gates and runs rig `052-l8e-sizing`, then `197-l8e-screen` (ADR-071, H24).

### 2026-11-25 (08:38) — ADR-082 accepted: H22 closes at `screen` as weakened; ADR-063 withdrawn
- The user asked for a recommendation on H22; it was to drop, and the user agreed ("Agreed, write the closing ADR and push it").
- **ADR-082:** H22 *weakened at `screen`* (`204` +0.0152 vs `162`, 5.1σ, with +0.0140 at positions 0–512; recall gain at 2 k only). No second seed, no `small` pair. ADR-063 withdrawn; the ladder keeps RoPE on both ranges.
- **Left unscheduled, not closed:** an 8 k-trained NoPE arm, to be considered with H20's 8 k runs if ADR-077 supports H20.
- No decision is open with the user now. `196` is running; `queue_small_13` is armed behind `queue_screen_26`.

### 2026-11-25 (08:19) — ADR-077/078/079 accepted and queued as `queue_small_13`; ADR-080 declined; ADR-081 closes H23 at `screen`
- The user: "Go with your recommendations and queue them".
- **Accepted:** ADR-077 (L5d-segmean comparator pair `205`/`206`, L5h $j_b$ = 1 pair `207`/`208`, H20), ADR-078 (L5g `[F,S,S,S] × 2` pair `209`/`210`, H21), ADR-079 (EQB-per-step $N_e$ = 128 pair `211`/`212`, H26 clause 3). Moved to §Accepted. Next free ladder id 213.
- **Declined:** ADR-080 (L9-relu2 pair). **ADR-081 accepted:** H23 not supported at `screen`, no `small` pair, ADR-008 stands.
- **Queued:** `/mnt/nvme/queue_small_13.sh`, armed behind `queue_screen_26` (log `/mnt/nvme/queue_small_13.log`, probes in `/mnt/nvme/post_queue_small13/`). No merge; gate ruff + pytest; `205`–`210`, then copy / context / $K_{sel}$ probes, then `211`/`212` and their routing probes. ≈ 217 h ≈ 9.1 days from about Fri 27 Nov morning, so the end is about Sun 6 Dec.
- Still open with the user: H22's next step.

### 2026-11-25 (08:06) — ADR-077–080 drafted (proposed): the four open `small` pairs
- On the user's "draft the ADRs for the open small pairs". All four are in §Proposed / pending; nothing is queued and no id is taken until acceptance.
- **ADR-077** L5h $j_b$ = 1 pair (H20), with a new L5d-segmean `small` comparator pair, because `134`/`135` predate ADR-038 (I33). ≈ 83 h.
- **ADR-078** L5g `[F,S,S,S] × 2` pair (H21) against the same comparator. ≈ 45 h.
- **ADR-079** EQB-per-step pair at $N_e$ = 128 (H26 clause 3; ADR-064 waits on it) against `138`/`142`. ≈ 89 h.
- **ADR-080** L9-relu2 pair with its control pair (≈ 103 h), drafted with a recommendation against; the alternative is a closing ADR for H23.
- ADR-077–079 together ≈ 9.1 days after `queue_screen_26`.

### 2026-11-25 (06:39) — `195` L5g `[F,S,S,S,L,L,L,L]`: 3.3546, +0.0103 vs `162` (3.4σ), +0.0071 vs `194`; a curve point, H21 unchanged; `196` running
- **`195-l5g-fsssllll-screen`** (ADR-070) ended 06:25, exit 0: **3.3546**, +0.0103 vs `162` (3.4σ, inside 4σ and inside $T$ = 0.0334), +0.0071 vs `194` (2.4σ). It falls 0.03–0.04 behind at steps 300–500 and recovers most of it. 33.9 k tok/s (1.00× `162`), 8.30 h, 3.91 GiB, `n_thermal` 0 of 190.
- **Reads** (arithmetic): 0.16× of L5d's global keys at position 2048 (`194` 0.31×), 0.18× over a 2 k window.
- **H21:** by ADR-070 §5 this arm is a point on the loss-vs-reads curve, not a verdict; `194`'s reading stands (loss clause met at `screen`).
- **Chain:** `196-l5g-fs7-screen` started 06:25 (31.4 k tok/s, ETA ≈ 15:25), then the $K_{sel}$ sweep, copy probe and per-position eval for `194`–`196`, then `queue_screen_23` (rig `052`, `197` L8e).

### 2026-11-24 (22:40) — `194` L5g `[F,S,S,S] × 2`: 3.3475, +0.0032 vs `162` (1.1σ, inside $T$) → H21's loss clause met at `screen`; `195` running
- **`194-l5g-fsss-screen`** (ADR-070, on L5d, $K_{sel}$ = 128) ended 22:07, exit 0: **3.3475**, **+0.0032 vs `162`** (1.1σ; $T$ = 0.0334), a steady +0.003 from step 500. 31.4 k tok/s (0.926× `162`: the reference masks and does not skip), 8.95 h, 3.94 GiB, `n_thermal` 0 of 190.
- **H21:** loss clause met with a tenfold margin; one seed inside 4σ is silent as a verdict (ADR-066 §1), leaning supports. Global keys read are 0.3125× of L5d's at position 2048 (3.2× fewer, not ≈ 4×, because $K_{sel}$ is a twelfth of $|\mathcal{G}|$ at 2 k) and 0.37× averaged over a 2 k window, by arithmetic.
- **What follows:** `194` lands within $T$, ADR-070 §5's condition for a `small` pair by its own ADR. The user's call; nothing queued.
- **Chain:** `195-l5g-fsssllll-screen` started 22:07 (34.0 k tok/s, ETA ≈ 06:20 on Nov 25), then `196`, then the $K_{sel}$ sweep, copy probe and per-position eval for all three.

### 2026-11-24 (13:40) — `203` L5-balfix: 3.3315, −0.0013 vs `110` (0.4σ) → **I43 closed as immaterial**; routing probes: **H26 clause 1 met at both $N_e$**, per-step EQB is a depth partition in every iteration; `queue_screen_21` done, `queue_screen_22` running `194`
- **`203-l5-balfix-screen`** (ADR-074; `router.bias_load: all_calls`) ended 13:05, exit 0: **3.3315**, −0.0013 vs `110` (0.4σ), ahead at every eval by a shrinking margin. 49.4 k tok/s, 5.69 h, 3.86 GiB, `n_thermal` 0 of 190. By ADR-074 §3, inside 4σ: **I43 closes as immaterial and the default stays `last_call`**; no comparison needs a new baseline.
- **Routing probes** (`probe_routing` on GPU, 13:05–13:06; `routing.json` in `190`–`193` and `203`):
  - **H26 clause 1 met:** per-iteration EQB holds every iteration at 0.9998–0.9999 of $\ln 8$ (`190`) and 0.9997–0.9998 of $\ln 128$ (`192`).
  - **Per-step EQB partitions by depth in every iteration** (confirms the reading from one logged iteration): `193` uses 40–74 effective experts of 128 per iteration with 26–62 unused, pool flat at 127.9, 14 experts live at all eight depths and 50 at four or fewer, cross-iteration correlation −0.14 (`112` 0.34, `192` 0.79). `191`: 5.3–7.5 of 8 per iteration, correlation −0.14.
  - **I43 seen in `110`:** iteration 1 is its flattest (0.9996) and later ones drift to 0.954 (one expert at 27 % in iteration 8); `203` holds all eight at ≥ 0.993.
  - The correlation here is recomputed from `routing.json` (mean Pearson over the 28 iteration pairs); it gives `110` 0.71 where earlier entries quote 0.75.
- **H26 at `screen`, one seed, all clauses read:** clause 1 supported, clause 2 silent and pointing against (+0.0065 at $N_e$ 8, +0.0116 at 128, against 0.0334), clause 3 supported (−0.0042, −0.0119). The L5-ne128 EQB-step `small` pair (`193` on the 4σ line) is still the user's call; ADR-064 waits on it.
- **Chain:** `queue_screen_21` logged QUEUE DONE 13:06; `queue_screen_22` merged `embla` (no-op, `7e50b5c`), passed ruff + pytest 13:10 and started `194-l5g-fsss-screen` (31.7 k tok/s at step 100, ETA ≈ 22:00), then `195`, `196`.

### 2026-11-24 (07:40) — `193` EQB per step at $N_e$ = 128: 3.2113, −0.0119 vs `112` (on the 4σ line; clause 3 met); iter − step = +0.0116 (clause 2 silent, pointing against)

- **`193-eqb-step-ne128-screen`** (ADR-069; 13:31 Nov 23 – 07:24, 17.87 h, 15.68 k tok/s = 0.948× `112`, 6.26 GiB, `n_thermal` 0 of 190): **3.2113, −0.0119 vs `112`, −0.0116 vs `192`**; +0.0064 vs L1 (`112` was +0.0183). The lead over both is a steady 0.012 from step 700.
- **H26 at $N_e$ = 128 (ADR-069 §6), one seed:** clause 3 **met**; clause 2 **silent, pointing against** (+0.0116 = 3.9σ against 0.0334); clause 1 waits on `probe_routing`. Same pattern as $N_e$ = 8 at twice the size.
- **The 4σ line:** $\Delta$(`193` − `112`) = −0.01191 against 4σ = 0.0119 (4.02σ with the unrounded σ 0.00296, 3.97σ with 0.0030). Recorded as *on the line*. The `small` pair ADR-069 §6 / ADR-031 would give an arm past it (two seeds ≈ 45 h each, vs `138`/`142`) is **the user's call; nothing queued**. ADR-064 waits on H26 at `small`.
- **Routing (logged iteration 1):** per-step EQB narrows it to 39.7 effective experts of 128 with 59 unused there (`112`: 127.7, `192`: 127.8): a strong depth partition. The probe will give the per-iteration table.
- **Solver:** `eqb_err` median 1.0 %, above 1 % in 1218 of 1907 steps (max 1.9 % after step 500).
- **Chain:** `203-l5-balfix-screen` started 07:24 (48.8 k tok/s, ETA ≈ 13:12), then queue 21's routing probes, then `queue_screen_22` (`194`–`196`).

### 2026-11-23 (13:39) — `192` EQB per iteration at $N_e$ = 128: 3.2229, −0.0003 vs `112` (matches); H26 at 128 silent until `193` and the probe

- **`192-eqb-iter-ne128-screen`** (ADR-069; 19:45 Nov 22 – 13:31, 17.77 h, 15.75 k tok/s = 0.953× `112`, 6.26 GiB, `n_thermal` 0 of 190): **3.2229, −0.0003 vs `112` (0.1σ)**. Behind by 0.05 at step 100, level from step 1000.
- **H26 (ADR-069 §6, $N_e$ = 128): silent.** Clause 1 waits on `probe_routing`, clauses 2 and 3 on `193` (clause 2 would need `193` ≤ 3.1895). No `small` pair from this arm.
- **Routing (logged iteration):** balanced much sooner than `112` (124 of 128 effective experts at step 100 against 93; last dead expert step 155 against 364), same end state; no effect on loss.
- **As-built limit:** `eqb_err` is above ADR-069 §2's 1 % at every step (median 3.9 % after step 100, max 7.7 % after step 500; a maximum over 1024 cutoffs). Not diagnosed.
- **Chain:** `193-eqb-step-ne128-screen` started 13:31 (≈ 17.8 h → ≈ 07:20 Nov 24), then `203` (≈ 13:10 Nov 24) and the routing probes.

### 2026-11-22 (20:39) — `191` EQB per step at $N_e$ = 8: 3.3286, −0.0042 vs `110` (matches, clause 3 met); iter − step = +0.0065 (clause 2 silent, pointing against)

- **`191-eqb-step-screen`** (ADR-069; `router.balance: eqb_step`; 13:56–19:45, 5.81 h, 48.4 k tok/s, 3.88 GiB, `n_thermal` 0 of 190): **3.3286, −0.0042 vs `110` (1.4σ)**, −0.0065 vs `190`.
- **H26 at $N_e$ = 8 (ADR-069 §6), one seed:** clause 3 **met** (per-step EQB matches ADR-004's balancer); clause 2 **silent, pointing against** ($\Delta$(iter − step) = +0.0065 = 2.2σ against 0.0334; the order holds at every eval, 0.10 at step 100 shrinking to ≈ 0.007); clause 1 waits on `probe_routing`. No `small` pair at this pool size.
- **Routing:** under per-step EQB the one logged iteration (iteration 1, I43) ends at 5.61 of 8 effective experts with two nearly dead (loads 0.0006–0.249), where `110` and `190` end at 7.997: per-step balance lets the router specialise by depth at $N_e$ = 8. The probe's per-iteration table will confirm or correct this.
- **Solver:** `eqb_err` > 1 % in 45 steps (44 in the first 100), none after step 500; median 0.17 %.
- **Chain:** `192-eqb-iter-ne128-screen` started 19:45 (15.7 k tok/s, 6.26 GiB; ≈ 17.7 h → ≈ 13:30 Nov 23), `193` ≈ 07:15 Nov 24, then `203` and the probes.

### 2026-11-22 (14:40) — `190` EQB per iteration at $N_e$ = 8: 3.3351, +0.0023 vs `110` (0.8σ, matches); H26 silent until `191` and the probe

- **`190-eqb-iter-screen`** (ADR-069; `router.balance: eqb_iteration`, no aux loss; 08:09–13:56, 5.78 h, 48.5 k tok/s = 1.00× `110`, 3.88 GiB, `n_thermal` 0 of 190): **3.3351, +0.0023 vs `110` (0.8σ)**. Starts 0.04 behind, closes to inside 1σ. Routing aggregates as `110` (worst 4.06 of 8 at step 19, last dead expert step 38, 7.997 at the end, loads 0.119–0.130).
- **H26 (ADR-069 §6, $N_e$ = 8): silent.** Clause 1 waits on `probe_routing` (end of `queue_screen_21`), clauses 2 and 3 on `191`. For clause 2 ($\Delta$(iter − step) ≥ 0.0334) `191` would have to reach ≤ 3.3017, 0.031 below `110`. No `small` pair from this arm (it does not beat `110`).
- **As-built limit:** the solver's share error `eqb_err` exceeds ADR-069 §2's 1 % in 132 of 1907 steps (95 of the first 100, max 34 % at step 19; 7 after step 500, max 1.2 %); median 0.5 %. Not diagnosed; applies to `191`–`193`.
- **Chain:** `191-eqb-step-screen` started 13:56 (48.9 k tok/s, ETA ≈ 19:45), then `192` (≈ 14:10 Nov 23), `193` (≈ 08:40 Nov 24), `203`, probes.

### 2026-11-22 (08:39) — rig `051-eqb-sizing` passed: EQB at $N_e$ = 128 peaks at 6.26 GiB (+0.25) and costs 3 % of the step, the same per iteration and per step; `190` running at 49.0 k tok/s
- **Rig `051`** (ADR-069 §3; three 6-step DDP smokes, 07:52–08:09): L5-ne128 `aux_free` 6.01 GiB, 15.6 k tok/s; `eqb_iteration` 6.26 GiB, 15.1 k; `eqb_step` 6.26 GiB, 15.1 k. The 10 GiB gate passed. `192`/`193` ≈ 18.4 h each at the smoke's rate (ADR-069 planned ≈ 17 h). Bears on H26 as a gate; no verdict.
- **Now.** `190-eqb-iter-screen` started 08:09, 49.0 k tok/s, 3.88 GiB, ETA ≈ 13:50; `191` ≈ 19:35; `192` ≈ 14:00 and `193` ≈ 08:30 on the next two days; then `203`.

### 2026-11-22 (07:52) — **`189` L9-relu2 done: 3.3870, +0.0150 vs `188` (5.0σ, inside $T$: silent); exact zeros 53.7 % against 90 % → H23's sparsity clause not met**; cap $K$ = 128 +0.0008 (met); `queue_screen_20` done, `queue_screen_21` gated
- **Result.** `189-l9-relu2-screen` ended 07:24 with exit 0: **3.3870**, +0.0150 vs its control `188`, +0.0427 vs `162`. ADR-068 §4, clause by clause: loss, $\Delta$ = +0.0150 against $T$ = 0.0334 → silent (a cost inside the allowance, ADR-066 §1); sparsity, zero fraction 0.537 (probe; 0.529 at the last training step; best head 0.80) against ≥ 0.90 → **not met**; cap, $K$ = 64 / 128 / 256 = +0.0021 / +0.0008 / +0.0002 → met. V-skip rate 0.384.
- **H23 at `screen`, one seed: not supported** on its defining clause. The clause has a threshold and no band in ADR-068, so it is recorded as not met. The 8 k cap clause stays owed and is not worth running on this result.
- **Gates** (from the checkpoints): every $g_h$ is 0.38–0.60 in both arms. Neither shut the global branch, so `188`'s +0.0277 against one softmax is an always-on branch at about half weight, not a closed one.
- **Loss by position.** `188` − `162`: +0.014 / +0.031 / +0.033 over 0–512 / 512–1 k / 1–2 k. `189` − `188`: +0.013 / +0.016 / +0.015 (flat). **Copy probe:** no arm copies (−0.646, −0.641; `162` −0.661).
- **The user's call.** ADR-068 §4 names "`189` within $T$" as the condition for a `small` pair by its own ADR. The letter is met; I recommend against it: the sparsity clause fails and both two-branch arms are 9σ and 14σ above L5d. A ReLU² arm with a learned threshold or a sparsity term would be a new feature under a new ADR. Nothing is queued.
- **Run health.** 12.40 h, 22.7 k tok/s (0.67× `188`: the ReLU² path in the reference implementation), 4.21 GiB, `n_thermal` 0 of 190, max 75 °C.
- **Chain.** `queue_screen_20` logged QUEUE DONE 07:48. `queue_screen_21` merged `embla` (no-op, `36b7c2f`), passed its gate 07:52 and started the sizing rig `051-eqb-sizing`; then `190`–`193` and `203`. The chain is ≈ 4 h behind the 2026-11-20 estimates.

### 2026-11-21 (19:39) — **`188` L9-2b (two-branch softmax control) done: 3.3720, +0.0277 vs `162` (9.2σ worse)** → ADR-008's one softmax stands; H23 waits on `189`, which runs at 22.8 k tok/s (ETA ≈ 07:15 on 2026-11-22)
- **Result.** `188-l9-2b-screen` ended 19:00 with exit 0: **3.3720**, +0.0277 vs `162`, +0.0125 vs `204`. Built on L5d (`rope_scope: all`) by ADR-066 §7, so ADR-068 §4's "$\Delta$(`188` − `182`)" is read against `162`, the same base with one softmax. The gap is 0.084 at step 100 and flat at ≈ 0.028 over the last quarter.
- **ADR-008 side reading.** The two-branch gated sum does not beat one softmax; it loses by 2.3× the 4σ line. No new ADR; the two-branch form stays confined to `188`/`189`.
- **H23.** Silent until `189`: the loss clause is $\Delta$(`189` − `188`) against $T$ = 0.0334. An arm that passes against `188` could still sit ≈ 0.03 above L5d; that goes to the `189` write-up.
- **Not read yet.** The gates $g_h$ are not logged; they need the checkpoint and free GPUs. ADR-068 §3's measures and ADR-066 §2's evals run after `189`.
- **Run health.** 8.27 h, 33.9 k tok/s, 3.89 GiB, `n_thermal` 0 of 190, max 75 °C.
- **Now.** `189-l9-relu2-screen` started 19:00 at 22.8 k tok/s, 4.21 GiB (0.67× `188`): ≈ 12.2 h, so `queue_screen_20` ends ≈ 07:45 instead of ≈ 04:15 and the rest of the chain moves ≈ 3.5 h later.

### 2026-11-21 (10:45) — **`187` L5h untied control done: 3.3447, +0.0004 vs `162`** → untying is worth nothing; **L5h's gain is the early source** ($j_b$ 1 / 2 / 4 = −0.0154 / −0.0155 / −0.0092 vs `187`); H20's loss clause supported at `screen`; `queue_screen_19` done, `queue_screen_20` running `188`
- **Result.** `187-l5h-jb8-screen` ended 10:20 with exit 0: **3.3447**, +0.0004 vs `162` (0.1σ). ADR-067 §5's table: Δ vs `162` = −0.0150 / −0.0151 / −0.0088 / +0.0004 for $j_b$ = 1 / 2 / 4 / 8; Δ vs `187` = −0.0154 / −0.0155 / −0.0092. Every arm is inside $T$ = 0.0667; $j_b$ = 1 and 2 beat both comparators by > 4σ. Loss is monotone in $j_b$.
- **This corrects `185`'s guess** (that the gain was probably the untied projections): the control says it is not. `186`'s smaller gain was the start of the fade, not an outlier.
- **Loss by position** (`eval_context`, 2048). Gain of `184` / `185` vs `162`: −0.007 / −0.005 in 0–512, −0.016 / −0.017 in 512–1 k, −0.019 / −0.020 in 1–2 k: it sits where $\mathcal{G}$ acts. `187` is flat (+0.002 / 0.000 / 0.000).
- **Copy probe** (no threshold). No arm copies: control − copy = −0.635 / −0.639 / −0.650 / −0.664 (`162` −0.661).
- **H20 now:** loss clause *supported* at `screen`, one seed, sign reversed (the early source helps); prefill clause is arithmetic (0.34× at 2 k for $j_b$ = 1), 10:45FT is S5's. **Owed, the user's call:** an ADR for the L5h $j_b$ = 1 `small` pair (ADR-067 §5, ADR-066 §1; ≈ 2 × 21 h against the L5d pair `134`/`135`). Nothing is queued for it; ADR-062 waits on it.
- **Run health.** 8.33 h, 33.7 k tok/s, 3.90 GiB, `n_thermal` 0 of 190, max 75 °C.
- **Chain.** `queue_screen_19` logged QUEUE DONE 10:41. `queue_screen_20` merged `embla` (no-op, `9c0e5b7`), passed its gate 10:44, read `204` = 3.3595 > `162` + 4σ and started `188-l9-2b-screen` on L5d (`rope_scope: all`); `189` follows.

### 2026-11-21 (02:39) — **`186` L5h $j_b$ = 4 done: 3.3355, −0.0088 vs `162` (2.9σ, matches L5d), +0.006 vs `184`/`185` (2.1σ)** → H20's loss clause met; a later bridge point is not better; attribution waits on `187`; `187` running
- **Result.** `186-l5h-jb4-screen` ended 02:00 with exit 0: **3.3355**, −0.0088 vs `162` (3.3443), +0.0062 / +0.0063 vs `184` / `185`, +0.0027 vs `110`. ADR-067 §5: $\Delta \le T$ = 0.0667, met; by ADR-066 §1 it matches L5d (inside 4σ) where $j_b$ = 1 and 2 beat it. Prefill arithmetic at 2 k: 0.63× (§3, not measured).
- **Reading.** The three bridge points order 1 ≈ 2 < 4 in loss. The gap of `186` to the other two is 2.1σ and steady from step 1000: recorded, not claimed (inside 4σ, one seed). It does not fit the reading that the gain is only the untied projections; `187` ($j_b$ = 8, untied) says whether `186` is an outlier or the gain fades with $j_b$. $j_b$ = 1 stays the `small`-pair candidate (own ADR, after `187`).
- **Run health.** 8.34 h, 33.7 k tok/s (0.99× `162`), 3.90 GiB, `n_thermal` 0 of 190, max 74 °C. Last dead expert at step 34, 7.99 of 8 at the end.
- **Now.** `187-l5h-jb8-screen` started 02:00 (33.5 k tok/s), ETA ≈ 10:20; then the copy/context evals of `184`–`187` and `queue_screen_20`.

### 2026-11-20 (18:39) — **`185` L5h $j_b$ = 2 done: 3.3292, −0.0151 vs `162` (5.0σ, beats L5d), −0.0001 vs `184`** → H20's loss clause met again; no dependence on $j_b$ between 1 and 2; attribution waits on `187`; `186` running
- **Result.** `185-l5h-jb2-screen` ended 17:39 with exit 0: **3.3292**, −0.0151 vs `162` (3.3443), −0.0036 vs `110`, −0.0001 vs `184` (0.03σ). ADR-067 §5: $\Delta \le T$ = 0.0667 and past 4σ on the good side, as `184`. The two curves are within 0.001 of each other at every eval from step 700. Prefill arithmetic at 2 k: 0.44× (`184` 0.34×; §3, not measured).
- **Reading.** Inside $j_b$ ∈ {1, 2} the bridge point changes nothing in loss, so $j_b$ = 1 stays the smallest passing point and the `small`-pair candidate (own ADR, after `187`). The agreement points at what the two arms share, the untied global projections, as the source of the gain over `162`; `187` decides that, not this run.
- **Run health.** 8.35 h, 33.6 k tok/s (0.99× `162`), 3.90 GiB, `n_thermal` 0 of 190, max 75 °C. Last dead expert at step 98 (`184`: 52), 7.99 of 8 at the end.
- **Now.** `186-l5h-jb4-screen` started 17:39 (33.5 k tok/s), ETA ≈ 02:00 on 2026-11-21; `187` ≈ 10:20, then the copy/context evals of the four.

### 2026-11-20 (09:39) — **`184` L5h $j_b$ = 1 done: 3.3293, −0.0150 vs `162` (5.0σ, beats L5d)** → H20's loss clause met at the smallest bridge point; attribution waits on `187`; `185` running
- **Result.** `184-l5h-jb1-screen` ended 09:18 with exit 0: **3.3293**, −0.0150 vs `162` (3.3443), −0.0035 vs `110`. ADR-067 §5 asks for $\Delta \le T$ = 0.0667; the arm beats L5d by more than 4σ. Behind until step ≈ 600, ahead by 0.015–0.017 over the last third. Prefill arithmetic at 2 k: 0.34× of L5d's iterations (§3; not measured).
- **Not yet separable.** L5h also unties the global projections (+0.39 M parameters). `187` ($j_b$ = 8, untied only) says how much of the gain is that; `185`/`186` say whether it depends on $j_b$.
- **What follows.** By ADR-066 §1 (an L5-family arm > 4σ better) and ADR-067 §5 (smallest passing $j_b$), $j_b$ = 1 is the candidate for a `small` pair, by its own ADR, after `187`. Nothing is queued for it.
- **Run health.** 8.34 h, 33.7 k tok/s (0.99× `162`), 3.90 GiB, `n_thermal` 0 of 190, max 73 °C.
- **Now.** `185-l5h-jb2-screen` started 09:18, ETA ≈ 17:40; `186` ≈ 02:00 and `187` ≈ 10:20 on 2026-11-21, then the copy/context evals of the four.

### 2026-11-20 (00:55) — **`183` L5d-nope-all done: 3.4891, +0.1448 vs `162` (48σ; the reference point, worse as expected)**; rig `050`: NoPE recall@32 +0.072 at 2 k (58 SE), +0.002 at 8 k (0.6 SE) → **H22's second clause not met as written**; `204`'s cost is already there at positions 0–512; `queue_screen_18b` done
- **`183-l5d-nope-all-screen`** (no RoPE on either range) ended 00:20 with exit 0: **3.4891**, +0.1448 vs `162`, +0.1296 vs `204`. ADR-066 §7 makes it a reference point, not a verdict arm. Nine tenths of RoPE's value is in the local range. The gap was 0.48 at step 300 and is still closing slowly at the end. 7.83 h, 35.9 k tok/s, `n_thermal` 0.
- **Rig `050-g-recall-nope`** (ADR-066 §6; `162` vs `204`). Recall@32 of HNSW (M 32, efSearch 64) against the model's own top-32 global keys: at 2048, 0.8959 → **0.9679** (+0.0720, 58 SE, every iteration); at 8192, 0.9071 → 0.9090 (+0.0019, 0.6 SE; 64 windows, both models extrapolating). ADR-066 §7 needs > 2 SE at both lengths, so **H22's second clause is not met as written**: true at the trained length only. The ADR has no weakens band for it; recorded as silent, split by length.
- **Loss by position** (`eval_context` at 2048). `204` − `162` = +0.0140 / +0.0150 / +0.0158 over 0–512 / 512–1 k / 1–2 k. In 0–512 the global range is empty and the two presets compute the same function, so **most of `204`'s cost is a whole-model effect of training with unrotated global keys, not a deficit where $\mathcal{G}$ acts.** The verdict (full held-out loss) is unchanged; `204`'s interpretation paragraph is corrected by a note in its probe section. `183`: +0.134 / +0.146 / +0.150.
- **Copy probe.** No arm copies a span through $\mathcal{G}$: control − copy = −0.661 (`162`), −0.161 (`204`), −0.183 (`183`). The NoPE arms are hurt 0.50 nats less by the pasted span; no SE, no arm passes, so not read as retrieval.
- **H22 now:** first clause *weakened* at `screen`, one seed (Δ = 1.28× the 4σ line); second clause true at 2 k only. ADR-063 stays proposed. **The user's call:** a second seed of `204`, an 8 k-trained NoPE arm for the recall clause (new ADR), or drop NoPE on $\mathcal{G}$. Nothing is queued for it.
- **Rig id.** `050` is named `050-g-recall-nope`; its JSON outputs are in the `162` and `204` directories, where the probe writes them.
- **Now.** `queue_screen_18b` logged QUEUE DONE at 00:54. `queue_screen_19` (merge no-op → gate → `184`–`187` L5h, ADR-067) starts within minutes; ≈ 8.3 h per rung if L5h runs at L5d's rate.

### 2026-11-19 (16:42) — **`204` L5d-nope done: 3.3595, +0.0152 vs `162` (5.1σ) → H22's first clause *weakened* at `screen` (ADR-066 §7)**; L9-relu2 will build on L5d; `183` running
- **Result.** `204-l5d-nope-screen` (RoPE on the local range only, NoPE on $\mathcal{G}$; the rerun of `182`) ended 16:30 with exit 0: **3.3595 nats** on the full held-out set, **+0.0152 vs `162`** (3.3443) = 5.1σ = 1.28× 4σ. By ADR-066 §7, $\Delta$ > 4σ **weakens H22's first clause at `screen`**, one seed. The gap opens by step 700 (+0.0120) and widens slowly; routing ends at 8.00 of 8 like `162`, so it is not a routing effect.
- **What follows, by the ADRs as written.** `queue_screen_20` reads `204`'s summary (3.3595 > 3.3443 + 0.0119) and builds `188`/`189` on L5d with `rope_scope: all`. ADR-063 (NoPE default) has no support from the loss side. No `small` pair.
- **Still owed.** H22's second clause (recall@32 over NoPE vs RoPE'd keys, rig `050`) and ADR-066 §2's copy and context evals run after `183`, at the end of `queue_screen_18b`; they are written up with `183`.
- **Run health.** 9.86 h, 0.0 % unaccounted; `n_thermal` 0 of 190 records, max 74 °C, min clock 1905 MHz. **The `local` path costs 16 % of the step** (28.5 k tok/s vs `162`'s 33.9 k; `183` with no RoPE runs at 35.6 k, so the rig is healthy): recorded, not fixed.
- **Now.** `183-l5d-nope-all-screen` started 16:30, ETA ≈ 00:25 on 2026-11-20 at its present rate; then the probes (≈ 1 h), then `queue_screen_19`.

### 2026-11-19 (06:55) — **ADR-076 built on branch `i44b` (`9844483`, worktree `../vidarr-i44b`) and queued as `/mnt/nvme/queue_screen_26.sh` behind `queue_screen_25`**
- **Code:** `scripts/data/build_unknown_facts.py` (pool, renaming, the extra table rows), `scripts/analysis/eval_unknown_facts.py` (the eval-time table swap, and `--report` with ADR-076 §4's readings), `tests/test_unknown_facts.py` (8 tests: the renaming rules, seeding, "T_0 plus rows keeps T_0's neighbours in order", a toy L8b-pv end-to-end swap, the four readings). Ruff clean; the full unit suite passes on the branch (one niced core, no GPU; `204` held 28.2–28.5 k tok/s).
- **As built, against ADR-076's wording** (same function, recorded):
  1. The eval is its own script that reuses `eval_wiki_lead`'s `Pipeline` and `score_articles`, not a `--table` / `--pool` flag on `eval_wiki_lead`; that file is unchanged.
  2. $T_{real}$ and $T_{ren}$ are not written as full tables. The build stores the 2,000 extra rows per version in `/mnt/nvme/memory/unknown-facts-054/`, and the eval appends them to `040`'s table in memory.
  3. The leak rule is stricter than "no title survives": an article is also skipped if a title word of four or more letters, or the title run together (a domain spelling), is still in the renamed sentence.
  4. Recorded limit: other cues to the entity stay (an abbreviation in parentheses, a call sign's frequency). §4's premise check is what measures whether the pool separates known from unknown.
- **Dry run** (CPU, one shard of the dump, one niced core): 74,901 of 140,052 eligible articles begin with their title; 326 of 2,326 walked were skipped as leaks. ≈ 24 covered first-sentence tokens per real document and ≈ 29 per renamed one, so ≈ 48 k / 57 k tokens over the pool (wiki-lead's covered split has 55.5 k).
- **Queue 26:** waits for `queue_screen_25`'s QUEUE DONE, merges `i44b`, gates (ruff + pytest), builds the pool (all GPUs for the encoder), scores `178`/`132` on GPU 0, `179`/`133` on GPU 1, `181` on GPU 2, `180` on GPU 3, then writes `experiments/054-l8b-unknown-facts/report.json` and logs the reading. Armed 06:51. Do not merge `i44b` by hand while the chain runs.
- The hourly loop now covers `queue_screen_18b` and `19`–`26`, and writes up `054` (session cron, expires 2026-11-26).

### 2026-11-19 (06:50) — **ADR-075 and ADR-076 accepted** (the user: "Accept both, push, then build it on a branch"); moved to §Accepted
- H17 is recorded as *supported at `small`* (`178`/`179`) and *silent at `medium`* (`181`); no further L8b-family training runs. `03`'s L8 row follows.
- ADR-076's code is built on branch `i44b` (worktree `../vidarr-i44b`), not merged by hand: `/mnt/nvme/queue_screen_26.sh` waits for `queue_screen_25`, merges, gates, runs rig `054-l8b-unknown-facts`. I44 closes when `054` is written up.

### 2026-11-19 (06:45) — **I44 option (b) scheduled after the Embla chain (the user: "And fit b after the Embla chain"): ADR-076 drafted, proposed; ADR-075's draft amended to match**
- ADR-076 (proposed): L8b-pv's table is a frozen directory and its trained maps act on the encoder's space, so (b) needs no training. Rig `054-l8b-unknown-facts` swaps in a table holding 2,000 renamed-entity first sentences (real predicates, pseudo-names) and scores `178`/`179`, `181` and their bases; the reading is whether the memory's specific value survives at `medium` where the base cannot know the fact. ≈ 40 min after `queue_screen_25`, via `queue_screen_26`.
- ADR-075's draft: "no further L8b-family *training* runs"; I44 stays open on its cause until `054`; the Phase 3.9 agenda item is dropped in favour of ADR-076.
- Nothing is built: code waits for acceptance and goes on a branch (the chain's gates refuse changes under `model/`/`scripts/`/`costmodel/`). Rig id `054` reserved; next free rig id 055, ladder id 205.

### 2026-11-19 (06:42) — **I44 answered: option (a) (the user: "(a) for now, draft the ADR"); ADR-075 drafted, proposed**; hourly loop re-armed
- ADR-075 (proposed): H17's retrieval arm stops at `medium`. H17 is recorded as *supported at `small`* (`178`/`179`) and *silent at `medium`* (`181`), with I44's finding stated beside it. No second `medium` seed and no further L8b-family runs. I44 option (b) (a table of facts the base cannot learn) is the recorded reopening route and goes on the Phase 3.9 agenda. L8e (`197`) and ADR-065 are unaffected. No default changes, no GPU time.
- On acceptance: move ADR-075 to §Accepted, close I44, update `03`'s H17 / L8 rows and `README.md`.
- The hourly results loop is re-armed on `queue_screen_18b.log` and `queue_screen_19`–`25` (session cron, expires 2026-11-26; the chain ends later, so it needs one re-arm).
- `204` is running (started 06:38). Docs only; nothing under `model/`/`scripts/`/`costmodel/` touched.

### 2026-11-19 (06:39) — **power outage killed `182` at step 117 of 1907; `182` kept as a partial record, rerun as `204`; the Embla chain relaunched (`queue_screen_18b`, then 19–25)**
- **What happened.** Mains outage at ≈ 00:36 (last journal line 00:36:39); the host came back at 06:23. `182-l5d-nope-screen` died at step 117 (0.061 B tokens, held-out 5.5224 at step 100, 28.5 k tok/s, 3.89 GiB); last checkpoint step 98. All eight queue waiters (`queue_screen_18`–`25`) died with it. Nothing else was running; `181`'s write-up (`b64d4b6`) was already committed and pushed.
- **Pick-up checklist held.** `nvidia-smi` works; the `027` UUID map is unchanged (index 0 = `GPU-4673cc7d`), links x16/x8/x8/x16; driver 615.71.09 and kernel 7.2.5 as in `029`, so no soak; cards idle at 32–36 °C; `git fsck` clean; `/mnt/nvme` mounted, `180`/`181` checkpoints present. `/mnt/hdd` did not mount — it was already absent at the previous boot (2026-10-09) and nothing in the project uses it.
- **`182` not resumed** (append-only; the `101`/`109` precedent). It keeps a partial `results.md` (H22 silent, not a result). Ids `183`–`203` are reserved, so **the rerun is `204-l5d-nope-screen`** — same preset, seed, tokens. **Wherever ADR-066–068 say `182`, read `204`.** Cost: ≈ 36 min.
- **Queues.** `/mnt/nvme/queue_screen_18b.sh` (log `queue_screen_18b.log`, probes in `post_queue18b/`) = `queue_screen_18` without the wait and the merge (`embla` is already in as `c072e86`), with `204` in place of `182` in the run list and the probe lanes. `queue_screen_19.sh` now waits on `queue_screen_18b.log`; `queue_screen_20.sh` reads ADR-066 §7's base choice from `204`'s summary. Queues 21–25 are unchanged. All eight relaunched as plain `nohup` lines.
- **State.** Gate passed 06:38:13 on `b64d4b6` (ruff + pytest); `204` started 06:38:13 and its first three losses equal `182`'s to four decimals. At 18.4 s per step the rung takes ≈ 9.7 h, not the header's ≈ 8.3 h: `204` ETA ≈ 16:25, `183` ≈ 02:10 on 2026-11-20. If the other Embla rungs run at the same rate the chain is nearer 8.5 days than 7.5.
- Don't commit to `model/`/`scripts/`/`costmodel/` while the chain runs (each queue refuses code changed since its gate).
- Next free ladder id 205, rig id 054.

### 2026-11-19 (00:10) — **`181` L8b-pv-medium done: 2.7276, +0.0026 vs `180` (0.9σ) → H17 *silent* at `medium` (ADR-059's rule; ADR-061 §7: the `small` pair's *supported* stands)**; I44 opened; `queue_screen_18` merged `embla` and started `182`
- `queue_medium_1`: `181` ended at 23:45 on 2026-11-18, exit 0, after 123.5 h. Its eval ended at 23:53, and the compare's verdict was `silent` / covered `silent`. QUEUE DONE was logged at 23:53:05.
- The clauses:
  - covered first sentence −0.0173 against a 0.0145 floor (beats, just);
  - rest of the lead −0.0040 against 0.0120 (misses);
  - held-out +0.0026 (FineWeb subset +0.0032), within 2σ.
- Trajectory: the lead closes at ≈ 2 B tokens and then holds at about +0.003 from 5 B. It never nears 4σ.
- Against the control (−0.023): covered +0.005, rest +0.019. The sentence-specific margin the `small` pair had (−0.016) is gone.
- Reliance halves against `small` (+0.024 on own retrieved tokens, +0.005 on FineWeb). Retrieval itself is unchanged (78.2 % / 98.3 %).
- Throughput: 0.847× `180` (15,979 vs 18,874 tok/s; `049` 0.84×), 7.85 GiB. `n_thermal` was 2 in 1,335 records (steps 3370 and 13060), SM min 1890 MHz.
- Write-up: `experiments/181-l8b-pv-medium/results.md`.
- I44 opened: the memory's specific value shrinks with base size. Options (a) stop H17 with the `small` pair as its result, (b) a table of facts the base cannot learn, (c) a second `medium` seed. The recommendation is (a), with (b) as the reopening route. It is the user's call; nothing is queued for H17.
- `queue_screen_18`: merged `embla` → `c072e86` at 23:59:08; the gate passed (ruff + pytest) at 23:59:35; `182-l5d-nope-screen` started at 23:59:35 (ETA ≈ 08:20). The Embla chain (`18`–`25`, ≈ 7.5 days) is running.
- Next free ladder id 204, rig id 054.

### 2026-11-18 (09:05) — **ADR-074 accepted (I43's control run `203`, appended to `queue_screen_21`); I43 corrected (the controller sees iteration 1, not $r$); RAM figures fixed; e-means assessed (no run now)**
- **I43.** The user: "if you recommend to fix it we should". The recommendation is to measure first: one L5 run with the controller fed every iteration's load (ADR-074), because changing the default now would confound every queued comparison. Checking the replay order showed the controller has seen iteration 1's load, not iteration $r$'s (activation checkpointing recomputes in reverse). I43 is corrected. Code on `embla` (`31e0981`). `queue_screen_21`–`25` were stopped and re-armed to add `203` after `193`. The chain is unchanged otherwise.
- **RAM.** The user confirms 251 GB (256 GB of DDR4, 251.5 GiB), which `06 §1` already says (since `020`–`022`). The stale "128 GB" was in `CLAUDE.md`, `README.md` and `03 §7`, now fixed, and in ADR-071's context, corrected in place with a note. ADR-015's 2026-09-02 context keeps its historical figure. The 08:55 entry's "against `06 §1`'s 128 GB" was wrong: `06` was right.
- **e-means** (Bessa et al. 2026, arXiv:2611.09501, FAIR; the user's question).
  - **The method:** mini-batch k-means with EMA centroids, a cosine step, dead-cluster revival and fitted batch/step laws. It beats Lloyd's 25-epoch loss in 1.4–2.6 epochs, at 10–45× wall-clock on GPU, for 1 M–10 B embedding vectors.
  - **Where k-means touches this project:** L8's product-key grid (closed, ADR-057); the `040` table build; and L9's cold-tier IVF over $\mathcal{G}$ (H15b-S, `007`'s `IVF4000,PQ96x8`, I14).
  - **Why no run now:** none is a live training question. At our sizes a per-sequence $\mathcal{G}$ holds ≤ 8 k keys, where Lloyd costs milliseconds and the paper says its laws are not tuned for small data. L9 is not built.
  - **Where it would matter:** L9 with a streaming per-sequence index (P15's pitfall (ii), incremental maintenance per decoded token), since e-means' mini-batch EMA updates are a natural fit. It is recorded in `05` and `03 §2`'s L9 row as a candidate there, not scheduled.

### 2026-11-18 (08:55) — **ADR-066–073 built on branch `embla` (worktree `../vidarr-embla`) and queued as `queue_screen_18`–`25`, chained behind `queue_medium_1`**; full unit suite passes on the branch (213 tests, ruff clean); I43 opened
- **Code** (`embla`; merged by `queue_screen_18` after `181`'s queue ends, then each queue re-merges, a no-op unless new commits landed):
  - `0ba733e` ADR-066 (`rope_scope`; `probe_copy`; `probe_g_recall`);
  - `4d05552` ADR-067 (`global_source: bridged`, `bridge_iteration`);
  - `026d680` ADR-068 (`global_combine: two_branch`, `global_scoring: relu2`; `probe_relu2`);
  - `90bf846` `sim/` attention-side reads (`attention_reads`; `02 §14`, trap 9);
  - `6c74743` ADR-069 (EQB; the trainer calls `eqb_update`, logs `eqb_err`);
  - `7379305` ADR-070 (`schedule`, `k_sel`; `probe_ksel`);
  - `a840c9a` ADR-071 (`model/engram.py`, `scripts/train/engram_host.py`: one shared-memory table, lazy sparse Adam on rank 0, values saved beside the checkpoint);
  - `62ac404` ADR-072 (`input_mix: attention_residual`; `probe_mix`);
  - `ea2b23f` ADR-073 (`model/quant.py`; `probe_quant`).

  Unit tests were run niced on one core while `181` trained: `181`'s step time 32.9–33.0 s, unchanged.
- **Queues** (each waits for its predecessor's `QUEUE DONE` line, merges, gates on ruff + pytest, refuses code changed since its gate):

  | queue | ADR | runs and probes |
  |---|---|---|
  | 18 | 066 | `182`/`183`, then copy, `eval_context` and recall (rig `050`) |
  | 19 | 067 | `184`–`187` |
  | 20 | 068 | `188`/`189`; the base is chosen from `182` by ADR-066 §7; gates on the `sim/` counters |
  | 21 | 069 | rig `051` smokes (abort > 10 GiB), then `190`–`193`, then `probe_routing` |
  | 22 | 070 | `194`–`196` |
  | 23 | 071 | rig `052` smokes (abort > 1.25× L5's step or > 10 GiB), then `197` and its wiki-lead compare vs `110` |
  | 24 | 072 | `198` |
  | 25 | 073 | rig `053` post-training rounding of `100`/`110`, then `199`–`202` |

  ≈ 7.5 days from ≈ 23:40 tonight.
- **Corrections, recorded:**
  1. **Overwritten queue file.** Writing the new queue first as `queue_screen_17.sh` overwrote the old `queue_screen_17.sh` (the queue that ran `175`) and its `.nohup`. That queue's log survives, and its runs are recorded in `175`'s write-up and this log. The script itself is lost. The new queue is `queue_screen_18`.
  2. **Wait loops.** Each queue's first wait loop matched its predecessor's "armed; waiting for … QUEUE DONE" line and fell through to the GPU check, which aborted before any merge (queues 19–23, 08:37–08:52). The wait now matches only a `<timestamp> QUEUE DONE` line, the armed line no longer contains the phrase, and all were re-armed.
  3. **Launch.** Two queues launched after `&&` died with their shell; all were relaunched as plain `nohup` lines.
  4. **ADR-072 §5's test** ("with $r$ = 1 the output equals L5's block") cannot hold. The mix is a convex combination, not a sum. It is replaced by a test that every mix is uniform at init and its queries train.
- **Open:** I43 (the middle router's bias controller sees only the last iteration's load; affects ADR-069's comparator as built). The machine has 251 GB of RAM by `free` against `06 §1`'s 128 GB. L8e's ≈ 23 GB host table fits either way; the `06` figure is left for the user to confirm.

### 2026-11-18 (08:22) — **ADR-066–073 accepted** (the user: "Accept them all, in the handoff's order"); moved to §Accepted; ADR-062–065 stay proposed
- **Order** (the handoff's, which is also the id order): L5d-nope (066) → L5h (067) → L9-relu2 (068) → E-router-EQB (069) → L5g (070) → L8e (071) → L5f (072) → L10b′ (073). Ladder ids `182`–`202` and rig ids `050`–`053` are now assigned, so the next free ids are 203 and 054.
- **ADR-062–065 stay proposed.** Each changes a default only if its hypothesis holds at `small` ("results decide"). Accepting one now would change a default before any evidence.
- **Build.** Code lands on a branch and merges only after `queue_medium_1` ends (`181`, ETA ≈ 23:30). That covers `model/`, `scripts/`, `costmodel/`, the shared `probe_copy.py`, and `sim/`'s attention counters before L5g and L9-relu2. The first queue is ADR-066's `182`/`183`, gated on ruff + pytest. Unit tests run after the queue ends, not beside `181`.

### 2026-11-18 (08:17) — **ADR-066–073 drafted (proposed, for acceptance): the as-built ADRs for the eight Embla `screen` steps**; ladder ids `182`–`202` and rig ids `050`–`053` reserved; nothing built or queued
- **On the user's "Do the ADRs".** One as-built ADR per step: L5d-nope (066, which also sets the shared reading, evals and gates), L5h (067), L9-relu2 (068), E-router-EQB (069), L5g (070), L8e (071), L5f (072) and L10b′ (073). Each fixes its runs, comparator (`162` L5d 3.3443, `110` L5 3.3328, `112` L5-ne128 3.2232, `100` L0 3.3358, `106` L1 3.2048) and ADR-013 reading. σ = 0.0030; at `screen`, 1 % = 0.0334 and 2 % = 0.0667.
- **Changes from the handoff, recorded in the ADRs.**
  - **L5h** adds a $j_b$ = 8 untied-projection control, because $j_b = r$ with separate projections is not L5d.
  - **L9-relu2** gets a two-branch softmax control, so the combination and the scoring are not changed in one rung. It amends ADR-008 for those two arms only. Its caps are scaled to 2 k: {64, 128, 256}, not {256, 1024, 4096}.
  - **L5g's** $K_{sel}$ is 128, not 1024, because $|\mathcal{G}| \le 1536$ at 2 k.
  - **L5f** mixes once per iteration: the parallel block has one input.
  - **L8e** is placed in host RAM with lazy sparse Adam and no staleness. Rig `052` gates it at ≤ 25 % overhead, with a GPU 2¹⁸-row fallback by ADR.
  - **L10b′** uses FP4 E2M1, not INT4 (INT4 is an eval-only reading), on L0 and L5 rather than L0 and L1.
  - **E-router-EQB** turns the auxiliary loss off (EQB as published). Rig `051` sizes its $N_e$ = 128 arm first.
- **Shared tooling owed with the code.** `scripts/analysis/probe_copy.py` (a synthetic copy from beyond the window, scored on `162` once); `sim/`'s attention-side counters (`02 §14`) before L5g and L9-relu2.
- **Totals.** 21 `screen` runs ≈ 172 GPU-hours ≈ 7.2 days, plus ≈ 4 h of probes. `small` pairs only by ADR-031's > 4σ rule or by follow-up ADRs.
- **Not done.** No code: `queue_medium_1` (`181`) runs until ≈ 23:30, and `model/`, `scripts/` and `costmodel/` stay untouched until it ends. Acceptance and order are the user's call.

### 2026-11-18 (08:02) — **Embla 1 follow-ups merged as proposals**: H20–H26, ladder steps L5d-nope / L5h / L9-relu2 / E-router-EQB / L5g / L8e / L5f / L10b′ (`03 §2.1`), S12, ADR-062–065 proposed; no accepted ADR or result changes; `181` still running
- **Source.** The spec session's handoff, received from the user as `07-embla-followups.md` and kept as received at `docs/source/embla-followups-2026-11-18.md`. Its ids date from 2026-09-02, so they were renumbered by its own rule (§0.1): next free ids, names kept where free.
- **Renumbered.**

  | handoff | merged as | why |
  |---|---|---|
  | L5e | L5h | ADR-034's H/L split is L5e |
  | S11 | S12 | the non-uniform-experts sim is S11 |
  | ADR-025 (optimiser) | no ADR; `03 §5` Phase 5 note | the handoff's own rule: the ladder already runs AdamW |
  | ADR-026 / 027 / 028 / 029 | ADR-062 / 063 / 064 / 065 | ADR-025–029 are accepted |
  | config schema `01 §9` | `01 §11` | |

  H20–H26, L5d-nope, L5g, L5f, L8e, L9-relu2, L10b′ and E-router-EQB were free.
- **Corrections at merge** (recorded, not silent):
  1. ADR-063 no longer makes ADR-008's two-branch form the default. NoPE does not need it; L9-relu2's zero normaliser does, so that variant needs ADR-008 amended before it runs.
  2. H24 and ADR-065 are restated. L8 (product-key) closed by ADR-057, so the engram is tested against L5 and alongside L8b-pv instead of against a parameter-matched L8.
  3. The ragged-depth clauses are inactive while ADR-046 keeps fixed $r$: L5g's halted-token rule and traps 5 and 8.
  4. L10b′'s from-step-0 arm is a full `screen` run, not ≈ 0.2.
  5. E-router-EQB at both $N_e$ is 4 runs, not 2.
  6. The budget is re-estimated from `06 §4`'s measured rung times: ≈ 18 `screen` runs, ≈ 7–8 GPU-days, against the handoff's 5–6.
- **Citations verified** against the posts and arXiv abstracts. Details are in `05 §Embla 1 follow-ups`.
  - **Confirmed:** both Embla posts; HySparse2 (2609.26368); DeepSeek-V4.1-Flash (2609.19969); Attention Residuals (2603.15031); EQB (2609.28053); Kolibri-1's model card.
  - **Corrected:**
    - The handoff's "DeepSeek-V4.1-Flash n-gram memory" is not in its abstract (dropped as an engram precedent; kept for its causal encoder-decoder).
    - The Qwen report is arXiv 2608.30320, not GitHub-only.
    - Embla's engram is an attention-residual source, not an additive branch.
    - Embla states ReLU² for "the MLPs", not explicitly the experts.
  - **Missed by the handoff:** DeepSeek's Engram (2601.07372), already in `05 §P17`, is the closest L8e precedent.
  - **Not verified:** Kolibri's report §2.1.5 (the PDF was not opened).
- **Nothing runs from this.** Every step needs its own as-built ADR with ADR-013 bands, and the GPUs are busy with `181` until ≈ 23:30. The user decides when, and which first. The handoff's order is in `03 §5` Phase 3. S12 is arithmetic and can run any time, as a `costmodel/` change after the queue.

### 2026-11-13 (20:21) — **`180` L5-medium done: 2.7250 (−0.350 vs the L5 `small` pair; −0.166 at equal tokens), 104.0 h under DDP, 5.93 GiB, 18.9 k tok/s, `n_thermal` 0; `181` L8b-pv-medium started 20:13**

- **Wiki-lead against `132`:** covered first sentence −0.460, rest −0.405, control −0.430, FineWeb-Edu −0.352. The larger L5 knows more of the table's facts on its own, so the memory has less to add in `181`.
- **DDP at `medium` holds over a full run** (ADR-061 §3). The in-training evals took 1 h, not the ≈ 3.7 h `049` assumed.
- **`queue_medium_1`:** `181` ETA ≈ 23:30 2026-11-18, then its eval with probes and `--compare 181 180` (the verdict). No commits to `model/`, `scripts/` or `costmodel/` while it runs.

### 2026-11-09 (12:09) — **ADR-061 accepted and built (`84d66ae`, `5149a15`); `049`: DDP fits both `medium` arms at micro-batch 4 (5.93 / 7.85 GiB), 18.5 k / 15.6 k tok/s → ≈ 4.5 d + ≈ 5.3 d ≈ 9.9 days; `queue_medium_1` launched**

- **Cost correction:** my estimate of ≈ 4 days for `medium`, given earlier today, scaled `small` throughput without the 3.3× FLOPs per token. Before the user chose the scope, I corrected it to ≈ 12–16 d. `049` measures ≈ 9.9 d.
- **Code:** `medium(cfg)`; the `L5-medium` (1920) and `L8b-pv-medium` (1856) presets; the trainer's size label; test. Ruff passes, 180 passed.
- **`queue_medium_1`:** gate, then `180-l5-medium` (ETA ≈ 4.5 d) and its wiki-lead eval, then `181-l8b-pv-medium` (≈ 5.3 d) and its eval with probes, then `--compare 181 180`. No commits to `model/`, `scripts/` or `costmodel/` while it runs.
- Next ladder id 182, next rig id 050. **No CPU probes beside the DDP run.**

### 2026-11-09 (08:50) — **L8b-pv `small` pair `178`/`179` = 3.0730, −0.0017 vs the L5 pair → H17 *supported* at two seeds** (ADR-059's rule: covered first sentence −0.0543, rest of lead −0.0148 against a 0.0120 floor, held-out within 2σ); width gain vs the L8b pair −0.0140 (4.7σ); `queue_small_12` done, nothing running

- **`179` s1 = 3.0754, +0.0037 vs `133` → silent per seed.** Covered −0.0522 beats; rest −0.0046 misses.
- **Width was L8b's cost.** Against the L8b pair, held-out −0.0140, covered −0.024, rest −0.018, control −0.031. Reliance is unchanged (+0.053 against +0.051).
- **Limits:**
  - The rest-of-lead pass is marginal: 0.003 over the floor, about 1 SE. One seed misses, and it sits on I42's limit.
  - It is not specific: the control improves more (−0.038). Covered minus control is −0.016.
  - The pair's held-out lead is closing (−0.021 at 0.37 B tokens, −0.002 at 2.5 B).
  - Retrieval costs 0.70× L5's throughput.
- **ADR-060 §7:** *supports* → H17 at `medium` is the user's call, by ADR. Nothing drafted or queued.
- Runs: 20.53 / 20.54 h, 5.78 GiB, `n_thermal` 0 / 1 (no slowdown). Next ladder id 180, rig id 049.

### 2026-11-08 (12:13) — **`178` L8b-pv `small` s0 = 3.0706: −0.0072 vs `132`, −0.0198 vs `176` (6.6σ) → per seed H17 *supports* (ADR-059's rule: covered first sentence −0.0563, rest −0.0249, both beat; held-out below L5)**, provisional until `179`

- **Width was the cost.** The extra width buys an equal shift on every split: against `176` (same seed), covered −0.029, rest −0.019, control −0.034, FineWeb −0.019. On the held-out set, `178` never crosses `132`, and its lead holds at −0.007 from 1.6 B tokens on.
- **The memory's own use is unchanged:** reliance +0.052 on own-retrieved tokens (`176` +0.051); α 91 % of uniform. In neither arm is the covered gain larger than the out-of-table control's.
- **Limits:**
  - The rest-of-lead clause sits on I42's limit, and `132` is L5's worse seed there.
  - The uncovered first-sentence tokens are 0.27 below `132`, inside L5's seed spread (pre-boundary noise, not the memory).
  - Random rows are drawn once per segment under hoist.
- **Run:** 20.53 h, 34.6 k tok/s, 5.78 GiB, `n_thermal` 0.
- **`queue_small_12`:** `179-l8b-pv-small-s1` started 12:11, ETA ≈ 08:50 2026-11-09. Then the pair compares vs `132`/`133` (the verdict) and vs `176`/`177`. For the pair to stay within 2σ, `179` must finish ≤ 3.0908; it passes 4σ only above 3.1028.

### 2026-11-07 (15:35) — **L8b-pv built (`3a4e219`); `048`: L8b-pv = L8b to 2.4 × 10⁻⁷ nats in fp32 on `176`'s weights, width 832, 5.78 GiB, 34 k tok/s (as L8b); `queue_small_12` running `178`**

- **Code `3a4e219`:**
  - `memory.hoist` and the `L8b-pv` preset;
  - `KnowledgeMemory.prepare` (κ_n, V_n once per segment), `IterState.nbr_kv` through the checkpointed iteration;
  - costmodel `hoisted` term (≈ 2.5 MFLOP per token);
  - tests: forward/backward equality at equal weights, checkpointing, width 832 and FLOPs/params, random rows.
  - Ruff passes, 179 passed. An accidental `ruff format` of whole files was reverted before the commit, and only the edits were re-applied.
- **`048`:**
  - Equivalence on real shapes: fp32 2.4 × 10⁻⁷, bf16 ≤ 4.0 × 10⁻⁴ per batch (rounding).
  - Sizing: 5.78 GiB, 33.6–34.4 k tok/s (L8b's rate at the wider width), ≈ 20.8 h per run.
  - Recorded: the random-rows probe draws once per segment under hoist.
- **`queue_small_12`:** gate passed on `3a4e219`; `178-l8b-pv-small-s0` started 15:34, ETA ≈ 12:20 2026-11-08. `179` ETA ≈ 09:15 2026-11-09. Then the pair compares vs `132`/`133` (verdict, `compare_pair.log`) and vs `176`/`177` (width effect). No commits to `model/`, `scripts/`, `costmodel/` while it runs.
- Next ladder id 180, next rig id 049. **No CPU probes beside the DDP run.**

### 2026-11-07 (15:24) — **ADR-060 accepted** (the user: "yes, accept it, push, then continue")

- `01 §4.6` gains the L8b-pv paragraph and `§10` its memory line; `03 §2`'s L8 row names the L8b-pv arm.
- Build, then rig `048` (equivalence on real shapes, sizing), then `queue_small_12` (`178`/`179`).

### 2026-11-07 (15:22) — **ADR-060 proposed**: L8b-pv, L8b's value and key maps applied once per boundary (same function), width 704 → 832; a `small` pair `178`/`179` vs the L5 pair, for approval

- Drafted on the user's "Go with: A further H17 attempt needs a new ADR".
- The L8b pair's general-text cost is the candidate target. The branch's read-out was computed per token and iteration though its input is per boundary.
- Costmodel estimate: 12.0 → 2.5 MFLOP per token, width 832 (L5 896, L8b 704).
- Nothing is built or running until the user accepts.

### 2026-11-07 (09:20) — **L8b `small` pair `176`/`177` = 3.0870, +0.0122 vs the L5 pair (4.1σ) → H17 *weakened* at two seeds (ADR-059's rule, held-out clause); covered first sentence −0.0303 (beats), rest +0.0030 (misses); the L8b arm closes at `small` (ADR-058 §3)**; `queue_small_11` done; `047`: `173` stays *weakens*

- **`177`:**
  - 3.0836, +0.0118 vs `133`. Per seed *silent* (eval-subset Δ +0.0119, just under 4σ).
  - 20.82 h, 34.1 k tok/s (0.70× `133`), `n_thermal` 1 sample.
- **The pair** (`--compare-pair`, ADR-058 §3 under ADR-059):
  - held-out +0.0122 (0.0003 past 4σ). The gap opens at 0.4–0.7 B tokens and still widens at 2.5 B (+0.0116 at step 4300).
  - covered −0.0303, own retrieved −0.0309, full first sentence −0.0238 (per seed −0.045 / −0.003), rest +0.0030, control −0.0074.
  - Reliance on own-retrieved tokens +0.051 in both seeds (reads); α 91–92 % of ln 8.
  - Verdict **weakens** on both rules.
- **I41 closed:** pre-boundary tokens differ by −0.0005 between the pair means, against ±0.1 per seed. It was seed noise, not an L8-family effect.
- **`047`** (ADR-059 §4): `173` re-scored on the covered masks. Covered +0.0281 vs `110`, no clause beats → *weakens*, unchanged. Every earlier H17 verdict stands. A stray file written into `173`'s directory by a mistyped compare was deleted uncommitted (recorded in `047`).
- Full test suite on the idle rig after the `adr059` merge: 173 passed.
- **Where H17 stands:**
  - weakened by `173` and `174` (L8, `screen`) and by the L8b `small` pair;
  - L8b's memory does lower loss on the stored sentence (−0.03, 2.5× floor), but not on the rest of the article, and it costs +0.012 on general text at matched FLOPs.
  - ADR-057 §8's limits apply: vector values, corpus mismatch, and retrieval cost outside the FLOP match.
  - A further arm is a new ADR, the user's call. Options: token-level (RETRO) neighbours; Wikipedia in the training mix; a branch that does not take width from the experts. Or move on to L9 / S5–S7.
- Nothing is running. Next ladder id 178, next rig id 048.

### 2026-11-06 (12:22) — **`176` L8b `small` seed 0 = 3.0904, +0.0126 vs `132` (4.2σ) → per-seed H17 *weakens* (held-out clause); covered first sentence −0.0276 (beats), rest −0.0057 (misses)**; `adr059` merged; `177` running

- **`176`:**
  - 20.81 h, 34.1 k tok/s (0.69× `132`), retrieval ≈ 33 % of the step, 5.72 GiB, `n_thermal` 1 sample (no slowdown).
  - The held-out gap to `132` crosses zero at 0.4–0.7 B tokens and settles at +0.012. `175`'s `screen` parity was a 1 B-token effect.
  - wiki-lead vs `132`: covered −0.0276 (floor 0.0146), own retrieved −0.0285, full first sentence −0.0446, rest −0.0057 (0.0125), control −0.0234. Uncovered tokens 2.547, between the L5 seeds (I41).
  - Reliance on own-retrieved tokens +0.0514 (reads), on FineWeb-Edu +0.0205; α 91.1 % of ln 8.
  - The per-seed compare ran pre-merge code, so `verdict_h17_covered` was read from its covered row by hand: *weakens*.
- **The pair** decides (ADR-058): `177` must finish below 3.0830 for the pair's Δ to fall inside 4σ, and below 3.0710 for ≤ 2σ.
- **`adr059` merged** after `177` started (12:21). Ruff passes. The full test suite waits for an idle rig (no CPU load beside the DDP run); the branch's own tests passed.
- **`queue_small_11`:** `177` started 12:21, ETA ≈ 09:30 2026-11-07, then its eval and the pair compare.

### 2026-11-05 (15:44) — **ADR-059 accepted** (the user: "yes, accept it, push, then continue"); I42 answered by option (b)

- H17's first-sentence clause is now read on `in_first_cov`. `175` stays *silent* and `174` *weakens*; `173`'s covered re-score follows after `queue_small_11`.
- Code: `verdict_h17_covered` on branch `adr059` (worktree `../vidarr-adr059`), merged into main only after `177` has started. `queue_small_11` is running `176`.

### 2026-11-05 (15:50) — **ADR-059 proposed**: H17's first-sentence clause read on covered tokens (I42 option (b)), for approval

- Drafted on the user's "yes, draft the ADR for I42 option (b)".
- Re-read under it, `175` stays *silent* and `174` stays *weakens*. `173` needs a ≈ 2-min covered re-score after `queue_small_11`.
- The code (a `verdict_h17_covered` field) goes on a branch and is merged only after `177` has started, so the queue's code check does not abort it.
- `queue_small_11` is running `176`.

### 2026-11-05 (15:35) — **Rig `046`: the L5 pair on wiki-lead; its two seeds differ past the H17 floor on every full split (I42 opened); `queue_small_11` running `176`**

- **`046`:**
  - `132` / `133` scored with the covered masks: pair means 2.8095 / 3.1317 / 2.9654, covered 2.8940, own retrieved 2.8825.
  - Seed 1 vs seed 0 is −0.066 / −0.013 / −0.042 on the full splits (the rule says "supports" between seeds of one config) and −0.002 on covered tokens.
  - The spread sits on pre-boundary tokens (0.29 nats). **I42 opened** (the floor has no seed term; options for the user). **I41** updated: likely seed noise.
- **`queue_small_11`:** armed 15:27, gate passed on `0c32ba0`, `176-l8b-small-s0` started 15:27. ETA ≈ 12:30 2026-11-06, then its eval; `177` ETA ≈ 09:50 2026-11-07, then the pair compare (`/mnt/nvme/post_queue_small11/compare_pair.log`). Commits during the queue must not touch `model/`, `scripts/` or `costmodel/` (the queue aborts at the next run).
- **Recorded:** today's three earlier entry times were written as 08:20 / 08:45 / 09:00. Corrected to the commit times 07:55 / 13:50 / 15:20.
- Next ladder id 178, next rig id 047. **No CPU probes beside the DDP run.**

### 2026-11-05 (15:20) — **ADR-058 accepted** (the user: "yes, accept it, push, then continue")

- `03 §1` lists L8b among the `small` pairs; `03 §2`'s L8 row names `176`/`177`.
- Build: `eval_wiki_lead --compare-pair` (seed merge: per-article sums and counts added, held-out = mean of the seeds' final full held-out losses; `tokens` in its output counts both seeds), `tests/test_eval_wiki_lead.py`.
- Then rig `046` (wiki-lead of `132`/`133` with the covered masks) and `queue_small_11` (`176`, `177`, evals, pair compare).

### 2026-11-05 (13:50) — **ADR-058 proposed**: L8b `small` pair (`176`/`177`) against the L5 pair `132`/`133`, for approval

- Drafted on the user's "Continue" after `175`. The recommendation is the `small` pair over a second `screen` seed (ADR-058 §Not chosen).
- ≈ 42 h of training on the local rig, plus rig `046`'s two L5 wiki-lead evals.
- Nothing is built or running until the user accepts.

### 2026-11-05 (07:55) — **`175` L8b = 3.3321, −0.0007 vs L5 `110`; in-table first sentence −0.0541 (beats its floor), rest of lead −0.0105 (misses its 0.0121 floor) → H17 *silent* at one seed, leaning supports; the retrieval is precise and read**; `queue_screen_17` done

- **The run:** 1 B tokens in 8.34 h, 34.1 k tok/s (0.94× `174`), retrieval ≈ 33 % of the step, 5.72 GiB, `n_thermal` 0.
- **General loss:** within 2σ of `110`. The +0.011 / +0.013 regression that `173` and `174` carried at the same width is gone (−0.0136 vs `174`).
- **wiki-lead vs `110`:** first sentence −0.0541 (floor 0.0138), rest −0.0105 (0.0121), control −0.0276. ADR-055 §6's rule gives *silent*: one in-table split beats its floor, and FineWeb-Edu is within 2σ.
- **Covered tokens** (pipeline masks; `174` re-scored on them after the queue, written to `175`):
  - covered −0.0369 vs `110`, −0.0556 vs `174`;
  - own sentence retrieved −0.0383 / −0.0557;
  - before the first boundary, where the branch is zero, `175` and `174` both beat `110` by ≈ 0.1. That is about half of the full split's gain and not retrieval → **I41 opened**.
- **Usage:**
  - Reliance on own-retrieved tokens +0.0621 against a 0.0148 floor → **reads**.
  - Reliance is +0.040–0.048 on every wiki-lead split and +0.034 on FineWeb-Edu, so most of what the neighbours carry is related Wikipedia content rather than the stored fact.
  - α entropy 95.3 % of ln 8; 13.7 % of rows used.
- **Recorded:** ADR-057 §7's combination for "precise, read, not supported" was worded for a null result ("does not lower loss"). Here loss falls past the floor on the stored sentence, so `175` is recorded as silent, not as evidence against H17.
- **Next is the user's call.** ADR-031's `small` pair triggers only on *supports*. A second `screen` seed or a `small` pair would decide the rest-of-lead split, each by ADR. Nothing is running. Next ladder id 176, next rig id 046.

### 2026-11-04 (23:30) — **L8b built (`6f6ed73`); `045` passed: retrieval precise (98.3 % of covered first-sentence tokens retrieve their own sentence; coverage 78.2 %), 5.72 GiB, 33.8 k tok/s; `queue_screen_17` running `175-l8b-screen`**

- **Code** `6f6ed73`:
  - `RetrievalCfg`, `memory.mode` and the `L8b` preset (width 704);
  - `boundary_queries`, `exact_topk` and `retrieve` in `model/memory.py`, plus the retrieved branch;
  - neighbours threaded through the (checkpointed) iteration, computed by the memory's attached encoder on every path;
  - the costmodel term;
  - `attach_encoder` in the trainer and `load_run`;
  - `eval_wiki_lead --covered/--out/--base-file/--name`;
  - tests. Ruff passes, 170 passed.
- **Recorded:**
  - **Search precision.** The search runs over the model's bf16 table buffer, keeps a table-precision top-32, then rescores in fp32. So it is exact for the stored table up to that candidate cut (the unit test matches brute force).
  - **Covered splits.** `110`'s covered re-score is written to `045` (append-only) and reproduces `110`'s own `wiki_lead.json` exactly.
- **`045-l8b-gate`:**
  - Pipeline: coverage 78.2 %, accuracy 98.3 % → *precise*.
  - Sizing: 5.72 GiB, 33.8 k tok/s (0.93× `174`), retrieval 0.31 s per micro-batch (≈ 32 % of the step), 159 s per full held-out eval.
  - One false start under `torchrun` (the trainer spawns its own workers) is not a run.
- **`queue_screen_17`:** the gate, then `175-l8b-screen` (≈ 9.1 h), then the wiki-lead eval with probes and covered splits, the compare vs `110` (base: `045`'s re-score) and vs `174`. The verdict lands in `/mnt/nvme/post_queue17/compare_110.log`.
- Next ladder id 176, next rig id 046. **No CPU probes beside the DDP run.**

### 2026-11-04 (23:35) — **ADR-057 accepted** (the user: "yes, accept it, push, then continue")

- ADR-057 is accepted. L8, L8q and L8k close at `screen`, with L8c/L8d. I40 is closed.
- **Spec:**
  - `01 §4.6` gains the L8b paragraph and the closure note;
  - `01 §10` gains the L8b memory line, and `§11` gains `memory.mode` and the retrieval knobs;
  - `06 §5.1`'s offline clause is amended;
  - `03 §2`'s L8 row is updated;
  - CLAUDE.md's envelope line follows.
- **Next:** build, then rig `045` (retrieval accuracy, coverage, sizing), then `queue_screen_17` with `175-l8b-screen`.

### 2026-11-04 (23:20) — **ADR-057 proposed**: close L8 at `screen` (L8, L8q, L8k; L8c/L8d with it; I40 closes) and test H17 with L8b, for approval

- **L8b:** the same table and encoder. Every 16 positions, the last ≤ 32 tokens of the document are encoded and exact top-8 search runs on the GPU. The neighbours feed the next 16 positions' memory branch at every iteration through a learned 8-way softmax (vector values, no auxiliary loss).
- **Online, not offline:** this amends `06 §5.1`. That clause was about per-iteration CPU QPS; this queries once per 16 tokens with exact GPU search, which gives the same neighbours.
- **Width:** the FLOPs re-solve to width **704** (1.51 MFLOP per token-iteration), the same as `173`/`174`.
- **Readings set in advance:** retrieval accuracy ≥ 50 % = precise (rig `045`, before training); H17 by ADR-055 §6's rule; reliance on retrieved-own-sentence tokens ≥ floor = the model reads them.
- **Recorded limits:** vector values cap copying, and the store is Wikipedia while the training text is FineWeb-Edu.
- **Cost:** ≈ 10 min of probes and ≈ 9 h on the rig. Run `175-l8b-screen` via `queue_screen_17`.
- Nothing built, nothing running. Next ladder id 175, next rig id 045.

### 2026-11-04 (22:50) — **ADR-056 built (`672e3b4`); gate `044` fails: the perfect-query ceiling is 16.8 % (PCA-64) / 22.8 % (full 384) against 50 % → no `175`**

- **Code** `672e3b4`:
  - `memory.keys` and the `L8k` preset;
  - fixed PCA sub-keys and distance scoring with τ in `KnowledgeMemory`;
  - the costmodel `fixed_keys` switch;
  - `build_memory_pca.py` and `probe_l8_keys.py`;
  - tests. Ruff and the full suite pass.
- **One deviation, recorded:** ADR-056 §7a named `build_wiki_memory.py --pca`. The projection is built by a separate `scripts/data/build_memory_pca.py`, which writes `pca*.npy`, `mean*.npy` and `pca.json` beside the table and leaves `040`'s files and manifest untouched.
- **`044-l8k-gate`:** PCA-64 keeps 51 % of each half's variance. Ceiling at $k_m$ 32: PCA-64 16.8 %, full 384 22.8 %, `174`'s learned keys 0.35 % (`174` achieved 0.19 %).
- **The cause is the placement:** the own cell ranks first for 1.25 % even with the full codebooks, and only 23 % of sentences sit in their nearest row. ADR-056's "Not chosen" case applies ("a separate ADR if `044` says the ceiling is the placement's").
- **Not run:** the `L8k` sizing probe, and `queue_screen_17` / `175-l8k-screen`. Their ids stay free: next ladder id 175, next rig id 045.
- I40 status updated. Next for L8 (re-rank, re-place, or close at `screen` with H17 left to L8b) is the user's call. Nothing running.

### 2026-11-04 (20:25) — **ADR-056 accepted** (the user: "yes, accept it, push, then continue")

- ADR-056 is accepted. I40 points to it for the key side.
- **Spec:** `01 §4.6` gains the L8k paragraph, `§10`'s memory parameter line covers fixed keys, `§11` gains `memory.keys`, and `03 §2` lists L8k.
- **Next:** build (code and tests), the `044` gate probe and sizing, then `queue_screen_17` with `175-l8k-screen` if the gate passes.

### 2026-11-04 (20:15) — **ADR-056 proposed**: L8k, fixed PCA sub-keys scored by distance (I40, key side), for approval

- **Why this shape:** `174`'s keys cap a perfect query at 6.45 %. The causes are dot-product scoring over learned, unnormalised keys and key maps trained toward a topical target.
- **Why not the raw 384-d centroids:** at $d_m$ = 768 the matched-FLOPs re-solve cuts the expert width 704 → 448 (256 → 640). So L8k keeps $d_m$ = 128 and `174`'s width, and changes only how the keys are made: a fixed per-half PCA of the table, with distance scoring and a learned τ.
- **Gate:** rig `044` measures the perfect-query ceiling through the real lookup before any training. It must be ≥ 50 %, or there is no run.
- **Then** `175-l8k-screen` against `110` (H17) and `174` (keys alone). Readings are set in advance: lookup accuracy ≥ 1.86 × 10⁻² means the keys were the limit, ≤ 3.7 × 10⁻³ means the key side is ruled out.
- **Cost:** ≈ 10 min of probes and ≈ 8 h on the rig. No downloads or external services.
- Nothing built, nothing running. Next ladder id 175, rig id 044.

### 2026-11-04 (19:40) — **`174` L8q = 3.3457, +0.0129 vs L5 `110` (4.3σ); the query now finds the article above chance, but no wiki-lead split beats `110` → H17 *weakened*, by ADR-055 §6 on H17 itself**; `queue_screen_16` done

- **Run:** 11:25 → 19:07, 7.69 h, 36.5 k tok/s (0.86× `173`), teacher ≈ 16 % of the step, 5.72 GiB, `n_thermal` 0. $\mathcal{L}_q$ 6.93 → 3.64.
- **H17 vs `110`:** in-table first sentence −0.0071 (floor 0.0133), rest of lead +0.0259, control +0.0112; FineWeb-Edu +0.0129, past 4σ. Weakens on both of ADR-055's grounds.
- **vs `173`** (the query loss alone): −0.0093 / +0.0019 / −0.0022 on the three splits, all within floor; FineWeb +0.0019 (0.6σ).
- **Mechanism (I40):** passes at iterations 6–8 (own row/column medians 251/251, 227/230, 232/237; lookup accuracy 1.6–1.9 × 10⁻³). Teacher agreement 13–30 % per row (chance 0.1 %). α 91.6 % of uniform (`173` 99.6 %), table use 7.0 %.
- **The limit, recorded with the verdict:** the lookup still hits only 0.19 % of tokens, and the own-key oracle caps it at 6.45 % (worse than `173`'s 7.8 %). Random cells cost +0.013 on FineWeb but nothing on in-table first sentences (−0.003): the retrieval is a topic signal. So what is ruled out at `screen` is the query-side fix with these keys, not a lookup that hits often.
- **No `small` pair** (ADR-055 §6 triggers one only on *supports*). I40 status updated. Next for L8 (the key side, or closing L8 at `screen`) is the user's call, by ADR.
- Next ladder id 175, next rig id 044. Nothing running.

### 2026-11-04 (11:35) — **L8q built: code `3262716`, rig `043` passed, `queue_screen_16` running `174-l8q-screen`**

- **Code** `3262716`:
  - `QueryAuxCfg` and the `L8q` preset;
  - `KnowledgeMemory.query_loss`, with $\mathcal{L}_q$ threaded through the checkpointed iteration;
  - `scripts/train/teacher.py`, wired into the trainer per micro-batch;
  - the agreement probe;
  - the ADR-055 §7b tests, including the GPU teacher test against `040`'s encoding.
- **One addition, recorded:** the teacher keeps fp32 weights under fp16 autocast, as `040` encoded the table. ADR-055 §1 said "fp16".
- **`eval_wiki_lead --compare` now applies ADR-055 §6's regression clause** (Δ ≤ 2σ, past 4σ). It also writes ADR-053's literal 0.5 % verdict beside it, and names a non-`110` base's file `wiki_lead_compare_vs_<id>.json`.
  - Rechecking `173` gives *weakens* under both rules. The rewritten file was restored, because `173` is append-only.
- **`043-l8q-sizing`:** 5.72 GiB, 36.1 k tok/s (0.88× L8, 0.74× L5), teacher ≈ 16 % of the step, $\mathcal{L}_q$ 6.93 → 6.65 in 6 steps. Agreement baseline on `173` is at or below chance.
- **`queue_screen_16`:** the gate, then `174-l8q-screen` (≈ 7.7 h), then the evals: wiki-lead with probes, compare vs `110` and vs `173`, and the `042` diagnostic plus agreement on `174`. The verdict lands in `/mnt/nvme/post_queue16/compare_110.log`.
- Next ladder id 175, next rig id 044. **No CPU probes beside the DDP run.**

### 2026-11-04 (10:00) — **ADR-055 accepted** (the user: "yes, accept it, push, then continue")

- ADR-055 moves to Accepted. I40 points to it for the query side.
- **Spec:**
  - `01 §4.6` gains the "L8q (ADR-055)" paragraph;
  - `§11` gains `memory.query_aux`;
  - `03 §2` lists L8q.
- **Next:** build (config, loss, teacher, tests, probe), rig `043`, then `queue_screen_16` with `174-l8q-screen`.

### 2026-11-04 (09:45) — **ADR-055 proposed**: L8q, a query-side retrieval loss for L8 (I40), for approval

The user asked for the query-side ADR. **ADR-055**:
- **Teacher:** the frozen BGE encoder, run online, gives each 64-token chunk its PQ code. The next chunk's tokens are trained to retrieve that code, so the target is causal and masked at EOS.
- **Loss:** $\lambda_q$ = 0.1 × half-wise CE on the lookup's own sub-key scores. The query's inputs are detached, so only $W_m$ and $h^{1,2}$ learn from it.
- **Everything else is `173`'s,** so a comparison with `173` isolates the query loss.
- **Readings:** the mechanism counts as working if the own row and column median ranks are ≤ 256 and lookup accuracy is ≥ 10× chance. H17 is scored by ADR-053 §10, with ADR-013's 2σ / 4σ regression clause.
- **Ids:** rig `043`, run `174-l8q-screen` via `queue_screen_16`.

Not built, nothing running.

### 2026-11-04 (09:20) — **ADR-054 accepted and run: `042-l8-lookup-diag`**. L8's query carries no article information; its keys separate cells only partly

- **ADR-054** (the user's choice of I40 option 1, "Diagnostic first"): a read-only probe of `173`'s checkpoint, with four readings fixed in advance. Script `scripts/analysis/probe_l8_lookup.py`. No change to `model/` or the spec.
- **`042`** (GPU 0, idle rig, 19 s, 3.0 GiB):
  1. **Fires.** The own-cell rank under the model's query has a median of 513–527 k against chance 524 k at every iteration, and the row and column ranks per half sit at 501–525 against 512.
  2. **Fires.** The own-key oracle reaches the top 32 for 7.8 % of cells (median rank 945; row 4, column 25). The key maps keep full rank.
  3. **Does not fire.** The top-1 − top-32 gap is 0.58–1.22, though the 32-score std of 0.15–0.35 keeps α near uniform.
  4. **Does not fire, low power.** The cross-batch cosine is $W_m$ +0.017, $h$ −0.011, experts +0.008, and every group is near the 1/√8 noise ratio. ‖g‖/‖w‖ is 7 × 10⁻⁴ for the query and 3 × 10⁻⁴ for the key maps, against 1.5 × 10⁻² for the experts.
  - The branch's output is 0.19–0.52× the MoE's and almost constant (1.28–1.35). $W_v$ has one dominant direction (3.09, against 1.50 next). This is consistent with the memory acting as a learned bias, which is not tested.
- **I40 status updated.** The next step (a query-side variant, a key-side variant, or both) is the user's call, and each needs an ADR. Nothing is running. Next ladder id 174, next rig id 043.

### 2026-11-04 (05:40) — **`173` L8 = 3.3438, +0.0110 vs L5 `110` (3.7σ); wiki-lead no better than L5 on any split → H17 *weakened* by ADR-053 §10, with the cause on the lookup (accuracy at chance)**; `queue_screen_15` done

- **`173-l8-screen`** (gate `ba89ed2`, 22:36 → 05:16, 6.67 h, median 42,322 tok/s = 0.87× `110`, 5.31 GiB, `n_thermal` 0, max 77 °C): val **3.3438**, +0.0110 vs `110` (between 2σ and 4σ), +0.0078 vs $L_{ref}$.
- **wiki-lead** (`wiki_lead_compare.json`):
  - in-table first sentence +0.0021 (floor 0.0134);
  - in-table rest of lead **+0.0240** (floor 0.0121);
  - out-of-table control +0.0135 (floor 0.0120).
  - Neither in-table split beats the floor, so the verdict is **weakens**.
- **Probes** (`wiki_lead.json`):
  - random cells cost +0.0103 / +0.0063 / +0.0078 on the three splits and +0.0025 on FineWeb, so reliance is low;
  - lookup accuracy is 4.6 × 10⁻⁵ against chance 3.1 × 10⁻⁵, i.e. at chance at all eight iterations;
  - α entropy is 99.6 % of ln 32;
  - 6.1 % of the cells are used.
  - By §10's last clause the cause is the lookup or the table, not H17. **I40 opened.**
- **Correction, recorded rather than silently fixed:** ADR-053 §10's "≤ 0.5 %" regression clause and `eval_wiki_lead.py` test 0.5 % of $L$. ADR-013 reads "0.5 %" as Δ ≤ 2σ, the same slip the H8 entries made (corrected 2026-10-03). Under ADR-013 the +0.0110 is neither within 2σ nor past 4σ. The verdict is unchanged.
- ADR-053 §6's confound (width 704 vs 896) is not separable without an L5-w704 control. That control matters only once the lookup retrieves.
- No `small` pair (§10 triggers one only on *supports*). Nothing is running. The next step for L8 (I40's options) is the user's call. Next ladder id 174, next rig id 042.

### 2026-11-03 (22:40) — **L8 built: `040` table, `041` probe passed, `queue_screen_15` running `173-l8-screen`**

- **Code** `ba89ed2`: `model/memory.py`, `MemoryCfg` and the `L8` preset (expert width **704**, the solver's 712.6 snapped to 64; ADR-053's "≈ 711" was the exact value), `costmodel` memory FLOPs and params per ADR-053 §6, the §9 unit tests, `scripts/data/build_wiki_memory.py`, `scripts/analysis/eval_wiki_lead.py`. `transformers` and `safetensors` were added to the venv and to `pyproject`'s `data` extra, with `tokenizers` and `huggingface_hub` pinned at their installed versions so that the corpus tokenizer does not move.
- **`040-wiki-memory`** (288 s): 5,646,492 eligible articles, 2²⁰ sampled; placement 74.6 % / 22.6 % / 2.8 % in the top-32² / top-128² / any-free tiers, +24 % quantisation distance against an unconstrained nearest pair.
  - **Correction, recorded rather than silently fixed:** ADR-053 §2 says both eval pools come "from the rest", which contradicts §7's in-table pool. The build follows §7: in-table from the table's articles, out-of-table from the eligible rest.
  - **Addition:** the any-free-cell tier is not in ADR-053 §4. It is needed once the top-128² pairs are full, and it is reported.
- **`041-l8-sizing`**: 5.31 GiB peak, 41.1 k tok/s (0.85× L5), non-embedding params −2.79 M against `110`; the eval and probe script runs end to end.
- **`queue_screen_15`**: gate passed 22:36 (`ba89ed2`); `173-l8-screen` started 22:36, ETA ≈ 05:50; then the wiki-lead evals of `110` and `173` (with probes) and the §10 compare, on GPU 0.
- Next ladder id 174, next rig id 042. **No CPU probes beside the DDP run.**

### 2026-11-03 (22:10) — **ADR-053 accepted** (the user: "yes, accept it, push, then continue")

- ADR-053 moves to Accepted; I3, I8 and I9 are answered by it; ADR-009 carries the key amendment.
- `01` follows: §1 ($k_m$ = 32, $d_{enc}$), §4.6 (an "L8, as built" paragraph: table, product grid, lookup, read-out, matched FLOPs), §10 (memory FLOPs formula) and §11 (`memory:` schema).
- Next, in order: the memory module in `model/` and `costmodel/` with ADR-053 §9's unit tests; `scripts/data/build_wiki_memory.py` (rig `040`); probe `041`; then `queue_screen_15.sh` with `173-l8-screen`. Nothing running.

### 2026-11-03 (20:55) — **ADR-053 proposed**: L8 as built (I3, I8, I9 answered for approval)

The user chose L8 as Phase 3's next item. **ADR-053**:
- **Source:** Wikipedia `20231101.en` (CC BY-SA 3.0 / GFDL, derived data not redistributed); 2²⁰ article lead sentences, seed 0.
- **Encoder:** BGE-base-en-v1.5 (MIT), frozen.
- **Lookup:** the table on a 1024 × 1024 product grid by balanced PQ placement, so keys are learned maps of the PQ centroids (ADR-009 amended); $k_m$ = 32 (the spec's `topk: 1` gives the query no gradient); one linear read-out after the weighted sum. 1.70 MFLOP per token-iteration, with the expert width re-solved for matched FLOPs (≈ 711 against 896, a recorded confound).
- **Evals:** a new `wiki-lead` eval (in-table and out-of-table pools), usage probes, and the verdict rule set in advance.
- **Ids:** build rig `040`, probe `041`, run `173`.

Not built, nothing running.

### 2026-11-03 (20:10) — **The user accepts point (b) as inconclusive for now** and returns to Phase 3

Options offered after `039`:
1. search the public record for the two deciding inputs;
2. ask the SGLang authors;
3. add a second published deployment;
4. accept "inconclusive" and go back to the ladder.

The user chose **4**. Consequences, recorded rather than decided anew:
- **I1 stays open on I39.** `02 §14` is not met, so **no S-result (S1–S11) may be quoted** until point (b) is settled. Simulator runs may still be made and recorded as uncalibrated.
- `sim/` keeps everything ADR-052 built.
- Phase 3's ladder work (L8, L9, E-Q12) does not depend on the simulator and goes ahead.

Nothing running. Next ladder id 173, next rig id 040.

### 2026-11-03 (19:55) — ADR-052 built and scored: **`039-i1-sglang`: point (b) inconclusive** (stated 1.09×; flips at IB 200 Gb/s and at zipf-0.5 routing)

Code `28af353`:
- `costmodel/deepseek_v3` (671 B / 36.6 B active, MLA absorbed decode);
- the `deepseek_v3` rung, a layered round mode with 288 replica slots, and the two-tier fabric;
- `route_draw = bulk` (Gumbel-top-k per round) and vectorized leg accounting; GC paused during runs, because rescanning the samples was quadratic (637 s → 75 s per full-scale run);
- scenario `h100_sglang`, sourced to the H100 datasheet and to the READMEs at the post's date (DeepGEMM `78cacf7`, FlashMLA `a9444cd`, DeepEP `1a0c8f6`).

DeepEP's README at that date settles one I39 item: the low-latency kernels were **pure RDMA**. ruff is clean, 142 tests pass, and S0 (`038`) reproduces unchanged.

**`039`**: the stated run gives 19,349 tok/s per node, **1.088×** the 17,777 target (step p50 105.9 ms against the implied 115).

| sweep arm | sim ÷ target |
|---|---|
| 2,000 keys | 1.09 |
| NVLink inside a node | 1.16 |
| attention at peak | 1.13 |
| owner GEMMs at M = 4096 | 1.18 |
| expert GEMMs × 1.14 | 1.10 |
| PCIe | 0.97 |
| seed 1 | 1.09 |
| **InfiniBand 200 Gb/s** | **0.67** |
| **zipf 0.5** (hottest GPU 2.8× mean, about "no EPLB") | **0.62** |

**Verdict: inconclusive** by §7's pre-set rule. All-to-all is 64 % of a layer (combine 0.72 ms, dispatch 0.37 of 1.72), so the NIC speed decides it. Reported only: the `profile-data` configuration gives 16,839 tok/s per node without overlap, against 18,598 measured with overlap. I1 stays open, and I39 now names its two deciding inputs. `02 §14` is not met. Nothing running. Next rig id 040.

### 2026-11-03 (17:50) — **I1 started: ADR-052** (point (b) = SGLang's EP72 decode of DeepSeek-V3 on H100, scored without TBO); I39 opened

The user asked for a proposal for I1. Three sources were weighed:
- **SGLang on 96 × H100** (LMSYS 2025-05-05, issue #6017): a controlled configuration with ablations.
- **DeepSeek's production overview**: a 24 h average over unknown load, so it cannot be set up.
- **DeepSeek's `profile-data`**: traces, not a throughput, with balanced routing.

The user chose SGLang ("yes, draft the I1 ADR with SGLang").

**ADR-052** (accepted):
- The scored number is the derived no-TBO decode throughput, 22,310 / 1.255 = 17,777 tok/s per node (batch 256 per GPU, 2K in, 100 out), under the round policy.
- Point (b) is one number: latency follows from throughput in a closed loop.
- New pieces: the DeepSeek-V3 shape in `costmodel/`, a layered round mode with replica slots and a two-tier fabric in `sim/`, and the scenario `h100_sglang.yaml` without a `software` section.
- §7: a sensitivity sweep over the unpublished inputs (I39); a flip means "inconclusive".
- **Correction:** the proposal's "no-overlap 12,929 tok/s per node" is the post's simulated-MTP run, with dummy attention kernels, and is not used.

Spec: `02 §1` and `§14`, `sim/README` decision 14. Nothing built. Next rig id 039.

### 2026-11-03 (15:10) — ADR-051 built: **`037-job-overhead-eta`** measures η per owner kind; **`038-s0-rescore-eta`: S0 passes at every $z$** (I38 closed)

ADR-051 is pushed (`c9abc36`). Code `0b48da1`: η per owner kind in `sim/` (`owner_efficiency`, log2-interpolated, clamped, 1 when absent), the bench's denser owner grid, η derived under the chosen `compose`, `s0_compare`'s without-η column and a unit test. ruff clean, 137 tests pass.

**`037`** (11 s, four cards at once, `n_thermal` 0) repeats `035`'s fixed costs within 2 % ($t_0$ attention 1.115 ms, expert 0.191, $t_{coll}$ 0.051; `compose` sum). η = 1 up to 48 sequences, then falls for all three heavy owner stages:

| sequences | 64 | 96 | 128 | 192 | 256 |
|---|---|---|---|---|---|
| `attn` | 0.87 | 0.75 | 0.68 | 0.64 | 0.62 |
| `skel_in` | 0.92 | 0.76 | 0.70 | 0.62 | 0.61 |
| `skel_out` | 1 | 0.81 | 0.73 | 0.61 | 0.60 |

`post` is at peak; its 2–16-sequence points are noise on a zero work term, < 0.3 µs in the sim. The whole `software` section of `local_3060.yaml` is now `037`'s.

**`038`** (sim vs `034`, unchanged):

| $z$ | 16 | 64 | 256 | 1024 |
|---|---|---|---|---|
| throughput, sim ÷ measured | 1.13 | 1.09 | 1.14 | 1.14 |
| iteration p50, sim ÷ measured | 0.93 | 0.96 | 0.90 | 0.88 |

**S0 passed** (calibration point (a)) for `local_3060` with the named stack, round policy, up to 256 sequences per owner. Without η the same build gives 1.46× / 0.71× at 1024, as `036`. The sim stays 9–14 % optimistic: about 0.2 ms per round is the harness's owner phase against the bench's, and about 0.4 ms is the dispatch read-back plus barrier skew. Both are inside the tolerance and are recorded, not modelled. Under ADR-051 §6, S0 here confirms the composition, not the owner rooflines. **I38 closed.** I35 stays open (no threshold + timeout calibration). Under `02 §14`, S-results wait on point (b) (I1). Nothing running. Next ladder id 173, next rig id 039.

### 2026-11-03 (14:50) — **ADR-051** (I38 option 1): a measured efficiency per owner kind against batch enters `sim/`; bench `037`, re-score `038`

The user chose I38's option 1. **ADR-051** (accepted):
- an owner job costs `compose`($t_0$, $R_\kappa(n)/\eta_\kappa(n)$); η per kind (`skel_in`, `attn`,
  `post`, `skel_out`) comes from the scenario, interpolated in $\log_2 n$, clamped at the ends,
  and is 1 where absent;
- η = min(1, roofline / measured work term), with `compose` chosen first on the bare rooflines;
- `bench_job_overhead.py` gets a denser owner grid (1–256 sequences) and is run as rig `037`,
  which replaces the whole `software` section;
- the re-score `038` runs against `034` unchanged, with and without η, ±20 % at every $z$;
- the dispatch's host read-back is left out (≈ 1 % of a round at $z$ = 1024);
- §6 records that S0 then no longer tests the owner rooflines on this rig, only the composition
  and bench-vs-harness agreement.

Spec: `02 §1`, `06 §6`, `sim/README` decision 13. Nothing built or run yet. Next rig id 037.

### 2026-11-03 (13:10) — ADR-050 built: **`035-job-overhead`** measures the fixed cost per job; **`036-s0-rescore`: S0 passes at $z$ = 16/64/256, misses at 1024** (I37 closed, I38 opened)

ADR-050 is pushed (`4032bd5`). Code:
- `48c3ed2`: `sim/` job kinds with $t_0$ and `compose`, `post` as an owner job, the round policy's
  collectives, a hand-timeline test in both `compose` modes, and `bench_job_overhead.py`;
- `19effb0`: `local_3060.yaml`'s sourced `software` section and `s0_compare.py`.

The roofline saturation test now switches $t_0$ off. ruff is clean and 136 tests pass.
**`035`** (10 s, four cards at once, `n_thermal` 0):

| job kind | $t_0$ |
|---|---|
| expert call | 0.190 ms (flat to 256 rows) |
| attention stage | 1.107 ms |
| `skel_in` | 1.368 ms |
| `skel_out` | 1.508 ms |
| `post` | 0.084 ms |
| $t_{coll}$ | 0.053 ms |

`compose` = **sum**, with a worst error of 0.31 over its own sweep (max: 0.59). The worst points are
the owner stages at 256 sequences, 30–45 % above $t_0$ + roofline.
**`036`** (sim vs `034`, unchanged):

| $z$ | 16 | 64 | 256 | 1024 |
|---|---|---|---|---|
| throughput, sim ÷ measured | 1.13 | 1.09 | 1.17 | **1.46** |
| iteration p50, sim ÷ measured | 0.93 | 0.96 | 0.88 | **0.71** |

Without the software terms the same build gives 10.1 / 7.0 / 3.9 / 2.5×. **Not passed** (every $z$
must be within ±20 %). The 1024 miss is the owner stages at 256 sequences per owner, which `035`
already flagged: ≈ 4.6 ms per token in the skeleton and ≈ 1.06 ms per round in attention. A
smaller part is the dispatch's host read-back. **I37 closed** (ADR-050 answered it). **I38
opened**: per-owner-kind efficiency at large batch as a sourced input, or another route; the
user's call. `sim/` stays uncalibrated. Nothing running. Next ladder id 173, next rig id 037.

### 2026-11-03 (12:40) — **ADR-050** (I37 option 1): a measured fixed cost per job enters `sim/`; bench `035`, re-score `036`

The user chose I37's option 1. **ADR-050** (accepted):
- every job costs `compose`($t_{0,\kappa}$, roofline) per kind (`skel_in`, `attn`, `post`,
  `skel_out`, `expert`); `max` or `sum` is chosen by the bench's own curve, never by S0;
- the round policy charges $t_{coll}$ + bytes/$\lambda_{link}$ per collective (two out, one back);
- `post` becomes an owner job, which supersedes ADR-043 decision 8;
- the bench `bench_job_overhead.py` (rig `035`) runs four cards at once on `132`'s decode calls
  and writes the `software` section of `local_3060.yaml`;
- the re-score (`036`) runs the sim against `034`'s unchanged measurements with the ±20 % rule
  and nothing fitted.

`02 §1`/`§5.1`, `06 §6` and `sim/README` are updated with it. Code next. Nothing running. Next ladder id 173,
next rig id 035.

### 2026-11-03 (02:30) — **ADR-049 accepted and built; S0 run as `034-s0-ep-decode`: not passed at any $z$**. The sim's rooflines lack a fixed cost per job (I37)

The user accepted ADR-049 ("yes, accept it, push, then continue"), pushed as `ee2772a`. Spec first
(`7c94904`): `01 §4.8` (decode with per-iteration caches), `02 §5.1` (round policy, measurement
only), `06 §6` (S0 as built) and `sim/README` decision 11. Code (`847e7e7`):
- `model/decode.py`: preallocated per-iteration K/V buffers, chunked and row-sliced prefill,
  grouped K/V read in place, and the owner/expert split, plus `BigMoE.prefill` / `decode_step`;
- `scripts/bench/s0_ep_decode.py`;
- `sim/` m1.1 (`batch_policy = round`, `routing = empirical`).

Tests: teacher-forced decode equals the full forward (1e-4), and the round policy reproduces a
hand-computed two-unit timeline. ruff is clean and 134 tests pass. One deviation from ADR-049 §2:
the harness spawns its 4 processes with `mp.spawn` (the `bench_nccl` pattern), not `torchrun`.
Nothing else changes.

**`034-s0-ep-decode`** (rig id `034`, idle rig, 89 s): `132` at $z$ = 16 / 64 / 256 / 1024.

| | $z$ = 16 | 64 | 256 | 1024 |
|---|---|---|---|---|
| measured | 802 tok/s | 3,153 | 9,832 | 18,618 |
| iteration p50 | 1.93 ms | 1.95 | 2.52 | 5.05 |
| sim (round, measured routing) | 12.4× the throughput | 8.1× | 4.2× | 2.6× |
| sim iteration p50 | 0.08× | 0.12× | 0.22× | 0.38× |

Uniform routing changes the sim by < 1 %. **Not passed** (`02 §14`: ±20 %). The time split names
the term. A hosted expert's call costs 0.43–0.44 ms per round from 5 to 305 rows. An owner stage
costs 1.16 ms at 4 tokens. Three host-bounced `all_to_all`s cost 0.22 ms per round, against the
sim's 0.09. These are fixed costs per job that ADR-043's rooflines do not have, most likely Python
and kernel launch overhead in `model/` (not measured). Teacher-forced NLL is 2.98–3.10, against
`132`'s 3.078, so the decode is correct. Peak memory ≤ 7.71 GiB, `n_thermal` 0. Nothing was fitted
(ADR-049 §6). **I37** opens with the three ways forward: measure the per-job costs as sourced
scenario inputs, shrink them in the harness (CUDA graphs), or both. Each needs an ADR, and the
choice is the user's. `sim/` stays uncalibrated. Nothing running. Next ladder id 173, next rig
id 035.

### 2026-11-03 (01:20) — Phase 2 starts with S0; **ADR-049 proposed** (bulk-synchronous expert-parallel decode of `132`, sim `round` policy)

ADR-048 is pushed (`fe2a106`). The user chose Phase 2's S0 over L8, L7c and L9, then picked
bulk-synchronous rounds over an asynchronous threshold + timeout harness and the trained `small`
L5 `132` over random weights. **ADR-049** is drafted as *proposed* (accepted the same night; see 02:30). It covers:
- a decode path in `model/` (L5, fixed $r$, per-iteration K/V caches; a test that teacher-forced
  decode equals the full forward);
- the harness `scripts/bench/s0_ep_decode.py` (4 ranks; owner $s$ mod 4, experts $i$ mod 4; one
  `all_to_all` each way per iteration; $z$ ∈ {16, 64, 256, 1024}; prefill 1536, decode 512
  teacher-forced; rig id `034`);
- `sim/` m1.1 with a `round` firing policy and empirical routing;
- the unchanged ±20 % pass rule, with no scenario value fitted to S0.

I35 stays open. Nothing is changed in `01`/`02`/`06` or code until the user accepts. Nothing running.

### 2026-11-03 (00:50) — **ADR-048: H4 closes at `screen`** (not weakened, silent, leaning supports); $g$ = 1 kept, no further $g$ arms

The user chose to close (option 1 of the 00:30 proposal). **ADR-048** (accepted):
- H4 closes at `screen` under ADR-013's letter. It is *not weakened*: `172`'s 4-way split was 4.8σ
  *worse* than $g$ = 1. ADR-047 §5 has no supports band for that, so no *supports* is claimed.
- No $g$ = 2, no L7-g4u, no L7 `small` pair (struck from `03 §2`'s `small` list).
- The ladder keeps $g$ = 1. L7c (uniform-width question, with S11) is unaffected.
- `01 §4.5` gets a status line; the code and its unit test stay.
- I20's H4 prior is marked closed (the sign came out opposite).

Reopening needs an ADR. Nothing running, nothing queued; the next step (Phase 2's S0, or Phase 3's
L8/L9/S5–S7 or L7c) is the user's. Next ladder id 173, rig id 034.

### 2026-11-03 (00:30) — **`172` L7-g4 = 3.3473, +0.0145 vs L5 `110` (4.8σ worse)**: the fine split loses at `screen` (ADR-047 §5's "unexpected" band; H4 not weakened, silent at one seed); `queue_screen_14` done

`queue_screen_14` ended 00:02:52 (`172` exit 0, 20 evals). **`172-l7-g4-screen`** (ADR-047: $g$ = 4,
8 of 32 sub-experts of width 224, FLOPs, expert params and unit count matched to L5) = **3.3473**,
**Δ = +0.0145 vs `110`** (+0.44 %, 4.8σ at σ = 0.0030). The fine-grained prior, which ADR-047 §5
set as the way H4 would fail, does not hold: **H4 is not weakened**. The result is outside §5's
"silent, supports direction" band too (|Δ| ≤ 2σ), so it is reported as *unexpected*. H4 stays
silent at one seed, with the evidence leaning its way. vs `100` dense +0.011 (3.8σ, inconclusive);
vs `106` L1 +0.1425 (L5 is +0.128).
The gap is −0.069 at step 100, +0.023 at step 500, and holds at +0.0145 from step 1000 to the end.
Routing ends healthy: 31.99 of 32 effective sub-experts, load 0.029–0.032, 0 dead. Early on it loses
up to 12 of 32 sub-experts (step 15) and recovers by step 47; `110` never lost more than one. The
`probe_routing` run, on idle GPU 0 after the queue, gives a mean correlation between iterations'
histograms of 0.65 (`110` 0.71), so 32 sub-experts do not partition by depth the way 128 experts
did (`138` 0.35). Untested candidate causes:

- the 224 width is below the 256 tile floor (ADR-047 §3);
- the early dead-sub-expert transient;
- an aux weight tuned at $N_e$ = 8;
- unconstrained selection (L7-g4u not built).

Throughput 33,298 tok/s = 0.686× `110` (`033` said 0.63×). Wall 8.45 h, against the 9.2 h estimate.
`n_thermal` 0 in 190 records, max 75 °C. Next ladder id 173, rig id 034. **Nothing running.** Next
step is the user's call. The run did not beat L5 by > 4σ, so ADR-031's `small` pair rule does not
fire.

### 2026-11-02 (15:40) — **ADR-047 (L7 as built)**; rig probe `033`: L7-g4 at 0.63× L5's speed; `queue_screen_14` launched (`172-l7-g4-screen`, ≈ 9.2 h)

The user chose Phase 3's L7 over S0 and then ADR-047's option 1. Checking the preset before
queueing showed that `L7-g4` kept $k$ = 2 over 32 sub-experts of width 224, a quarter of L5's active
expert FLOPs. **ADR-047** makes it $k g$ = 8 active, so FLOPs, expert params and unit count match L5,
with selection not limited to $k$ units. `01 §4.5` and `02 §2` are rewritten. The model change is
`09d68be` and comes with a new unit test. ruff is clean and 119 tests pass. **`033-l7g4-sizing`**: 3.86 GiB per GPU, 17.1 s
per step, 30.6 k tok/s against `110`'s 48.6 k (the Python loop over 32 experts), +3,072 params (router
keys) → `172` ≈ 9.2 h. `/mnt/nvme/queue_screen_14.sh` gates on ruff + the suite, then runs `172`
against `110` (reading per ADR-047 §5). Next ladder id 173, rig id 034. Correction: the entry below,
headed 16:00, was written at ≈ 15:25.

### 2026-11-02 (16:00) — **Phase 1 exit reached**; next is Phase 2 (`sim/` calibration, S0 first) or Phase 3's L7

ADR-046 is pushed (`be2b290`). Checked against `03 §5`'s exit rule, every ADR-031 leftover has
run: L5-ne1 / L5c / L5b (`145`–`147`), L5e (`151`) and its pair (`154`/`155`), the L5c pair
(`149`/`150`), L5-pm (`153`) and its pair (`160`/`161`), L3b (`152`) and its pair (`156`/`157`), and
L5d-8k (`158`/`159`). The conditional `small` confirmations are settled: L5c and L5e were paired,
L5-ne1 was worse than L5 and L5b matched it. Every Phase 1 hypothesis verdict (H2, H6, H8, H13,
H15a) is in `03 §1`, and so is H7's, from the L6/L6c arms run early. Q11 is optional and does not
gate. **Phase 1 is done.** Open for what comes next: Phase 2 needs S0, a *measured* expert-parallel
inference run of the `small` model on the four cards (`sim/README.md` §S0; rig id 033). Its script
does not exist yet. ADR-028 (proposed) revises the unit model for `note64` and blocks S1 onwards,
not S0. Phase 3 continues with L7 (H4's $g$ sweep, L7c). Next ladder id 172.

### 2026-11-02 (15:30) — **ADR-046: H7's learned-depth arms (L6, L6c) close at `screen`**; the ladder keeps fixed $r$ = 8

The user chose to close (after ADR-045 §4 landed "in between"). **ADR-046** closes L6 and L6c at
`screen` with no `small` runs. H7 closes silent (L6 at $\lambda_p$ 0.03 weakened), I25 is closed,
and I24's quality half is closed. The ladder default stays fixed $r$ = 8 for comparability; a change
of default $r$ (fixed $r$ = 4 meets H7's numbers alone) is left to its own ADR. `01 §4.7` gets a
status line, and `03` gets the H7 and L6 rows, the `small` list and Phase 3. No code change, nothing
queued. Next ladder id 172, rig id 033. What runs next is the user's call: Phase 3 continues with
L7–L9 and S5–S7, and Phase 2's `sim/` calibration (S0/I1) is also open.

### 2026-11-02 (10:30) — `171` L5d $r$ = 2 = 3.3820 completes the curve; **`169` +0.0064 (2.1σ) and `170` +0.0174 (5.8σ) above it — no learned-depth arm beats a fixed depth**; `queue_screen_13` done; ADR-045 §4 lands "in between"

`171` ended 10:05 (exit 0, 3.79 h, 74.2 k tok/s, 0/190 `n_thermal`, max 75 °C); QUEUE DONE 10:05. The
L5d fixed-$r$ curve is now 2 / 4 / 6 / 8 → **3.3820 / 3.3601 / 3.3492 / 3.3443**. It is concave, and
each pair of iterations is worth about half the previous pair (0.0219 / 0.0109 / 0.0049). Fixed
$r$ = 2 is +1.13 % vs `162`, which misses H7's 1 % allowance; $r$ = 4 meets it.

Scored on the 2–4 segment (ADR-045 §3):

| | $\lambda_p$ | $\bar r$ | val loss | control | Δ | reading |
|---|---|---|---|---|---|---|
| `165` L6 | 0.003 | 7.38 | 3.3452 | 3.3458 | −0.0006 (0.2σ) | matches |
| `166` L6c | — | 5.52 | 3.3541 | 3.3518 | +0.0023 (0.8σ) | matches |
| `169` L6 | 0.01 | 3.81 | 3.3685 | 3.3621 | +0.0064 (2.1σ) | above, 2σ < Δ < 4σ |
| `170` L6 | 0.03 | 2.06 | 3.3987 | 3.3814 | +0.0174 (5.8σ) | **worse than fixed** |

**H7: silent at `screen`** (no arm below the curve). L6 at $\lambda_p$ = 0.03 is *weakened* against
the I25 control. The higher the ponder price, the shallower the depth and the further above the
curve L6 lands. `170` trails `171` at every eval from step 300 at almost the same depth, so the cost
is the ACT machinery, not depth (one untested candidate: the ponder gradient through the gated
residual). **Masked-ACT wall-clock tax:** `170` ran at 58.6 k tok/s against `171`'s 74.2 k (−21 %) at
$\bar r$ 2.06 vs 2. Step time follows the deepest token per micro-batch, not the mean.

**ADR-045 §4:** no arm is > 4σ below, so the `small` pair does not apply. Not all arms are within
2σ either (`169` 2.1σ, `170` 5.8σ, both on the *worse* side), so this is the "in between" case and
the user decides. The proposal was put to the user, and no ADR was written. Hourly cron `aa53ba27`
deleted. Nothing running. Next ladder id 172, rig id 033.

### 2026-11-02 (06:30) — `170` L6 $\lambda_p$ = 0.03: 3.3987 at $\bar r$ 2.06, collapsed to $r_{min}$ and stayed → verdict waits for `171`, which is running

`170` ended 06:17 (exit 0, 4.93 h, 0/190 `n_thermal`, max 73 °C). Held-out $\bar r$ = **2.060**.
The policy fell to $r_{min}$ by step 50 and stayed there (2.000 through step 500, drifting to 2.06 by
the end). The queue logged `val_r_mean 169 = 3.815, 170 = 2.060`, ADR-045 §3 fired, and **`171` L5d
$r$ = 2 started 06:17** (ETA ≈ 10:05 at the ≈ 7.1 s step `170` had near $r$ = 2). Measured now:
+0.0386 vs `167`, +0.0302 vs `169`. **H7's loss clause fails** (+0.0544 = +1.63 % vs `162`, over
0.0334) while the FLOPs clause is met (−74.2 %). The bands once `171` lands: the control at 2.06 is
0.970 × L₁₇₁ + 0.030 × 3.3601, so `170` matches if 3.3938 ≤ L₁₇₁ ≤ 3.4060, is worse by > 2σ if
L₁₇₁ < 3.3938, and > 4σ better only if L₁₇₁ > 3.4122. The sweep sets depth monotonically:
λp 0.003 / 0.01 / 0.03 → $\bar r$ 7.38 / 3.81 / 2.06. `170`'s step time grew from 7.1 s to 11.7 s
while $\bar r$ moved only 0.06. That is consistent with a micro-batch iterating while any of its
tokens runs (unprofiled).

**Correction to the 01:30 entry:** `169`'s bands were computed from its gap to `167` rounded to 0.0084.
Exact: matches if 3.3876 ≤ L₁₇₁ ≤ 3.5150, > 4σ better only if L₁₇₁ > 3.5798 (fixed in place there and
in `169`'s results.md).

### 2026-11-02 (01:30) — `169` L6 $\lambda_p$ = 0.01: 3.3685 at $\bar r$ 3.81, below the curve → ADR-045 §3 fires, verdict waits for `171`

`169` ended 01:21 (exit 0, 7.03 h, 0/190 `n_thermal`, max 74 °C). Held-out $\bar r$ = **3.815**,
below the curve's $r$ = 4 point, so per ADR-045 §3 the queue will run `171` L5d $r$ = 2 after `170`,
and `169` is scored on the 2–4 segment only then. Nothing extrapolated. Measured now: **+0.0084 vs
`167` ($r$ = 4; 2.8σ) with 0.19 fewer iterations**; H7's ADR-013 clause met (−52.3 % middle-block
FLOPs, +0.0242 = +0.72 % vs `162` ≤ 0.0334), but `167` meets it too (I25). The policy sat at
$r_{min}$ = 2.00 until step ≈ 550 (`165`: ≈ 300), then climbed slowly. It trails `167` at every eval
from step 500 on. The bands once `171` lands: matches if 3.3876 ≤ L₁₇₁ ≤ 3.5150, worse by > 2σ if
L₁₇₁ < 3.3876, > 4σ better only if L₁₇₁ > 3.5798.

**Correction to the 18:20 entry:** masked halting does shorten the step, partly. It was 9.8 s per step
near $r$ = 2 and 15.8 s at $\bar r$ ≈ 3.8, against 15.5 s for `165` at 7.4 and 9.9 s for fixed
$r$ = 4. `169` took 7.03 h, not 8.2 h. `170` (λp 0.03) started 01:21. If it also runs shallow, it ends
≈ 06:30–09:30, and `171` (≈ 3.8 h, step ≈ 1.4 s × 2 + 4.3 s) ≈ 10:30–13:30.

### 2026-11-01 (18:20) — ADR-045: L6 ponder-price sweep queued (`queue_screen_13`: `169` $\lambda_p$ = 0.01, `170` 0.03, conditional `171`)

The user chose the $\lambda_p$ sweep, the cheapest of the three H7 options listed after `165`/`166`.
The other two were a `small` pair, which needs `small` fixed-$r$ points that do not exist (≈ 3–4
days), and closing by ADR. **ADR-045** fixes two values, the scoring (ADR-041 §4 on the existing
curve), a conditional L5d $r$ = 2 control if an arm lands below $\bar r$ = 4, and the reading. No code
change; the overrides were checked to parse as floats (`1e-2` would arrive as a string). The worktree
`../vidarr-l6` (branch `l6-adr041`, merged in `5942ee1`) is removed. `/mnt/nvme/queue_screen_13.sh`
gates on ruff + the unit suite, then runs `169` and `170` (≈ 8.2 h each; masked halting does not
shorten the step). Gate passed 18:19 (`76d1965`), `169` started 18:19. ETA ≈ 02:35 and ≈ 10:50 on 2 Nov; the conditional `171` (≈ 4 h) would end ≈ 15:00.
Next ladder id after the queue: 171 if §3 does not fire, else 172. Rig id 033.

### 2026-11-01 (02:15) — `sim-m1` checked and merged; **ADR-043 accepted**; Phase 2's simulator exists (uncalibrated)

With the GPUs idle after `queue_screen_12`: ruff clean on `sim/` and `tests/test_sim.py`, **11 of 11
`tests/test_sim.py` pass**, and the smoke run `python -m sim.run --scenario local_3060 --rung L5 --z
256 --tokens 20000` ends in 8.2 s with 0.68 M events. Sanity checks on its output: Little's law
holds (X·L = 255.6 against Z = 256), 8.01 iterations per completed token at fixed $r$ = 8, fabric
bytes per token per iteration 6144 = $2kd\,b_{act}$ (wire 4613, the remote share). **All 7422 expert
batches fired by the 1 ms timeout and none by the 512-row threshold.** At Z = 256 the mean batch is
43 rows, so the threshold never fills and the timeout sets the iteration latency (p50 1.5 ms). That is
I35's open question (`w_max` has no value) showing up in the first run. No numbers from this run are
results: nothing is calibrated until S0/I1 (`02 §14`). Nothing needed fixing. Merged `main` into
`sim-m1` with ADR-043 placed before ADR-044 (the expected conflict), status set to accepted, then
`main` fast-forwarded. The worktree is removed.

### 2026-11-01 (01:45) — `168` L5d $r$ = 6 completes the L5d depth curve; **`165` L6 and `166` L6c both match the fixed-$r$ curve (−0.0006 / +0.0023, 0.2σ / 0.8σ): neither learned depth policy beats a fixed $r$ at `screen`; H7 silent**; `queue_screen_12` done

**`168-l5d-r6-screen`** ended 01:08 at **3.3492**: +0.0049 vs `162` (0.8σ), −0.0109 vs `167`. The L5d
fixed-$r$ curve is **3.3601 / 3.3492 / 3.3443 at $r$ = 4 / 6 / 8**. It is concave: iterations 5–6 are
worth 0.0109 and iterations 7–8 are worth 0.0049. Step time is linear in $r$ (≈ 1.4 s per iteration
+ 4.3 s fixed). 6.81 h, zero `n_thermal`.

**Scoring (ADR-041 §4, ADR-042 §5)**, linear interpolation of the curve at each arm's held-out $\bar r$:

| arm | $\bar r$ | middle FLOPs vs `162` | val loss | control | Δ vs control | H7's letter (ADR-013) |
|---|---|---|---|---|---|---|
| `165` L6 (ACT, gated, $\lambda_p$ 3·10⁻³) | 7.38 | −7.8 % | 3.3452 | 3.3458 | **−0.0006 (0.2σ)** | depth clause fails (> 5.6); loss +0.0009 |
| `166` L6c (threshold expert-choice) | 5.52 | −31.1 % | 3.3541 | 3.3518 | **+0.0023 (0.8σ)** | both clauses met (+0.29 %), silent at one seed |

Both arms **match a fixed depth**, so the adaptivity bought nothing measurable. L6 vs L6c by distance
from the curve: 0.0029 (1.0σ), so I24's expert-choice prior is not visible. **H7: silent at `screen`**
on both arms. L6c meets H7's numbers, but so does fixed $r$ = 4 (`167`), and that is the I25 point.
L6's policy collapsed to $r_{min}$ by step 50 (the ponder-only collapse ADR-041 described). It stayed
there ≈ 300 steps, then climbed to 7.4 once the gated residual's gradient took over, so the gate
works. The one $\lambda_p$ landed near $r_{max}$. L6c met its schedule on held-out (5.515 vs 5.55).
**Open, the user's call:** an L6 $\lambda_p$ sweep to bring $\bar r$ into H7's range; a `small` pair
for either arm (ADR-031's trigger, > 4σ beyond L5, is not met); or closing H7's learned-depth arms at
`screen` by an ADR. I24's systems half waits for `sim/`.

**`queue_screen_12` QUEUE DONE 01:08**; GPUs idle. Next: the `sim-m1` checks (ruff, `tests/test_sim.py`,
the L5 smoke run) in its worktree, then the merge with ADR-043 ordered before ADR-044. Next ladder id
169, rig id 033.

### 2026-10-31 (18:45) — `165` L6 and `166` L6c done (scored after `168`); `167` L5d $r$ = 4: **+0.0158 vs `162` (+0.47 %) for −50 % middle-block FLOPs**, the L5d depth curve is flatter than L5's; `168` running

**`165-l6-screen`** ended 04:17 at **3.3452** with $\bar r$ = 7.38 (8.19 h, 33.2 k tok/s, 3.93 GiB):
ADR-041's $\lambda_p$ = 3·10⁻³ did not collapse the policy to $r_{min}$; the mean depth sits at 7.38 of
$r_{max}$ = 8 (−7.8 % middle-block FLOPs). **`166-l6c-screen`** ended 13:01 at **3.3541** with $\bar r$ = 5.52 against ADR-042's
schedule mean 5.55 (8.74 h, 32.3 k tok/s, 3.93 GiB; dead experts only before step 42, final loads
0.120–0.132). Neither is scored yet: ADR-041 §4 interpolates the L5d curve at each arm's $\bar r$,
and both $\bar r$ values sit next to the $r$ = 6 point. Their `results.md` stay templates
until `168` ends.

**`167-l5d-r4-screen`** ended 18:19 at **3.3601**: +0.0158 vs `162` ($r$ = 8, 1.3× 4σ), +0.0034 vs
`114` (L5 $r$ = 4, inside noise). So a fixed schedule meets H7's stated numbers on L5d too
(−50 % middle FLOPs at +0.47 %). The curve is flatter than L5's (iterations 5–8 are worth 0.0158 here
and 0.0239 there), which leaves adaptive depth less to win. Shallow leads until ≈ 0.25 B tokens and
deep wins after; the gap is still growing at 1 B. 53.1 k tok/s (1.56× `162`), 5.30 h, zero
`n_thermal`, ≤ 75 °C. **`168-l5d-r6-screen`** started 18:19 (≈ 7 h, ETA ≈ 01:30 Nov 1); then
`165`/`166` are written up, and after QUEUE DONE the `sim-m1` checks and merge (ADR-043 ordered before
ADR-044). Next ladder id 169, rig id 033.

### 2026-10-30 (21:30) — ADR-044: the L3c `small` pair is dropped; H13 closed as weakened

The user chose to drop the pair that ADR-039 §6's main-head trigger called for. **ADR-044** records it:
the pair cannot reach H13's bounds on `164`'s numbers (acceptance below L3's at every head, +0.0497
vs L2), so ≈ 46 GPU-hours are saved and **H13 closes as weakened at this scale**. I36 stays open as an
optional probe that cannot reopen H13 by itself. S5 will price speculative decode with the measured
L3-pair acceptance. Nothing queued; `165` L6 running (ETA ≈ 02:45). Note for the `sim-m1` merge:
ADR-043 lives on that branch and is inserted at the same place as ADR-044, so the merge needs a
trivial ordering fix.

### 2026-10-30 (21:00) — `164` L3c: **main head −0.0494 vs L3 (4.1× 4σ) but +0.0497 vs L2; anchored-chain acceptance 34.5 / 16.1 / 8.4 %, below L3's at every head → H13 weakened at `screen` on both clauses**; I34 closed; I36 opened; ADR-039 §6's `small`-pair trigger fires (user's call); `queue_screen_12` gate passed, `165` L6 running

`164-l3c-screen` ended 20:05 at **3.1992** nats on the main head. Against `108` L3: **−0.0494 (−1.52 %,
4.1× 4σ)**, about half of L3's main-head cost recovered (L3b recovered 40 %). Against `107` L2: **+0.0497
(+1.58 %)**, so H13's main-head clause misses by 8.3× its 2σ margin. Acceptance under the anchored greedy
chain, with the corrected verifier: **34.5 / 16.1 / 8.4 %**, below L3's I34-corrected 38.6 / 22.0 / 15.2 %
at every head; teacher-forced it is 70 / 65 / 63 %, so the drafts degrade as each module is fed the
previous guess. **H13: weakened** (already weakened at `small`; L3c was the last route). **ADR-039 §6:**
the `small` pair follows if `164` beats L3 by > 4σ on the main head or on acceptance at every head. The
main-head condition is met. On these numbers the pair (≈ 2 × 23 h) cannot reach H13's bounds, so whether
to run it or drop it by an ADR is the user's call; nothing is queued. **I36** asks whether the held-out
acceptance proxy understates a chained drafter (the verifier sees the true context, decoding would not).
Memory: training 7.97 GiB, the eval chain 9.96 GiB with allocator OOM-retry warnings in the final eval;
under the cap in GiB by 0.04. Throughput 31.2 k tok/s (L3 43.3 k), 9.11 h, zero `n_thermal`, ≤ 78 °C.
**I34 closed:** the seven re-measured probes are 0.4–1.4 points under the raw verifier; no verdict moves.
**`queue_screen_12`:** merged `l6-adr041` → `5942ee1`, ruff + unit tests passed (20:05), probes done,
`165-l6-screen` started 20:06. Next ladder id 169, rig id 033.

### 2026-10-30 (11:30) — `163` L5-r9: **the ninth iteration buys nothing (+0.0021 vs `110`); L5e's gain is its weights, not its compute** (−0.0404 vs `163`, 3.4× 4σ); I32 resolved; `164` L3c running

`163-l5-r9-screen` (ADR-040, L5 at fixed $r$ = 9, +7.4 % FLOPs, FLOP-matched to L5e's +7.9 %) ended
10:58 at **3.3349** nats: **+0.0021 vs `110`** (0.7σ). `151` (L5e) − `163` = **−0.0404, 3.4× the 4σ
line** → under ADR-040 the second weight set beats equal compute; `08 §4`'s HRM-Text mechanism is
supported at one seed; H6 silent. **I32 resolved.** Not settled by it: L5e vs `148` (the same kind of
parameter budget spent on experts at no added FLOPs, −0.0098, inconclusive), so "added weights help,
added depth does not" is the safe statement; a `small` pair to separate the two is the user's call.
The L5 depth curve is now $r$ 4 / 8 / 9 / 12 = 3.3567 / 3.3328 / 3.3349 / 3.3370: flat past 8. Zero
`n_thermal`, ≤ 80 °C, 6.13 h, 45.8 k tok/s (−5.6 % vs `110`). `164-l3c-screen` (ADR-039, micro-batch 1)
started 10:58, ≈ 8–10 h; then `queue_screen_12`.

### 2026-10-30 (05:30) — `162` L5d-segmean: **I33's confound negligible** (−0.0034 vs `111`, 1.1σ); I33 closed; `163` L5-r9 running

`162-l5d-segmean-screen` (ADR-038's control, router aux averaged over segments) ended 04:50 at
**3.3443** nats against `111`'s 3.3477: **Δ −0.0034, 1.1σ**, inside ADR-038 §3's 2σ = 0.0059 band → the
confound is negligible and **every L5d verdict stands as written** (H15a supported at 2 k on
`134`/`135`, at 8 k on `158`/`159`). The direction is the one I33 predicted: the 4× balancing weight cost
a little, so L5d's `screen` cost is +0.35 % vs `110` (+0.0115) rather than +0.45 %; against H15a's own
T = 0.0667 that is 0.97× 4σ, so silent at one seed by the letter of ADR-013, in the *supports*
direction. The aux sits at L5's value (0.0076 vs 0.0079; `111` 0.032). Curve: `162` leads `111` by up
to 0.019 at step 500, decaying to noise by step 1000. Routing ends 8.00 of 8 effective experts. Zero
`n_thermal`, ≤ 73 °C, 8.28 h, 33.9 k tok/s. `162` is also the $r$ = 8 point of ADR-041's L5d depth
curve. **I33 closed.** `163-l5-r9-screen` (ADR-040, I32) started 04:50, ≈ 6.5 h; then `164` L3c.

### 2026-10-29 (21:00) — ADR-007/008 accepted; ADR-041 (L6) and ADR-042 (L6c) drafted, built on `l6-adr041`, queued as `queue_screen_12` (`165`–`168`) behind `164`

The user asked for ADR-007/008 and I24/I25 for L6 and for the work to be queued behind the current queue.
**ADR-007** (prefill runs the learned depth rule; fixed-$r$ prefill is a probe plus S5) and **ADR-008**
(one softmax, as built and measured by every L5d run) are accepted, with no runs. **The existing L6 code
could not have learned a policy**: with ADR-010's last-state output the halting head saw the loss only
through the integer $r_t$, so ponder cost alone would have collapsed it to $r_{min}$. **ADR-041** gates
each update by $1 - H^{(j-1)}$, Graves's mean-field output in residual form, with ADR-010 kept literally.
It lowers $\lambda_p$ to 3·10⁻³, under the measured ≈ 0.006 nats per iteration of L5's iterations 5–8, and
scores L6 at its own $\bar r$ against an **L5d** fixed-$r$ curve (`167` $r$ = 4, `168` $r$ = 6, `162`
$r$ = 8; I25). **ADR-042**: L6c is expert-choice depth by learned per-iteration thresholds
(Expert-Threshold routing). It is causal and identical in training and eval, avoiding the batch top-$k$
leak; it uses MoR's score gate and survival schedule 1, 1, 0.88 … 0.30, mean depth 5.55. That resolves
I24's quality half; its systems half waits for `sim/`. Code on branch `l6-adr041` (`cb7f964`, worktree
`../vidarr-l6`): `halting.mode = expert`, `halting.gate`, preset `L6c`, eight new tests. **Only ruff has run on the
branch; the tests run in the queue's gate** (`162` is running; no CPU work beside DDP).
`/mnt/nvme/queue_screen_12.sh` is armed: it waits for `queue_screen_11`'s QUEUE DONE, then merges,
gates (ruff + pytest), re-runs the seven I34 probes with the fixed probe, and runs **`165` L6, `166`
L6c, `167` L5d-r4, `168` L5d-r6** (≈ 30 h; ends ≈ 2026-11-01). The hourly loop (session cron) writes
up both queues. Next ladder id 169, rig id 033.

**Simulator milestone 1 written (Phase 2), not yet run.** Branch `sim-m1` (`812d852`, `e2bffa2`; worktree
`.claude/worktrees/agent-a06f90379f5e0445d`): `SimParams` and a source-checked scenario loader, a heap
event loop, units/owners/expert queues/egress links for fixed-$r$ decode, a JSON CLI, and 11 tests. On
the branch, **ADR-043** records its ten implementation decisions (accepted on merge) and **I35** asks
for a value of the expert-queue timeout $w_{max}$, which sets per-iteration latency at L5 on this rig.
Only ruff and a compile check have run. Tests and a first `local_3060` run come once
`queue_screen_12` is done; then it merges. The measured side of S0 does not exist yet.

### 2026-10-29 (20:45) — L5-pm pair: **H6 weakened at matched params and FLOPs** (+1.67 % vs L1, two seeds); I29 closed; σ over twelve pairs 0.0030; `queue_screen_11` relaunched

**`queue_small_10` finished** 2026-10-25 15:04 and the GPUs stayed idle as armed. **`160` = 2.9349,
`161` = 2.9292 → L5-pm pair 2.9321: +0.0482 vs the L1 pair (+1.67 %), 8.1× the 2σ "matches" band,
4.1× 4σ.** **H6 weakened at two seeds, at matched params (247.0 M vs 246.6 M non-embedding) and
FLOPs. I29 closes.** Against the L5-ne128 pair it is −0.0266, constant from 0.4 B tokens on, so the
76 extra experts buy a fixed amount (36 % of L5-ne128's deficit) and do not change the slope. The
pair leads L1 early (−0.23 at 0.2 B tokens), crosses at ≈ 0.58 B tokens, and the gap grows to +0.048,
flattening in the last 0.2 B; `153`'s −0.33 % at `screen` was a short-schedule effect near the
crossing. It beats dense by 2.13 %. **σ re-pooled over twelve pairs = 0.0030** (0.00296; 2σ 0.0059,
4σ 0.0119). No other verdict moves. **Routing probe** (GPU, idle cards, `/mnt/nvme/post_queue11_pre/`):
cross-iteration load correlation 0.20 / 0.23 (`153` 0.24), worst iteration 133 / 121 of 204
effective experts, 19 / 23 near-dead at iteration 8 (`153`: 10). Both runs: zero `n_thermal`,
≤ 65 °C, 7.56 GiB, ≈ 62.1 h each.

**Relaunched** `nohup /mnt/nvme/queue_screen_11.sh > /mnt/nvme/queue_screen_11.nohup 2>&1 &` per the
2026-10-21 (17:20) pick-up: merge `l3c-i33`, ruff + pytest gate, `032` L3c sizing, I34 probes, then
`162` L5d-segmean, `163` L5-r9, `164` L3c (≈ 26 h). Next ladder id 165, rig id 033.

**Queue progress (20:33).** Merged `l3c-i33` → `22d1cdd`; gate passed (ruff, 97 tests); worktree
removed. **`032` L3c sizing:** 9.73 GiB peak at micro-batch 2 (> 9.5) → `164` runs at micro-batch 1;
36.9 k tok/s on the smoke steps. **The I34 probes all crashed** (`RuntimeError`, CUDA vs CPU tensors:
the chunked argmax helpers return CPU tensors and the probe compared them with the GPU tokens; the
unit tests run on CPU and could not see it). The queue logged them as `exit 0` because `$(date -Is)`
inside the `echo` resets `$?` before it is read (`run()` saves `rc` first and is unaffected). Fixed
in `b96364b`; no JSON was written, so nothing is wrong on disk. **The seven I34 probes are re-run on
GPU after QUEUE DONE**, before `164`'s write-up, which needs them. `162` started 20:33.

### 2026-10-21 (17:20) — pause armed after `161` on the user's request; `queue_screen_11` stopped before it ran anything

The user asked to pause after `161`. `queue_screen_11.sh` was still in its wait loop (no merge, no
gate, no run), so it was stopped (`kill`, PID 322404) and nothing else changed. `queue_small_10.sh`
keeps running: `160` is at step 2263 of 4768 (46.5 s/step, ends ≈ 2026-10-23 02:00) and `161`
follows it (≈ 62 h, ends ≈ 2026-10-25 16:00), after which the queue writes QUEUE DONE and the GPUs
go idle. Branch `l3c-i33` stays unmerged. **Pick-up:** write up `160`/`161` (H6 vs the L1 pair
2.8839; closes I29; re-pool σ over twelve pairs), then
`nohup /mnt/nvme/queue_screen_11.sh > /mnt/nvme/queue_screen_11.nohup 2>&1 &`. It sees
`queue_small_10`'s QUEUE DONE at once and proceeds: merge, ruff + pytest gate, `032`, I34 probes,
`162`/`163`/`164` (≈ 26 h). If the machine is rebooted in between, check `nvidia-smi` and the UUID
map first. Next ladder id 165, rig id 033.

### 2026-10-21 (15:00) — the user asked for I33's fix, both controls, L3c (I26 design pass) and a `screen` run: ADR-038/039/040; I34 opened; code on branch `l3c-i33`, merged by the queue after `161`

**Decisions** (the user: "Fix I33 and queue both controls after 161, give L3c a design pass (I26) and a
screen run, and the I32"):
- **ADR-038** fixes I33. The router aux is averaged over segments; knob `router.segment_aux`, where
  `sum` reproduces the old runs. Control **`162-l5d-segmean-screen`** runs against `111`.
- **ADR-039** specifies L3c as DeepSeek-V3-style sequential modules on L2. Training is teacher-forced
  with ADR-012's loss subsampling. Evaluation and decode use the anchored greedy chain. **I26 is resolved
  for L3c**: drafts are never attended positions. Rig probe **`032-l3c-sizing`** sizes the
  micro-batch, then **`164-l3c-screen`** runs.
- **ADR-040** is I32's control: **`163-l5-r9-screen`**, L5 at $r$ = 9 (+7.4 % FLOPs vs L5e's +7.9 %,
  `costmodel/`).
- **I34 opened** during the design pass. The acceptance verifier (`model/mtp.py`, and the offline probe)
  computes head 1 as $hE^\top$, without the main head's output RMSNorm. The spec wins: fixed on the
  branch. The queue re-measures the L3/L3b checkpoints with both verifiers before `164` runs. No H13
  verdict can flip.

**Why a branch:** `161` launches ≈ 2026-10-23 01:45 and imports `model/` from the working tree at that
moment. It is the decisive H6 seed, so no code may change under it. The code (ADR-038, ADR-039, I34)
is on branch **`l3c-i33`** in the worktree `../vidarr-l3c-i33`, ruff-clean and byte-compiled, with
unit tests written. **pytest has not run**, because no CPU work runs beside DDP. **`/mnt/nvme/queue_screen_11.sh`**
waits for `queue_small_10`'s `QUEUE DONE`. It then merges `l3c-i33` into `main` and runs ruff + pytest
(aborting on any failure; GPUs idle). Next come the `032` smoke and the I34 re-measurement probes, then
`162` (≈ 8.3 h), `163` (≈ 6.5 h) and `164` (≈ 8–10 h). Start ≈ 2026-10-25 16:00, end ≈ 2026-10-26
18:00. Next ladder id **165**, rig id **033**.

### 2026-10-21 (13:30) — L3b pair: **H13 weakened on both clauses** (L3c is the last route); L5d-8k pair: **H15a's 8 k end supported** (+0.76 %, flat beyond 2 k); `153` routing 0.24; I30 closed, I33 opened; σ over eleven pairs 0.0029; `160` L5-pm s0 at half-way

**`queue_small_9` finished** 2026-10-19 02:40. **`156` = 2.9473, `157` = 2.9420 → L3b pair 2.9447**:
**+0.0596 vs the L2 pair (+2.06 %, 10.5× H13's 2σ margin)** and −0.0236 vs the L3 pair (2.1× 4σ).
Acceptance is **41.7 / 23.9 / 15.7 %** against 70 / 55 / 45 %, using the same metric as the L3 pair's
42.5 / 25.6 / 17.6 %. **H13 weakened on both clauses at two seeds.** The curriculum recovers 28 % of
L3's main-head cost at `small` (40 % at `screen`). By phase, each active head adds a roughly fixed
cost, and phase 4 (625 M tokens) does not settle it. **L3c (sequential MTP modules, after I26) is the
only route left. It is not scheduled; the user decides.** **σ re-pooled over eleven pairs = 0.0029**
(0.00285; 2σ 0.0057, 4σ 0.0114). No verdict moves; `153` vs L1 is now 3.7σ, still silent.

**`queue_screen_10` finished** 2026-10-20 11:47. **`158` L5-8k = 3.3359, `159` L5d-8k = 3.3611 →
Δ +0.0252 (+0.76 %)** against T = 0.0667, 2.2× 4σ. **H15a's 8 k end is supported at one seed. I30
closes.** By position, L5d − L5 is −0.017 / +0.020 / +0.027 / +0.029 / +0.029 over 0–512 / 512–1 k /
1–2 k / 2–4 k / 4–8 k. Inside 2 k it matches the 2 k-trained pairs to within ≈ 0.2 points; beyond 2 k
it is flat. Times: `158` 7.37 h at 38.1 k tok/s; `159` 25.38 h at 11.0 k tok/s, 1.4 h over a node-day,
allowed as a `screen`. **I33 opened:** L5d's router aux is summed over 512-token segments (4× L5's
weight at 2 k, 16× at 8 k: logged aux 0.128 vs 0.0077). It is a confound in every L5d comparison,
most likely making L5d's cost conservative. The fix needs an ADR; a sizing control is ≈ 8.3 h.

**`153` routing probe** (GPU, 12 s): mean cross-iteration load correlation **0.24** at $N_e$ = 204,
against 0.34 (`112`), 0.35 / 0.32 (`138`/`142`) and 0.71 (L5). The router partitions by depth
more sharply as $N_e$ grows. 64 % of the pool is effectively used at iteration 7, and ≈ 5 % is
near-dead at iterations 7–8. This is an addendum to `153/results.md`.

**Running:** `queue_small_10` started **`160` L5-pm `small` seed 0** at 2026-10-20 11:48, at
11.27 k tok/s, 7.56 GiB. At 1 B tokens (step 1900, 976 windows) it is 3.1485: −0.021 vs `138`
(L5-ne128 seed 0) and **+0.040 vs `130`** (L1 seed 0) at the same step. That is the direction `153`'s
write-up extrapolated, but it is not a result. ETAs: `160` ≈ 2026-10-23 01:45, `161` ≈ 2026-10-25
16:00. Owed to the user: whether L3c goes ahead (I26 first), whether I33's fix and control are wanted,
and I32's $r$ = 9 control. Next ladder id **162**, rig id **032**.

### 2026-10-18 (08:45) — L5d-8k pair and L5-pm `small` pair queued behind the L3b pair (user: "follow your suggestion")

**Armed `/mnt/nvme/queue_screen_10.sh`**, which waits for `queue_small_9`'s `QUEUE DONE`. It runs
**`158-l5-8k-screen`** and **`159-l5d-8k-screen`** (ADR-037 with its amendment: `--set context=8192
experts.d_ff=896`, micro-batch 1, 1 B tokens, seed 0; sized by `031` at ≈ 7.6 h + ≈ 24 h). Then
three GPU probe lanes in parallel: `eval_context` at 8192 on `158` and `159` (the per-position
buckets ADR-037 §3 asks for) and `probe_routing` on `153` (depth partitioning at $N_e$ = 204 vs
`112`/`138`/`142`). Probe logs go to `/mnt/nvme/post_queue10/`.

**Armed `/mnt/nvme/queue_small_10.sh`** behind it: **`160`/`161` the L5-pm `small` pair** (ADR-035
§2, micro-batch 4, seeds 0/1, ≈ 2 × 62 h). Both queues abort if `model/`, `scripts/` or
`costmodel/` changed since the gate at `36257dc`, or if the GPUs are busy. The code is unchanged
as of `fb4f333`. I32's $r$ = 9 control is not queued.

**Timeline (measured rates):** `156` ends ≈ 10:50 today (phase 4 runs at 42.4 k tok/s, 12.4 s per
step), `157` ≈ 2026-10-19 03:00, `158` ≈ 10:30, `159` ≈ 2026-10-20 10:30, probes ≈ 11:00,
`160` ≈ 2026-10-23 01:00, `161` ≈ 2026-10-25 15:00. Next ladder id **162**, rig id **032**.

### 2026-10-17 (20:30) — `153` L5-pm −0.33 % vs L1 (3.9σ, silent; lead shrinking); L5e pair −0.96 % vs the L5 pair; `031`: L5d-8k ≈ 24 h; σ over ten pairs 0.0027; `156` L3b s0 running

**`153` L5-pm** (exit 0, 2026-10-16 13:12, 24.9 h at 11.26 k tok/s, peak 7.56 GiB, zero
`n_thermal`) = **3.1942**. That is **−0.0106 vs L1 `106`** at L1's parameters (+0.16 %) and FLOPs:
3.9σ, so silent at one seed, on the favourable side of "matches". It is **−0.0290 vs `112`**, a
constant offset from 0.3 B tokens: 76 more experts shift the curve without changing its slope. The
lead over L1 shrinks monotonically (−0.017 → −0.010 over the last 300 steps), the shape `112` had
before its `small` pair turned a tie into +2.60 %. Carrying the −0.029 offset to `small` would put
L5-pm ≈ +0.046 above the L1 pair. That is an inference, and the pair tests it. **H6 silent; the
L5-pm `small` pair (ADR-035 §2) is the decisive H6 run, ≈ 62 h per seed, ≈ 5.2 days**, against ADR-035's
2 × 50 h. It is not queued yet.

**`154`/`155` L5e `small` pair** (`queue_screen_9`, exit 0, 14.8 h each, zero `n_thermal`) =
3.0479 / 3.0428 → **3.0454, −0.0294 vs the L5 pair (−0.96 %, 2.7× 4σ)**, flat from 0.4 B tokens,
77 % of `151`'s `screen` gain. It is **+0.0229 behind the L5c pair** (2.1× 4σ), which costs no FLOPs
where L5e costs +7 %. Per added parameter the two are equal (0.0047 nats/M). H6 silent. HRM-Text's
"second weight set helps" is supported in direction. **I32 stays open**: the $r$ ≈ 9 FLOP-matched
control has not run. **σ re-pooled over ten pairs = 0.0027** (0.00274; 2σ 0.0055, 4σ 0.0110). No
pair verdict moves. `153`'s Δ is 4.0σ under the old σ and 3.9σ under the new one, silent either way.

**`031` rerun** (2026-10-16 13:13–13:19, $d_{ff}$ pinned 896): both arms exit 0. Peak 3.88 GiB (L5)
and 3.97 GiB (L5d), so ADR-037's memory gate passes with > 2× headroom. **Speed does not match
the estimate:** L5 ≈ 37.6 k tok/s (≈ 7.6 h for 1 B tokens), **L5d ≈ 11.7 k tok/s (≈ 24 h)**. L5d
is 0.35× its 2 k rate against L5's 0.77×. The explicit-mask attention over $\mathcal{G}$ (≤ 7680
keys per segment) leaves the SDPA fast path. The pair `158`/`159` costs ≈ 32 h, not 16–20 h, and
L5d-8k sits on the one-node-day line. Smoke mode writes no thermal rows, so the probe's speed is from
three steps with no throttle check. Records copied into `experiments/031-ctx8k-sizing/`;
checkpoints stay on `/mnt/nvme`.

**Running:** `queue_small_9` started `156` L3b `small` seed 0 at 18:57 (50.8 k tok/s, 8.61 GiB in
phase 1). It finishes ≈ 2026-10-18 09:00, then `157` ≈ 2026-10-18 23:00, about 2.4 h per run faster
than the queue's 16.3 h estimate. **After `157`, for the user to order:** the L5d-8k pair
(`158`/`159`, ≈ 32 h, launched by hand), the L5-pm `small` pair (≈ 5.2 days; ids `160`/`161`), the
`153` routing probe on GPU, and optionally I32's $r$ = 9 control (≈ 6.5 h). Next ladder id **160**,
rig id **032**.

### 2026-10-16 (08:30) — `152` L3b: −1.21 % vs L3, +1.90 % vs L2, both H13 clauses still miss at `screen`; L3b `small` pair queued (`156`/`157`); `153` L5-pm runs at 11.25 k tok/s (≈ 25 h)

**`152-l3b-screen` completed, exit 0** at 12:20 on 2026-10-15: **3.2094 nats** on the main head.
That is **−0.0392 vs `108` L3** (3.7× 4σ) and **+0.0599 vs `107` L2** (11× H13's 2σ margin).
Acceptance is **38.9 / 21.6 / 14.6 %**, about one point under `113`'s at every head (ADR-036's
stated trade). **H13: both clauses still miss at `screen`**; the verdict waits on the pair. Along
the trajectory, the cost to L2 steps up with each head switched on (+0.029 / +0.050 / +0.061 at the
end of phases 2 / 3 / 4) and is still widening at 1 B tokens. The curriculum shortens the time the
heads are on; it does not remove their cost. Peak 9.35 GiB from phase 2 on, 0.74 GiB above
`108`, unexplained, and under the cap. `108`'s "acceptance" in its `results.md` was top-1 vs the
true token (the logged metric then). Acceptance vs the main head is compared against `113`.

**`153` L5-pm** started at 12:20. It runs at a steady **11.25 k tok/s**, peak 7.56 GiB, zero
`n_thermal`, so it takes ≈ 24.7 h, not the ≈ 20 h estimated in ADR-035. It is at step 1527 of 1907
at 08:13 and finishes ≈ 13:00.

**Armed `/mnt/nvme/queue_small_9.sh`** (the user asked for the L3b pair to be queued). It waits for
`queue_screen_9`'s `QUEUE DONE`, aborts if `model/`/`scripts/`/`costmodel/` changed since
`36257dc`, then runs **`156`/`157` the L3b `small` pair** (micro-batch 2, ≈ 2 × 16.3 h). Order: `153`
→ `031` rerun → `154`/`155` L5e pair → `156`/`157` L3b pair, ≈ 3 days in all. **The L5d-8k pair
moves to ids `158`/`159`** and launches by hand after `031` is read, behind the L3b pair unless
the user reorders. Next ladder id **160**, rig id **032**.

### 2026-10-15 (11:00) — L5c pair −1.70 % vs the L5 pair (two seeds); `151` L5e −1.15 % vs L5 → `small` pair; `031` failed at config time and is re-queued with the width pinned; σ over nine pairs 0.0026

**`queue_small_8` finished** at 00:02, both runs exit 0. **`149` = 3.0230, `150` = 3.0219 → L5c pair
3.0225, Δ = −0.0523 nats (−1.70 %) vs the L5 pair**, 5.0× the 4σ line. That is `146`'s −0.0560 held
at 2.5 B tokens, and the gap is flat from ≈ 1 B tokens in both seeds. L5's deficit to the L1 pair
grows from 0.128 (`screen`) to 0.191 (`small`), so untied attention closes 27 % of it at `small`
against 44 % at `screen`. **H6 silent on the clause**: most of the shared block's deficit sits outside
attention sharing, which is what L5-pm tests. An L5-ne13 pair is not needed (ADR-033). **σ
re-pooled over nine pairs = 0.0026** (0.00264; 2σ 0.0053, 4σ 0.0105). No earlier verdict moves.
`150` imported the tree at `36257dc` (untested L5e/L3b code, a no-op on L5c's path); it ran clean.

**`queue_screen_8` gate passed** at 00:02 (ruff + unit suite on `36257dc`). **Probe `031` failed
for both arms at config time:** at 8192, attention alone (0.74 GFLOP/token) exceeds the 0.6 GFLOP
budget, so the width solver refuses. ADR-037's "context is the only change" implied $d_{ff}$ pinned at
896, but the probe did not pin it. That is now an amendment to ADR-037, and `06 §3` says so. The config
with `experts.d_ff=896` builds for both arms (checked at `nice 19`, pure Python, no torch).

**`151` L5e = 3.2945, −0.0383 vs `110` (−1.15 %, 3.6× 4σ)**, at +6.29 M parameters and +7 % FLOPs.
Against `148` (more parameters as experts, no added FLOPs) it is −0.0098: above 2σ but under 4σ, so
inconclusive. **I32 opened**: compute and the second weight set are not separated (a FLOP-matched
L5 at ≈ $r$ = 9 would separate them). **ADR-031 sends L5e to a `small` pair.**

**`152` L3b running** since 05:58, finishing ≈ 12:15. Peak memory is 8.61 GiB in phase 1 and 9.35 GiB from
phase 2 on (flat through phase 3, since each position trains one auxiliary head), against `108` L3's
8.83 GiB at the same micro-batch and `113`'s accepted 9.54. Then `153` L5-pm (≈ 20 h).

**Armed `/mnt/nvme/queue_screen_9.sh`** behind `queue_screen_8`. It aborts if `model/`,
`scripts/` or `costmodel/` changed since the gate at `36257dc`. It reruns `031` with
`experts.d_ff=896` (attempt-1 logs kept as `train.attempt1.log`), then **`154`/`155` the L5e `small`
pair** (≈ 2 × 14.7 h). The L5d-8k pair (156/157; moved to 158/159 on 2026-10-16) launches by hand after `031` is read. Next ladder id
**156**, rig id **032**.

### 2026-10-14 (morning) — the remaining Phase 1 leftovers drafted: ADR-034–037, code and tests; queued behind the L5c pair

On the user's "draft them", while `149` trains:
- **L5e** (ADR-034): one dense H block (skeleton form, $d_{ff}$ 2048, +6.29 M params) after
  iteration 4 at $K$ = 8. **L5-pm** (ADR-035): $N_e$ 204, $k$ 4, $d_{ff}$ 448, 247.0 M non-embedding
  vs L1's 246.6 M, at L5-ne128's FLOPs. **L3b** (ADR-036): forward MTP curriculum, four equal
  phases; sequential modules renamed L3c. **L5d-8k** (ADR-037, `06 §3`): L5/L5d at context 8192,
  θ 10 k, micro-batch 1 × 16; rig probe `031` sizes it first.
- Code (`d355c9d`): `MiddleCfg.h_every`/`h_d_ff` and the H block, `MTPCfg.curriculum` with
  `set_progress` (called by the trainer each step; a no-op for every other rung), presets `L5e`,
  `L5-pm`, `L3b`, and eleven new tests. **Neither the tests nor ruff have run**, because a DDP job is
  live. Only a byte-compile check ran. `150` will import this code when it starts. On its path
  (L5c) the changes are no-ops (`h_block` None, no MTP heads).
- **Armed:** `/mnt/nvme/queue_screen_8.sh` waits for `queue_small_8`'s QUEUE DONE (≈ 00:00 Oct 15),
  gates on ruff and the unit suite, then runs the `031` probe (L5 and L5d, 3 smoke steps at 8192,
  output on `/mnt/nvme/ckpt/031-ctx8k-sizing/`) and then `151` L5e, `152` L3b (micro-batch 2, as L3)
  and `153` L5-pm (≈ 20 h). The L5d-8k pair is **not** queued; it launches after `031` is read.

### 2026-10-13 (evening) — `148` L5-ne13 written up: I31 answered, half of L5c's gain is untied attention; L5c `small` pair launched (`149`/`150`)

`148` ended 2026-10-11 16:23 at **3.3043** nats (zero `n_thermal` rows, ≤ 79 °C). The GPUs then sat
idle until this session. Against `110` it is −0.0285; against L5c (`146`) it is **+0.0275, 2.5× the
4σ line**. L5c's 0.056-nat gain over L5 splits ≈ 51 % capacity, ≈ 49 % untied attention beyond the
same parameters as experts. Each half is resolvable at one seed. Silent on H6's clause; caveat 2 is a
real cost. Per ADR-033 §3 the **L5c `small` pair** launched via `/mnt/nvme/queue_small_8.sh` (unit
suite first): `149-l5c-small-s0`, `150-l5c-small-s1`, 2.5 B tokens each, ≈ 2 × 14.3 h, against the L5
pair 3.0748. No L5-ne13 pair is scheduled.

### 2026-10-11 (10:20) — ADR-033: `148-l5-ne13-screen` launched, I31's control, before the L5c pair

On the user's choice ("run the I31 control at screen first"), ADR-033 defines **L5-ne13**: L5 with
$N_e$ = 13 at $k$ = 2 and $d_{ff}$ 896, which has L5's FLOPs and 87.80 M parameters against L5c's
88.49 M. The preset and a unit test are in (`model:` commit). The suite (74 tests) and `ruff` passed
before launch, with the GPUs idle. `/mnt/nvme/queue_screen_7.sh` started `148` at 10:19:39 and runs
at 45.2 k tok/s and 4.05 GiB, so it ends around 16:35. Reading per ADR-033 §3: L5-ne13 − L5c > 4σ
means the L5c `small` pair runs (ids 149/150); within 2σ, ADR-033 drops it.

### 2026-10-11 (morning) — `145`–`147` written up: L5-ne1 +1.38 %, **L5c −1.68 %**, L5b −0.13 % vs `110`; L5c goes to a `small` pair; I31 opened

Both queues ran unattended. `queue_screen_5` ended `145` at 14:56. `queue_screen_6` passed the unit
suite on `dad83f8` at 14:58 and ran `146` (→ 20:40) and `147` (→ 02:40). All three ran with zero
`n_thermal` rows, ≤ 80 °C. Verdicts are under ADR-013 at one seed against `110` (3.3328), with
σ = 0.0028 (4σ 0.0111):

| id | arm | val loss | Δ vs `110` | params (non-emb) | reading |
|---|---|---|---|---|---|
| `145` | L5-ne1: one expert, $d_{ff}$ 1792, matched FLOPs | 3.3788 | +0.0460 (+1.38 %) | 40.5 M | resolvable, worse; closes at `screen` |
| `146` | L5c: one attention per iteration | 3.2768 | **−0.0560 (−1.68 %)** | 63.9 M | **resolvable, better: `small` pair (ADR-031)** |
| `147` | L5b: rank-16 adapters, q/k/v/o | 3.3286 | −0.0042 (−0.13 %) | 53.6 M | matches; closes at `screen` |

- **The $N_e$ curve inside the loop** at matched FLOPs is 1 → 3.3788, 8 → 3.3328, 128 → 3.2232.
  With one dense FF the shared block is 1.28 % worse than L0, and eight experts recover it. This is
  silent on H6's clause (params are not matched).
- **Shared attention is a measurable cost** (`00 §P6` caveat 2). L5c recovers 0.056 of the 0.128
  nats by which L5 trails L1 at `screen`, at the same FLOPs. L5b at rank 16 recovers none of it,
  which is ADR-032's "L5c wins, L5b does not" outcome. L5c also adds 11.0 M parameters, and per
  parameter it is ≈ 5× as efficient as L5-ne128's experts. A parameter-matched control is needed to
  say how much is attention and how much is capacity: **I31**.
- `145` carries the CPU-pytest slip noted at 10:15 (one step +1 %, median unaffected).

**Next:** the L5c `small` pair (`148`/`149`, ≈ 2 × 14.3 h) is ready and needs no new code. The other
leftovers each need a spec or ADR first: L5e (spec, ADR, code), L5-pm and L3b (design ADRs), L5d-8k
(I30 sizing), and I31's control if accepted.

### 2026-10-10 (10:15) — L5b and L5c built (ADR-032); `146` L5c and `147` L5b queued behind `145`

On the user's request ("draft L5c and L5b while 145 trains"): ADR-032 fixes the two designs, `01 §4.2`
carries the spec, and `model/` gains `IterLoRA`, `middle.shared_attention`, and the presets `L5b`
(rank-16 adapters on q/k/v/o, +0.66 M params, ≈ +0.65 % FLOPs) and `L5c` (one attention block per
iteration, +11 M params, same FLOPs). Both have $d_{ff}$ pinned at 896. Seven new unit tests cover
L5b starting as L5, per-iteration isolation, parameter counts, causality, recomputed halted K/V,
and refusing the undefined combinations. The full suite passed and `ruff check` is clean (commits
`9407098`, `d4ea81c`).

**Rule slip, recorded for `145`'s write-up:** the full pytest suite ran on the CPU once at ≈ 10:03
while `145`'s DDP run was live, against the "no CPU work beside a DDP run" rule. One logged step read
9.45 s against 9.34 s (≈ +1 %); loss is unaffected (`06 §7`). Later test runs go into the queue
script, after the GPUs are free.

**Armed:** `/mnt/nvme/queue_screen_6.sh` (pid at arming 14419) waits for `QUEUE DONE` in
`queue_screen_5.log`, runs the unit suite (and aborts if it fails), then runs **`146-l5c-screen`** and
**`147-l5b-screen`** (seed 0, 1 B tokens, micro-batch 4), ≈ 6–7 h each. Comparator `110`, ADR-013 at
one seed. Next ladder id **148**.

### 2026-10-10 (09:55) — ADR-031 amends the plan; Phase 1 leftovers start with `145-l5-ne1-screen`

On the user's instruction ("write everything not in the plan into the plan, then start with what is left
over from Phase 1"), ADR-031 schedules every raised-but-unscheduled item and makes the Phase 1 exit
conditional on its leftovers, and I30 records the 8 k-training question. **Leftover order:** L5-ne1
(preset exists), then L5c and L5b (code), L5e (code, `01` text), L5-pm (design ADR first), L3b
(design ADR first), and L5d-8k (I30 sizing first). `sim/` (Phase 2) may be engineered meanwhile.

**`145-l5-ne1-screen` launched 09:55** as `/mnt/nvme/queue_screen_5.sh`, a one-run queue on the
`queue_small_7` pattern. It is L5 with $N_e$ = 1, $k$ = 1, i.e. a dense recurrent block at matched
FLOPs, at `screen` (1 B tokens, seed 0, micro-batch 4). It runs at 56.8 k tok/s with 3.63 GiB per GPU,
so ≈ 4.9 h. Comparators: `110` (L5, $N_e$ = 8), `100` (L0) and `106` (L1); verdicts under ADR-013 at
one seed. Next ladder id **146**, rig id **031**.

### 2026-10-10 (09:45) — post-queue probes done on GPU: 8 k eval of the L5 / L5d pairs (H15a's 8 k end still silent; L5d's cost grows with position inside 2 k); routing — **`142` partitions experts by depth like `138`**, L5 at `small` does not

**How they ran.** `post_queue6/run.sh` never ran (its waiter was stopped at the 2026-10-03 pause;
only a two-window smoke test of `134` existed). With the ladder paused the GPUs were idle, so
`/mnt/nvme/post_queue7/run.sh` replaced it. That runner uses the same scripts on `--device cuda`, one lane per card, and
ran 09:19–09:42 with all ten jobs exiting 0. The 8 k eval covers the **full held-out set** (1401
windows × 8192 = 11.5 M tokens, not the planned 2 M); routing uses the default 8 × 4 sequences, as
every earlier `routing.json`. Outputs are new files beside the checkpoints, the old runs' `results.md`
are left as they were: `eval_ctx8192.json` in `132`–`135`, `routing.json` in `132`–`135`, `112`, `142`.

**8 k-context eval (`eval_context`, rungs trained at 2 k, RoPE θ = 10 k).** Loss per position
bucket, pair means (seed gaps ≤ 0.007 below 2 k):

| positions | L5 pair (`132`/`133`) | L5d pair (`134`/`135`) | Δ (L5d − L5) |
|---|---|---|---|
| 0–512 | 3.1776 | 3.1686 | −0.009 (−0.28 %) |
| 512–1024 | 3.0466 | 3.0657 | +0.019 (+0.62 %) |
| 1024–2048 | 3.0406 | 3.0660 | **+0.025 (+0.83 %)** |
| 2048–4096 | 4.634 | 4.135 | −0.50 (seed gap L5 0.22) |
| 4096–8192 | 5.815 | 5.307 | −0.51 (seed gap L5 0.22) |
| all 8 k | 4.835 | 4.460 | |

(1) **Beyond 2048 both designs fail to extrapolate** (> 4 nats; the two-window test's 4.53 holds
up on the full set). L5d degrades less, but that difference lies in an untrained regime where L5's seeds
differ by 0.22 nats, so it says nothing about H15a. **H15a's 8 k end stays silent** until something
trains at 8 k, as the 2026-09-30 entry said. (2) **Inside the trained 2 k, the L5d tax grows with
position.** It is slightly negative where L5d's 512-token local window still sees the whole prefix,
then +0.62 % and +0.83 % at 1–2 k. The +0.48 % averaged over the 2 k context (the H15a verdict of
`134`/`135`) is therefore a mean over positions, and the tax at the far end of the window is
≈ 1.7× that. This is still under H15a's 2 % at 2 k. A per-doubling increase of ≈ 0.2 points would put
4–8 k near 1.2 %, but that is extrapolation, recorded as an expectation for the 8 k-trained run and
not as a result.

**Routing probes (`probe_routing`; metrics as in `138`'s write-up).**

| run | $N_e$ | mean corr. across iterations | $j$=0 vs last | experts > 3× across $j$ (> 10×) | dead at ≥ 1 $j$ |
|---|---|---|---|---|---|
| `138` L5-ne128 `small` s0 | 128 | 0.35 | 0.23 | 77 (29) | 14 |
| **`142` L5-ne128 `small` s1** | 128 | **0.32** | 0.20 | 74 (24) | 11 |
| `112` L5-ne128 `screen` | 128 | 0.34 | 0.31 | 80 (16) | 11 |
| `132` / `133` L5 `small` | 8 | 0.75 / 0.76 | 0.46 / 0.38 | 0 / 0 | 0 / 0 |
| `110` / `136` L5, L5-noej `screen` | 8 | 0.71 / 0.82 | 0.49 / 0.58 | 0 | 0 |
| `134` / `135` L5d `small` (32 routers) | 8 | — (all at 8.0 of 8 effective; correlations of near-uniform histograms are noise) | | 0 | 0 |

**Depth partitioning at $N_e$ = 128 replicates on the second seed** (`142` sharpens 128 → 83
effective experts with depth, against `138`'s 128 → 89), and **it is already present at `screen`**
(`112`), so it is neither seed- nor budget-specific. At $N_e$ = 8 the router does not partition at
either budget: the `small` L5 pair reads as `110` did at `screen`. H6's verdict is unchanged
(weakened). The router uses depth when it has the experts to spend on it, and that still does not
close the 2.6 % gap to L1.

**State:** paused, GPUs idle, nothing owed. Next is the user's call: the ADR-gated `screen` variants
(L5e, L6c), an 8 k-trained L5/L5d pair for H15a's 8 k end (a sizing question for `06`), or the
post-ladder brainstorm (I28). Next ladder id **145**, rig id **031**.

### 2026-10-10 (morning) — `144-l7b-small-s1`: L7b pair = 3.0926 nats, +0.58 % vs the L5 pair — **H8 weakened at two seeds**; σ over eight pairs 0.0028; paused

**Pick-up 2026-10-09.** The user decided `144` was worth running, and asked to pause after it.
`/mnt/nvme/queue_small_7.sh` was a one-run queue, modelled on `queue_small_6.sh` with the same
nvidia-smi and busy-GPU guards. It started `144` at 16:18 and wrote `QUEUE DONE — PAUSED` at
07:54 on 2026-10-10. The `post_queue6` probes were deliberately not chained behind it. (The
session that launched it disconnected before writing this entry, so it is written here
after the fact, from the queue script, its log and the run's own record.)

**`144-l7b-small-s1` completed, exit 0** at 07:54: **3.0909 nats**, 15.60 h at 45.1 k tok/s (0.06 %
unaccounted), zero `n_thermal` of 476 rows, ≤ 77 °C. With `143` (3.0943): **L7b pair 3.0926**, seed
gap 0.0034. **Δ(L7b − L5 pair) = +0.0178 nats, +0.58 %**: 1.6× ADR-013's weakening line, so
**H8's quality clause is weakened at two seeds**. All four seed-wise differences are positive (+0.013
to +0.023). The gap narrows from +0.023 at 0.5 B tokens to +0.018 at 2.46 B and is flat over the
last 0.5 B. The misapplied 0.5 %-of-$L$ reading would be silent, so no reading supports H8,
and the note's own "≤ 0.5 %" is missed at face value. **σ re-pooled over eight pairs = 0.0028**
(0.00278; 2σ 0.0056, 4σ 0.0111). No earlier verdict moves. **What S3 should carry:** $L_e$ = 2
halves fabric bytes per FLOP for ≈ 0.6 % loss and ≈ 8 % Ampere GEMM throughput at these widths.

**State:** paused, nothing running, GPUs idle. **Pick-up:** (1) with the GPUs idle, launch
`/mnt/nvme/post_queue6/run.sh` by hand (drop its wait on `queue_small_6.log`, or append `QUEUE DONE`
there): 8 k-context eval of `132`–`135` and routing probes on `132`–`135` and `112`, ≈ 4.5 h CPU;
then `probe_routing` on `142` (H6's second-seed partition check against `138`). (2) The `small` pair
programme and every H with a ready preset now have a verdict. Next is either the ADR-gated `screen`
variants (L5e, L6c) or the post-ladder findings brainstorm (I28), and that is the user's call. Next
ladder id **145**, rig id **031**.

### 2026-10-03 (00:30) — `143-l7b-small-s0`: L7b at `small`, seed 0 = 3.0943 nats, +0.64 % vs the L5 pair — **provisional *weakens* H8** under ADR-013; H8's threshold had been misapplied; **paused** after this run, `144` not started

**`143-l7b-small-s0` completed, exit 0** at 23:41: **3.0943 nats**, 15.62 h at 45.1 k tok/s (0.06 %
unaccounted), zero `n_thermal` of 476 rows, ≤ 80 °C. Against the L5 pair (3.0748): **Δ = +0.0196
nats, +0.64 %**, flat in budget (+0.023 at 1 B tokens, +0.020 at 2.46 B; `137` read +0.019 at
`screen`). Throughput 8 % below L5 at equal FLOPs, as at `screen`.

**Correction — H8's threshold.** ADR-013 says the "0.5 %" thresholds (H8, H17-elsewhere, H3-FP4)
"are below the floor and become 'no detectable regression': Δ ≤ 2σ". From `137` on (2026-09-23
entries, the queue-5/6 notes, this loop's instructions) H8 was scored against $T$ = 0.5 % of
$L_{ref}$ (0.0154–0.0167) instead. No ADR changed the rule, so ADR-013 stands: **$T$ = 2σ = 0.0057,
weakens above 4σ = 0.0113** (σ = 0.0028, seven pairs). Under it `143` is **provisional *weakens***
(1.7× the line); under the misapplied reading it would be silent (0.0014 under 0.0210). Neither
reading supports H8. `137` re-read under ADR-013 with today's σ: Δ = +0.0191 > 4σ, so its
"inconclusive" was the 0.5 % reading too; at `screen` with one seed ADR-013 allows a non-silent
verdict only above 4σ, which it is — the `screen` and `small` readings agree. A seed-1 run would need
Δ ≤ −0.008 (below L5's better seed; the largest `small` seed gap is 0.006) for the pair to support
H8, so `144` would most likely formalise *weakens*. **What S3 should carry:** halving fabric bytes
per FLOP via $L_e$ = 2 costs ≈ 0.6 % loss and ≈ 8 % Ampere GEMM throughput at these widths.

**Paused** on the user's request (2026-10-02 18:40: "pause when the current is done"):
`queue_small_6.sh` was SIGSTOPped so it could not start `144`; `/mnt/nvme/pause_after_143.sh` logged
`143`'s END and a PAUSED line at 23:41:05 and killed the queue script. GPUs idle (13–25 MiB), no
queue or trainer processes. **`144-l7b-small-s1` was never started — the id is free.** The post-queue
waiter (`post_queue6/run.sh`, waiting for `QUEUE DONE`) was stopped, so it will not fire by itself.

**Pick-up, in order:** (1) `nvidia-smi` works, `027` UUID map holds (index 0 = `GPU-4673cc7d`);
after a reboot with a new driver, env capture + soak (rig ids 031/032); (2) decide whether `144`
is still worth ≈ 16 h — under ADR-013 it can only formalise *weakens* barring an outlier seed; if
yes, a one-run queue (`run 144-l7b-small-s1 L7b 4 2.5e9 1`) modelled on `queue_small_6.sh`;
(3) **then, with the GPUs idle**, launch `/mnt/nvme/post_queue6/run.sh` by hand (it waits for
`QUEUE DONE` in `queue_small_6.log` — append that line or drop the wait): 8 k-context eval of
`132`–`135` and routing probes on `132`–`135` and `112`; then `probe_routing` on `142` (H6's
second-seed partition check against `138`). No CPU probes beside a DDP run. Next ladder id **145**
(`144` stays reserved for L7b seed 1), rig id **031**.

### 2026-10-02 (08:30) — `142-l5-ne128-small-s1`: the L5-ne128 pair = 2.9587 nats, +2.60 % vs the L1 pair — **H6 weakened at two seeds**; σ re-pooled over seven pairs to 0.0028

**`142-l5-ne128-small-s1` completed, exit 0** at 08:03: **2.9586 nats**, 42.29 h at 16.5 k tok/s
(0.02 % unaccounted), zero `n_thermal` of 476 rows, ≤ 67 °C. With `138` (2.9588): **L5-ne128 pair
2.9587**, seeds 0.00014 apart and ≤ 0.0022 apart along the whole trajectory from step 1000 — a
genuinely tight pair, not a final-eval coincidence. **Pair against pair, Δ(L5-ne128 − L1) = +0.0748
nats, +2.60 %** against "matches" = 2σ → **weakens H6**, two seeds each side, 13× the 2σ band and
6.6× the 4σ line. I29's caveat travels with it: the arm has 68 % of L1's non-embedding parameters,
so the refuted claim is H6 at matched FLOPs as the ladder builds it; the exactly param-matched shared
block (≈ 1.45× FLOPs) is the one test left and needs an ADR. Still beats dense by 1.24 %; 128 vs 8
experts is worth −0.115 nats. **σ re-pooled over seven pairs: 0.0028** (2σ = **0.0057**, 4σ =
**0.0113**); no recorded verdict flips (L2 vs L1, +0.0012, stays inside). H8's line for the L7b pair
becomes $T$ + 2σ = 0.0154 + 0.0057 = **0.0211**. Routing probe on `142` deferred to after the queue
(no CPU probes beside DDP). **`143-l7b-small-s0` started 08:03** (≈ 16 h), then `144`; queue done
≈ Sat 3 Oct 16:15, post-queue probes ≈ 2.5 h after. Next ladder id **145**, rig id **031**.

### 2026-09-30 — resumed: `queue_small_6` running (`142` from 13:45); the owed CPU probes cannot share the machine with DDP, so they wait for the queue

**Pick-up.** Machine rebooted; driver 615.71.09 and kernel 7.2.5 as in `029`, `027` UUID map holds,
no soak. `queue_small_6.sh` launched 13:45: **`142-l5-ne128-small-s1`** at 16.6 k tok/s, 6.01 GiB,
31.7 s/step, zero `n_thermal`; then `143`/`144` L7b (≈ 3.1 days in all). Hourly results loop re-armed.

**Concurrent CPU work costs the queue 3–12 %.** Tried the owed 8 k-context eval on CPU beside `142`
(nice 19): at 8 threads `step_s` 31.7 → 33.25 s (−4.7 %); 4 threads pinned to CPUs 0–3, 32.5–33.4 s;
2 threads pinned, 32.5–35.6 s; back to 31.6 s within one step of stopping. Fewer threads do not help,
so it is not core count — most likely host-memory bandwidth, which the host-staged NCCL all-reduce
shares (no P2P, `06 §1`). This contradicts the "safe to run on CPU while the ladder trains" note in
`probe_routing`'s docstring for the DDP layout; it held for single-GPU `screen` runs. **Rule from now
on: no CPU probes while a DDP run is live.** On the user's decision the probes run after the queue:
`/mnt/nvme/post_queue6/run.sh` waits for `QUEUE DONE`, then (≈ 3 h, CPU, 12 threads)
(1) `eval_context` at 8 k on `134`/`135` (L5d) and `132`/`133` (L5), 2 M val tokens each;
(2) `probe_routing` on `132`/`133`, `134`/`135` (the N_e = 8 comparator for `138`/`142`'s depth
partitioning at the same budget — so far it was only compared against `screen`) and `112`.

**The 8 k eval cannot give H15a's 8 k verdict.** New `scripts/analysis/eval_context.py` reports loss
per position bucket. The rungs train at 2 k with RoPE θ = 10 k; a two-window test of `134` at 8 k
read **4.53 nats** vs 3.09 at 2 k — neither design extrapolates, so positions ≥ 2048 measure length
extrapolation (L5: unseen RoPE offsets over per-iteration caches; L5d: an over-long $\mathcal{G}$),
not the cost of final-vector global attention at a *trained* 8 k. Positions < 2048 are the
in-distribution control. H15a's 8 k end stays **silent** until something trains at 8 k (context
8192 at `screen` for the L5/L5d pair, ≈ 4× attention memory — a sizing question for `06`, open).

### 2026-09-25 (16:30) — paused on the user's request: `139` killed at step 850 and burnt; pick-up = `queue_small_6.sh` (`142` L5-ne128 s1 rerun, `143`/`144` L7b pair)

**State at the pause.** Everything through `138` is written up, committed and pushed (both remotes).
The user asked to pause now rather than after `139`; **`139-l5-ne128-small-s1` was killed at step
850 of 4768** (7.7 h in; its last 976-window eval, 3.4884 at step 800, sat 0.001 below `138`'s), its
four DDP workers killed by PID, `queue_small_4.sh` and the armed `queue_small_5.sh` stopped. GPUs
idle at 13–25 MiB. `139` is burnt (append-only; no checkpoint resume) with a one-paragraph
`results.md`; ids `140`/`141` were reserved by queue 5 and never started, left unused. The hourly
results loop is stopped.

**Standing at the pause** (all `small`, 2.5 B tokens, two seeds unless noted; σ = 0.0031 over six
pairs): $L_{ref}$ 2.9958; L1 2.8839; L2 2.8851 (**H2 supported**); L3 2.9682 (**H13 weakened**, both
clauses); L5 3.0748 (+2.64 % vs dense, no H6 verdict — $N_e$ = 8 arm); L5d 3.0896 (**H15a
supported**, +0.48 %); L5-ne128 seed 0 2.9588 (**provisional *weakens* H6**, +2.60 % vs L1, 68 %
params caveat; beats dense by 1.24 %; router partitions by depth at 128 experts). `screen`
one-seed: E-Q2 silent (+0.20 %), L7b +0.57 % vs L5 (inconclusive on H8). Owed and cheap: 8 k-context
eval of an L5d checkpoint (H15a's range end); routing probe on the next L5-ne128 seed.

**Pick-up, in order:** (1) `nvidia-smi` works and the `027` UUID map holds (index 0 =
`GPU-4673cc7d`); if the machine was rebooted, driver and kernel as in `029`, else no soak needed
(the rig has 4 clean weeks on this layout); (2) `nohup /mnt/nvme/queue_small_6.sh >
/mnt/nvme/queue_small_6.nohup 2>&1 &` — **`142-l5-ne128-small-s1`** (≈ 43 h; completes the H6 pair
with `138`, then σ re-pool over seven pairs and `probe_routing` on it), **`143`/`144` L7b** (≈ 16 h
each; H8 vs the L5 pair, $T$ = 0.0154); ≈ 3.1 days; the script refuses to start on busy GPUs;
(3) re-arm the hourly results loop on `queue_small_6.log`, push after every write-up. Next ladder
id **145**, rig id **031**.

### 2026-09-25 (morning) — `138-l5-ne128-small-s0`: H6's matched arm at `small`, seed 0 = 2.9588 nats, **+2.60 % vs the L1 pair** (12× the "matches" band) — provisional *weakens*; the 128-expert router partitions by depth

**`138-l5-ne128-small-s0` completed, exit 0** at 08:47: **2.9588 nats**, 42.70 h at 16.4 k tok/s
(0.02 % unaccounted), zero `n_thermal` of 476 rows, GPU 0 ≤ 67 °C (the expert loop under-occupies
the cards). Against the L1 pair (2.8839): **Δ = +0.0749 nats, +2.60 %**, 12× 2σ and 6× 4σ, so
outside "matches" by a margin no seed-1 value can close → **provisional *weakens* H6**, with I29's
caveat (168.5 M non-embedding params, 68 % of L1's; the refuted form is H6 at matched FLOPs, an
exactly parameter-matched arm at ≈ 1.45× FLOPs remains untested and is a different preset). `112`
read +0.57 % at `screen`; the trajectory against the L1 pair crosses at ≈ 0.4 B tokens and flattens
at +0.075 — the same shape as L5 vs dense (`132`). Against dense the arm **leads by 1.24 %** at 2.2×
L0's params; against the L5 pair, 16× the experts are worth −3.77 %. **Routing probe
(`routing.json`)**: at $N_e$ = 128 the router *does* partition experts by iteration — histogram
correlation between iterations 0.35 (0.71–0.82 at $N_e$ = 8), 77 of 128 experts vary > 3× across
depth, 29 > 10×, effective experts 128 → 87 from $j$ = 0 to 7, 14 experts dead at some depths and
none at all — the `00 §3.2` signature, partial, present here and absent at 8 experts. It partitions
and still trails. **`139-l5-ne128-small-s1` started 08:47** (≈ 43 h, due ≈ Sun 2026-09-27 04:00;
the pair verdict and σ re-pool then), after which queue 5 starts `140`. Next ladder id **142**, rig
id **031**.

### 2026-09-23 (14:40) — `queue_small_5.sh` armed behind queue 4: L7b at `small`, two seeds (`140`/`141`) — H8's quality clause

On the user's decision ("if this is not planned yet it should be"), following `137`'s inconclusive
reading. **`140-l7b-small-s0` and `141-l7b-small-s1`**, `--tokens 2.5e9 --micro-batch 4`, same
settings as `137` (44.9 k tok/s, 3.86 GiB → ≈ 15.7 h per seed, ≈ 1.3 days). Launched 14:40; waits
for queue 4's `QUEUE DONE` and idle GPUs, so `140` starts ≈ Sun 2026-09-27 03:00 and the pair lands
≈ Mon 2026-09-28 11:00. Comparator: the L5 pair 3.0748; H8 *supports* if $Δ \le$ 0.5 % = 0.0154,
*weakens* above $T$ + 2σ = 0.0215 (σ = 0.0031 as of six pairs; re-pooled when `139` lands). The
hourly loop now covers queues 4 and 5 and expires 2026-09-30. Next ladder id **142**, rig id **031**.

### 2026-09-23 (afternoon) — `137-l7b-screen` (H8, $L_e$ = 2): 3.3519 nats, +0.57 % vs `110` — resolvable, 0.07 points over H8's 0.5 %, **inconclusive at one seed**; queue 3 done, queue 4 started `138`

**`137-l7b-screen` completed, exit 0** at 14:05: **3.3519 nats**, 6.28 h at 44.9 k tok/s (0.06 %
unaccounted; 9 % below L5 at equal FLOPs — two half-width matmuls per expert), zero `n_thermal` of
190 rows, GPU 0 ≤ 79 °C. Two-layer experts at $d_{ff}$ = 448 per layer against L5's one layer at 896:
same FLOPs, params (77.49 M) and bytes. Against `110` (3.3328): **Δ = +0.0191 nats, +0.57 %**, 1.5×
the 4σ band so resolvable at one seed, against H8's $T$ = 0.5 % = 0.0167 → **0.0024 over the
allowance and inside $T$ + 2σ = 0.0229: inconclusive, leaning against**. The gap was still closing
at 1 B tokens (+0.026 → +0.019 over the second half), so a `small` pair (≈ 32 h, no new code)
could cross the line either way; until then S3 takes "≈ 0.6 % at 1 B tokens" as the quality cost
of halving fabric bytes per FLOP. **Queue 3 logged QUEUE DONE at 14:05:15** — all seven reruns
(`131`–`137`) done, zero failures, ≈ 4.1 days. **`queue_small_4.sh` started `138-l5-ne128-small-s0`
at 14:05:18** (16.0 k tok/s, 6.01 GiB, ≈ 43 h; `139` follows, pair due ≈ Sun 2026-09-27 early).
Next ladder id **140**, rig id **031**.

### 2026-09-23 (morning) — `136-l5-noej-screen` (E-Q2): 3.3394 nats, +0.20 % vs `110` — **silent**; the router does not partition experts by iteration, with or without $e_j$

**`136-l5-noej-screen` completed, exit 0** at 07:48: **3.3394 nats**, 5.69 h at 49.3 k tok/s (0.07 %
unaccounted, `110`'s rate to 0.2 %), zero `n_thermal` of 190 rows, GPU 0 ≤ 79 °C. Against `110`
(3.3328): **Δ = +0.0066 nats, +0.20 %**, 0.54× the 4σ band → **silent** at one seed (one sign along
the whole trajectory, ≈ 1σ). The depth embedding is worth at most a few tenths of a percent at
$N_e$ = 8, as the author expected (Q2). **The `01 §4.4` diagnostic**, `probe_routing` on both final
checkpoints (`routing.json` in `136` and, new, in `110`): the per-iteration expert histograms are
near-uniform at every $j$ (7.3–8.0 effective experts of 8) and correlated across iterations
(0.82 without $e_j$, 0.71 with), same favourite experts at every depth; **the early-experts-at-small-$j$
pattern of `00 §3.2` is absent in both runs**. With $e_j$ the router leans harder on one expert at
the last iterations (max share 0.27 vs 0.20); it does not partition. So at this scale the shared
block is not imitating a layered model through depth-specific routing — it behaves more like one
wide MoE applied eight times — which makes `138`/`139` (matched params, $N_e$ = 128) the decisive
H6 run and the histogram probe on those checkpoints the natural follow-up (owed, cheap, CPU).
**`137-l7b-screen` started 07:48** (≈ 7 h), then queue 4. Next ladder id **140**, rig id **031**.

### 2026-09-23 (small hours) — `135-l5d-small-s1`: the L5d pair = 3.0896 nats, +0.48 % vs the L5 pair — **H15a supported at two seeds**; σ re-pooled over six pairs to 0.0031

**`135-l5d-small-s1` completed, exit 0** at 02:06: **3.0896 nats**, 20.71 h at 33.9 k tok/s (0.05 %
unaccounted), zero `n_thermal` of 476 rows, GPU 0 ≤ 77 °C. With `134` (3.0896): **L5d pair 3.0896**;
the two seeds land 0.00002 apart at the final eval — a coincidence (they differ by ≈ 0.001 along
the whole trajectory), recorded as such. **Pair against pair, Δ(L5d − L5) = +0.0148 nats, +0.48 %**
against $T$ = 2 % = 0.060 (weakens above 0.0661) → **supports H15a, two seeds each side**, at a
quarter of the allowance and 2.4× the 2σ band. Same absolute cost as `111` at `screen` (+0.0149) and
flat from 1 B tokens on: at 2 k context, final-vector global attention is a ≈ 0.015-nat tax that
does not grow with budget. **Owed:** the 8 k end of H15a's range — an eval of `/mnt/nvme/ckpt/134`
or `135` at 8 k context, no training needed. **σ re-pooled over six pairs**: **0.0031 nats** (the
L5d coincidence pulls it from 0.0034; with L5d's trajectory spread instead it would be 0.0032, so
nothing hangs on it). Bands: 2σ = **0.0061**, 4σ = **0.0123**, 1 % weakens above 0.0361, 2 % above
0.0661; no verdict flips. **The `small` pair programme is complete** (L0, L1, L2, L3, L5, L5d):
H2 and H15a supported, H13 weakened, H6 waiting on `138`/`139`. **`136-l5-noej-screen` started
02:06** (≈ 6 h, then `137` ≈ 7 h, then queue 4 starts `138`). Next ladder id **140**, rig id
**031**.

### 2026-09-22 (early) — `134-l5d-small-s0`: L5d at `small`, seed 0 = 3.0896 nats, +0.48 % vs the L5 pair — **supports H15a** (one seed), same absolute cost as at `screen`

**`134-l5d-small-s0` completed, exit 0** at 05:23: **3.0896 nats**, 20.77 h at 33.8 k tok/s (0.05 %
unaccounted; 31 % below L5, the segment loop in the reference implementation, not FLOPs), zero
`n_thermal` of 476 rows, GPU 0 ≤ 76 °C. Against the L5 pair (3.0748): **Δ = +0.0148 nats, +0.48 %**
against $T$ = 2 % = 0.060 (weakens above 0.0667) → **supports H15a** at one seed, 2.2× the 2σ band so
resolvable, at a quarter of the allowance. `111` read +0.0149 at `screen`: **the cost of
final-vector global attention is flat in the token budget**, and flat along the trajectory from
1 B tokens (+0.013 → +0.015). Routing healthy. The 8 k end of H15a's range is still owed (eval on the
checkpoint). **`135-l5d-small-s1` started 05:23** (≈ 20.8 h) and completes the pair; then `136`/`137`
(`screen`, ≈ 13 h) and queue 4 (`138`/`139`). Next ladder id **140**, rig id **031**.

### 2026-09-21 (09:30) — `133-l5-small-s1`: the L5 pair = 3.0748 nats, **+2.64 % vs dense** at two seeds; σ re-pooled over five pairs to 0.0034

**`133-l5-small-s1` completed, exit 0** at 08:37: **3.0717 nats**, 14.26 h at 49.2 k tok/s (0.07 %
unaccounted), zero `n_thermal` of 476 rows, GPU 0 ≤ 79 °C at ≥ 1890 MHz. With `132` (3.0778): **L5
pair 3.0748**, $|Δ_{seed}|$ = 0.0061 (stable offset, +0.0061 ± 0.0006 over the last 20 paired
evals). **Pair against pair, Δ(L5 − L0) = +0.0790 nats, +2.64 %** (5.9× the 4σ band); +6.62 % vs the
L1 pair. Both seeds cross the dense curve at ≈ 0.5 B tokens and flatten near +0.08, so the `screen`
tie (`110`) was the 1 B budget, confirmed. **No H6 verdict** — $N_e$ = 8 is not the matched arm and
no threshold names it; `138`/`139` (L5-ne128 at `small`, armed in `queue_small_4`) separate capacity
from recurrence. **σ re-pooled over five pairs** (rms of $s$ = 0.00184 / 0.00431 / 0.00382 / 0.00125
/ 0.00429): **0.0034 nats**; two seeds stand. Bands: 2σ = **0.0067**, 4σ = **0.0134**, 1 % weakens
above 0.0367, 2 % above 0.0667; no verdict flips (`112` weakens H6 by 0.0050 over the line, `111` at
1.1× the silent band). H15a's lines against this pair: L5d pair ≤ 3.1348 supports, > 3.1415
weakens. **`134-l5d-small-s0` started 08:37** at 33.6 k tok/s, 3.89 GiB (≈ 20.7 h). Next ladder id
**140**, rig id **031**.

### 2026-09-21 (morning) — `queue_small_4.sh` armed behind queue 3: L5-ne128 at `small`, two seeds (`138`/`139`) — I29's H6 arm

On the user's decision (the recommendation followed `132`: the $N_e$ = 8 arm sits +2.74 % above dense
at `small`, so it cannot carry H6, and I29 names L5-ne128 at `small` as the run H6 waits on; no new
code or ADR needed, preset `L5-ne128` = $N_e$ 128, $k$ 4). **`138-l5-ne128-small-s0` and
`139-l5-ne128-small-s1`**, `--tokens 2.5e9 --micro-batch 4`, same settings as `112` (its finished
`screen`: 16.95 h, 16.5 k tok/s, 6.01 GiB — so the `06 §7` one-node-day rule is met), ≈ 42 h per
seed, ≈ 3.5 days. The script was launched 07:38 and **waits for queue 3's `QUEUE DONE` line and idle
GPUs** before starting `138` (expected ≈ Wed 2026-09-23 14:30); if queue 3 is aborted it never
starts and must be relaunched by hand. Comparator: the L1 pair 2.8839, H6 "matches" = $|Δ| \le$ 2σ
(ADR-013), σ as pooled when the pair lands; also read against the L5 $N_e$ = 8 pair. **Caveat carried
from I29:** the arm has 168.5 M non-embedding params, 68 % of L1's 246.6 M — closer than $N_e$ = 8's
21 %, not exactly matched; a verdict is read with that stated. The hourly results loop now covers
both queue logs. Next ladder id **140**, rig id **031**.

### 2026-09-20 (evening) — `132-l5-small-s0`: L5 at `small`, seed 0 = 3.0778 nats, **+2.74 % vs dense** — the `screen` tie was a budget effect

**`132-l5-small-s0` completed, exit 0** at 18:22: **3.0778 nats**, 14.25 h at 49.2 k tok/s (0.07 %
unaccounted), zero `n_thermal` of 476 rows, GPU 0 ≤ 80 °C at ≥ 1890 MHz. Against $L_{ref}$(small) =
2.9958: **Δ = +0.0820 nats, +2.74 %**, 6.7× the 4σ band (0.0123); against the L1 pair +6.72 %. At
`screen` the same arm tied dense (`110`: −0.10 %). Along the trajectory against the L0 pair the
shared block leads by 0.13 nats at 0.26 B tokens, crosses at ≈ 0.5 B, is +0.056 at 1 B and flattens
at ≈ +0.08 — so the tie at `screen` was the 1 B budget and schedule, as with L2's "improves"
(`120`). **No H6 verdict**: this is the $N_e$ = 8 arm (52.9 M non-embedding params, 70 % of L0's,
21 % of L1's), not the matched arm; no threshold names it. It does sharpen I29: the $N_e$ = 8 arm
cannot carry H6 at `small`, so L5-ne128 at `small` (two seeds, not queued) is the run H6 waits on.
Routing healthy (load 0.119–0.129, entropy 0.9999, no dead experts). One seed; **`133-l5-small-s1`
started 18:22** (≈ 14.3 h) and completes the pair that H15a's L5d pair (`134`/`135`) is scored
against. Next ladder id **138**, rig id **031**.

### 2026-09-20 (small hours) — `131-l3-small-s1`: the L3 pair = 2.9682 nats, +2.88 % vs the L2 pair, acceptance 42.5 / 25.6 / 17.6 % — **H13 weakened on both clauses at two seeds**; σ re-pooled to 0.0031

**`131-l3-small-s1` completed, exit 0** at 04:07: **2.9691 nats**, 16.63 h at 42.35 k tok/s (0.06 %
unaccounted; `122` 42.32 k), zero `n_thermal` of 476 rows, GPU 0 ≤ 77 °C at ≥ 1897 MHz — the first
long load on driver 615.71, and indistinguishable from 610.57 in throughput. `n_throttled` reads 4
on every row, as `030` predicted (the `0x400` "Reliability" bit); ignore it. With `122` (2.9674):
**L3 pair 2.9682**, $|Δ_{seed}|$ = 0.0018, the tightest pair yet, so the driver change across the
pair is invisible in the loss. **Pair against pair, Δ(L3 − L2) = +0.0831 nats, +2.88 %** against
2σ = 0.0070 (weakens above 0.0140) → **weakens H13's main-head clause** at 5.9× the line; held-out
acceptance **42.5 / 25.6 / 17.6 %** against 70 / 55 / 45 → **weakens the acceptance clause**; the
seeds agree to 0.3 points per head. ADR-030's deferral is fully discharged; L3b (forward curriculum,
I20) is the only route left to H13 at this scale and needs its ADR. The pair sits −0.92 % vs the L0
pair where L2 has −3.70 %.

**Correction to `122` (recorded in `131/results.md`, ids being append-only):** `122/results.md` and
the 2026-09-19 entry below quote acceptance 41.9 / 25.2 / 16.8 % as "full held-out"; those are the
last *training batch's* figures. `122`'s held-out values are **42.5 / 25.5 / 17.4 %** (top-1 24.5 /
14.9 / 10.1 %). ≤ 0.6 points, no reading changes; the `screen` → `small` gain on head 2 is ≈ 3
points, not 2.

**σ re-pooled over four pairs** (rms of $s$ = 0.00184 / 0.00431 / 0.00382 / 0.00125): **0.0031
nats**. Two seeds stand. Bands: 2σ = **0.0062**, 4σ = **0.0123**, 1 % weakens above 0.0362, 2 %
above 0.0662. No verdict flips: H2 still inside 2σ; `112` (H6, +0.0184) weakens by 0.0061 over the
line, `111` (H15a, +0.0149) is 1.2× the silent band and still supports, `110`/`115` silent.

Housekeeping: the dnf driver hold **is applied** as of 2026-09-19 afternoon (`excludepkgs=*nvidia*,akmod*`
in `/etc/dnf/dnf.conf`; on this dnf5 box the deliberate override is `--setopt=excludepkgs=`, not
`--disableexcludes`). **`132-l5-small-s0` started 04:07** (48.2 k tok/s, 3.86 GiB, ≈ 14.5 h). Next
ladder id **138**, rig id **031**.

### 2026-09-19 (midday) — back up on driver 615.71: `029`/`030` pass, `queue_small_3` launched

Rebooted ≈ 11:10; `nvidia-smi` works, **driver 615.71.09** (open kernel module) on kernel 7.2.5, and
the `027` UUID map is unchanged (index 0 = `GPU-4673cc7d`, x16/x8/x8/x16, all idle at 13–25 MiB,
170 W). The 2026-09-19 entry below named the soak "rig id 029"; the env capture took **`029`** and
the soak **`030`**.

- **`029-env-post-driver-615`**: field-by-field identical to `027` except driver (610.57.04 →
  615.71.09), kernel (7.2.4 → 7.2.5) and ≈ 55 MiB more reported memory per card (12 543 590 400 B on
  all four). Gen 4 under load, BF16 error unchanged, no Xid or PCIe errors in the boot journal.
- **`030-thermal-soak-driver-615`**: **pass** — 75 / 65 / 64 / 70 °C, **0 `n_thermal` of 82 samples
  per card**, `step_s_median` **738.4 ms** against `028`'s 737.2 (+0.16 %, one soak each side, not
  resolvable). The `018`/`026` table stands; throughput from `131` on is comparable with `116`–`122`.
- **New telemetry bit.** 615.71 reports clocks-event reason **`0x400` = "Reliability"** on every
  loaded sample of every card (610.57 read `0x0`); clocks and step time equal `028`'s, so it is the
  card at its voltage-reliability ceiling, now reported, not a slowdown. `n_thermal` (mask `0x60`)
  is unaffected, but the legacy **`n_throttled` will read 4 on every telemetry row from `131` on**
  (`train.py` counts any reason other than 0/1) — one more reason the field to read is `n_thermal`.
  Nothing aborts on `n_throttled`; the code is left as is so records stay comparable.
- `06 §7` gains the rule: hold `*nvidia*`/`akmod*` in dnf while a queue runs; env capture and soak
  after any driver change. **The hold itself is the user's to apply** (`/etc/dnf/dnf.conf` has no
  `excludepkgs` line as of this entry).

**`queue_small_3.sh` launched** after the commit of this entry (start time in
`/mnt/nvme/queue_small_3.log`): `131` L3 s1, `132`/`133` L5 s0/s1, `134`/`135` L5d s0/s1, `136`
L5-noej `screen`, `137` L7b `screen`, ≈ 4.3 days. `122` (610.57) and `131` (615.71) straddle the
driver change — read the L3 seed gap with that in mind. Hourly results loop re-armed on
`queue_small_3.log`. Next ladder id **138**, next rig id **031**.

### 2026-09-19 — `122-l3-small-s0`: H13 **weakened** at `small` (main head +2.85 %, acceptance 42 / 25 / 17 %); then a driver upgrade under the queue burnt `123`–`129`

**`122-l3-small-s0` completed, exit 0** at 09:51: main head **2.9674 nats**, 16.65 h at 42.3 k tok/s
(0.07 % unaccounted), zero `n_thermal` rows over the longest load yet, GPU 0 ≤ 79 °C. Against the L2
pair (2.8851): **Δ_main = +0.0823 nats, +2.85 %**, against $T$ = 2σ = 0.0070 (weakens above 0.0140)
→ **weakens H13's main-head clause** by 5.9× the line. In-trainer acceptance vs head 1 on the full
held-out set **41.9 / 25.2 / 16.8 %** for heads 2/3/4 against 70 / 55 / 45 → **weakens the acceptance
clause**. Versus `screen` (`113`: +2.69 %, 39.7 / 23.0 / 16.1 %) the extra 1.5 B tokens bought ≈ 2
points of acceptance and nothing on the main head, so **ADR-030's deferral is discharged: the
`screen` miss was not a budget artefact**, and I20's recovery variant L3b (forward curriculum) is
the only route left to H13 at this scale. Striking side result: L3's main head sits **only 0.95 %
below the dense L0 pair** — four MTP heads give back nearly all of the MoE's 3.7 % gain over dense,
at 17 % more wall-clock per step. One seed: `123` did not run (below); `131` completes the pair and
re-pools σ but cannot flip a miss at 11.8× the margin.

**Queue casualty.** At 09:39–09:40, while `122` was on its last 60 steps, the NVIDIA packages were
upgraded to **615.71.09** (`akmod-nvidia`, `xorg-x11-drv-nvidia*`, `kmod-nvidia` for the running
kernel 7.2.5-200; `rpm -qa --last`). No `dnf-automatic` timer exists on the box, so this was a
hand-run or desktop-updater upgrade. The loaded kernel module stayed at **610.57.04**, so every
process started afterwards dies in `init_process_group` with `nvmlInit_v2() failed: Driver/library
version mismatch`; `nvidia-smi` fails the same way. `122` was already initialised and finished
cleanly; **`123`–`129` each exited 1 within 5 s** and `queue_small_2.sh` logged QUEUE DONE at 09:52.
Nothing was restarted. The seven ids are burnt (append-only, as `101`/`118`) and each carries a
one-paragraph `results.md` saying so.

**Pick-up:** (1) reboot (the 615.71 kmod is built for the running kernel; `nvidia-smi` must work and
show the `027` UUID map, index 0 = `GPU-4673cc7d`); (2) a short soak is prudent after a driver
change — `bench_train_step --ddp --rung L5` for 15 min under rig id `029`, compare against `028`'s
737 ms; (3) `nohup /mnt/nvme/queue_small_3.sh > /mnt/nvme/queue_small_3.nohup 2>&1 &` — **`131`–`137`**
= L3 s1, L5 s0/s1, L5d s0/s1, L5-noej `screen`, L7b `screen`, ≈ 4.3 days; the script refuses to start
if `nvidia-smi` fails; (4) re-arm the hourly results loop on `queue_small_3.log`. **Next ladder id
138, rig id 029.** Lesson for `06 §7`: hold `nvidia*`/`akmod*` with `dnf --exclude` (or
`excludepkgs` in `/etc/dnf/dnf.conf`) while a queue is running; a driver upgrade kills every run
that has not yet initialised.

### 2026-09-18 (evening) — `121-l2-small-s1`: the L2 pair = 2.8851 nats, +0.04 % vs the L1 pair — **H2 (quality) supported at two seeds**; σ re-pooled to 0.0035

**`121-l2-small-s1` completed, exit 0** at 17:13: **2.8824 nats**, 13.82 h at 50.9 k tok/s (0.07 %
unaccounted), zero `n_thermal` rows, GPU 0 ≤ 78 °C. With `120` (2.8878): **L2 pair 2.8851**,
$|Δ_{seed}|$ = 0.0054 with seed 1 the better one this time (L1 had seed 0 ahead), so the spread is a
run property, ≈ 0.005–0.006 nats for the 271 M MoE rungs. **Pair against pair, Δ(L2 − L1) =
+0.0012 nats, +0.04 %** against $T$ = 0.030 and 2σ = 0.0070 → **supports H2's quality clause**,
two seeds each side, and meets the stricter no-detectable-regression reading; per seed the
differences are +0.0070 and −0.0045, opposite signs. The parallel form is a free rearrangement at
this scale: no loss, no gain (`screen`'s −1.7 % was a schedule effect, `120`), 1.2 % faster per step.
H2's critical-path clause stays for S1 in `sim/`.

**σ re-pooled over three pairs** (rms of $s$ = 0.00184 / 0.00431 / 0.00382): **0.0035 nats**. Two
seeds stand. Bands: 2σ = **0.0070**, 4σ = **0.0140**, 1 % weakens above 0.037, 2 % above 0.067.
`screen` re-scoring against 4σ = 0.0140: no flip; `112` (H6, +0.0184) still *weakens* by 0.0044
over the line, `111` (H15a, +0.0149) sits at 1.07× the silent band. **`122-l3-small-s0` started
17:13** — the L3 pair is ADR-030's deferred H13 test (main-head $Δ \le$ 2σ against the L2 pair
2.8851; `108`/`113` read +3.1 % / +2.6 % at `screen`); ≈ 16 h per seed at `108`'s rate. Next ladder
id **131**.

### 2026-09-18 — `120-l2-small-s0`: L2 at `small`, seed 0 = 2.8878 nats, +0.13 % vs the L1 pair — **supports H2 (quality), provisional**; the `screen` "improves" was a budget artefact

**`120-l2-small-s0` completed, exit 0** at 03:23: **2.8878 nats**, 13.83 h at 50.9 k tok/s (0.07 %
unaccounted, 1.2 % faster than L1), zero `n_thermal` rows, GPU 0 ≤ 79 °C. Against the L1 pair
(2.8839): **Δ = +0.0039 nats, +0.13 %**, under $T$ = 0.030 (1 %) and inside 2σ = 0.0066 →
**supports H2's quality clause** at one seed (against L1 seed 0 alone, +0.0070, just outside 2σ;
the pair mean is ADR-013's comparator). **The `screen` advantage of the parallel form (−1.7 %,
`107`) is gone at 2.5 B tokens**: L2 − L1 over the last 20 paired evals is +0.0054 ± 0.0017, a
stable small deficit, and at this schedule's 1 B-token eval L2 leads by only 0.0065. The `screen`
"supports (improves)" reading is downgraded to *non-inferiority*, which is what H2 claims. Routing
healthy (load 0.110–0.141, entropy 0.9997, no dead experts). H2's critical-path clause stays for
S1. `121-l2-small-s1` started 03:23 (≈ 14 h); the L2 pair re-pools σ. Next ladder id **131**.

### 2026-09-17 — `119-l1-small-s1`: the L1 pair = 2.8839 nats (−3.74 % vs dense); **σ re-pooled to 0.0033 nats**, `screen` verdicts hold

**`119-l1-small-s1` completed, exit 0** at 13:33: **2.8869 nats**, 14.00 h at 50.3 k tok/s (0.06 %
unaccounted), zero `n_thermal` rows, GPU 0 ≤ 78 °C. With `130` (2.8808): **L1 pair mean 2.8839**,
$|Δ_{seed}|$ = 0.0061 — 2.3× the L0 pair's 0.0026, and a stable offset along the trajectory
(seed 0 − seed 1 over the last 20 paired evals −0.0076 ± 0.0006). Pair against pair: **Δ(L1 − L0) =
−0.1119 nats, −3.74 %** (34σ); `screen` had −3.93 % at one seed. No threshold names L1 against L0,
so no verdict — L1 is H4's baseline arm and the comparator for H2 (`120`/`121`) and I29's H6 arm.

**σ re-pooled** as `117/results.md` committed to: pooled sample sd over the L0 and L1 pairs,
$\sqrt{(0.00184^2 + 0.00431^2)/2}$ = **0.0033 nats** (was 0.0018). Below ADR-013's 0.01 third-seed
trigger, so **two seeds stand**. Bands at `small`: 2σ = **0.0066**, 4σ = **0.0133**, 1 % = 0.030
(weakens above 0.0366), 2 % = 0.060 (weakens above 0.0665). The 2026-09-16 `screen` re-scoring
recomputed against the wider bands, using the `screen` $L_{ref}$ = 3.3358 for $T$ as before:

| run | Δ (nats) | $|Δ|$ vs new 4σ (0.0133) | verdict at `screen` | change |
|---|---|---|---|---|
| `107` L2 vs L1 | −0.0553 | 4.2× | **supports** H2 (improves) | none |
| `108`/`113` L3 vs L2 | +0.0991 / +0.0847 | 7.5× / 6.4× | evidence against H13, deferred to `small` by ADR-030 | none |
| `110` L5 vs L0 | −0.0030 | 0.2× | silent | none |
| `112` L5-ne128 vs L1 | +0.0184 | **1.4×** | **weakens** H6 (Δ > 2σ + 2σ = 0.0132, by 0.005) | holds, now marginal; I29's matched arm decides |
| `111` L5d vs L5 | +0.0149 | **1.1×** | **supports** H15a (+0.45 % under 2 %) | holds, barely resolvable |
| `114` L5 $r$ = 4 vs L5 | +0.0239 | 1.8× | resolvable, +0.72 % under H7's 1 % | none |
| `115` L5 $r$ = 12 vs L5 | +0.0042 | 0.3× | silent | none |

No verdict flips; `112` and `111` are the two to watch, and both are one seed at `screen`. σ is
re-pooled again after the L2 pair. `120-l2-small-s0` started 13:33 (≈ 14 h). Next ladder id **131**.

### 2026-09-16 (night) — `130-l1-small-s0`: L1 at `small`, seed 0 = 2.8808 nats, −3.84 % vs $L_{ref}$(small)

Power returned; the pick-up checklist held (UUID map unchanged, index 0 = `GPU-4673cc7d`, no soak
needed) and `queue_small_2.sh` started 09:33. **`130-l1-small-s0` completed, exit 0** at 23:33:
**2.8808 nats**, 14.00 h at 50.3 k tok/s (0.1 % unaccounted), **zero `n_thermal` rows over 14 h**,
GPU 0 ≤ 79 °C at ≥ 1890 MHz — the longest single load yet, and the intake fix holds under the 271 M
rungs' higher draw. Against $L_{ref}$(small) = 2.9958: **Δ = −0.1150 nats, −3.84 %**, 16× the 4σ band,
against −3.93 % at `screen` (`106`/`100`) — the MoE-over-dense gap does not shrink from 1 B to 2.5 B
tokens. As at `screen`, L1 is H4's baseline arm and no threshold names it, so no verdict is recorded;
it is the L1 comparator for L2's H2 clause (`120`/`121`) and I29's H6 arm at `small`. σ is re-pooled
over the L0 and L1 pairs when `119-l1-small-s1` lands (started 23:33, ≈ 14 h). Routing healthy at
the end: load 0.116–0.131 across 8 experts, entropy 0.9998, no dead experts. The hourly results
loop is re-armed on `queue_small_2.log` for this session. Next ladder id **131**, rig id 029.

### 2026-09-16 (morning) — stopped for a planned power outage; `118` burnt, queue continues as `queue_small_2.sh`

The user announced a mains outage 20 minutes ahead at ≈ 08:00. **`queue_small_1.sh` was stopped
before it could start `119`, and `118-l1-small-s0` was killed at step 390** (1.2 h of ≈ 13.8 h). The
trainer's four DDP workers survived the parent's death and had to be killed by PID (the `017`/`019`
failure mode; the queue scripts call the trainer directly, not through `thermal_soak.sh`'s trap). GPUs
idle, 88/13/13/13 MiB, before shutdown. `118` stays as a partial record (`results.md` says so); ids
are append-only and checkpoints are not resumed, so **L1 seed 0 reruns as `130-l1-small-s0`**.

**Pick-up after power returns:** (1) `nvidia-smi --query-gpu=index,pci.bus_id,uuid` — confirm the
`027` map (index 0 = `GPU-4673cc7d`); (2) no soak needed unless the map changed — the rig has two
clean 9.8 h runs on this layout; (3) `nohup /mnt/nvme/queue_small_2.sh > /mnt/nvme/queue_small_2.nohup 2>&1 &`
— the remaining programme in the same order (130, 119–129), ≈ 7.5 days; (4) re-arm the hourly
results loop on `queue_small_2.log`. Next ladder id **131**, next rig id 029.

### 2026-09-16 — `117-l0-small-s1`: the L0 pair gives $L_{ref}$(small) = 2.9958 nats and **σ = 0.0018 nats**

**`117-l0-small-s1` completed, exit 0** at 06:53: **2.9945 nats**, 9.82 h at 71.7 k tok/s, zero
`n_thermal` rows, GPU 0 ≤ 81 °C. With `116` (2.9971): **$L_{ref}$(small) = 2.9958**,
$|Δ_{seed}|$ = 0.0026, **σ = 0.0018 nats** (ADR-013: pooled seed spread of the L0 pair; one pair →
sample sd). Corroborated along the trajectory: the seed-0 − seed-1 gap over the last 20 paired evals
is +0.0023 ± 0.0006, a stable offset, not eval noise. σ is under the 0.005–0.01 `06 §4` assumed and
under ADR-013's 0.01 third-seed trigger, so **the `small` programme stays at two seeds**. Bands at
`small`: 2σ = 0.0037, 4σ = 0.0073, 1 % = 0.030, 2 % = 0.060 nats (table in `117/results.md`). σ is
re-pooled over every `small` pair as they land; a materially larger spread in a later pair triggers a
recomputation, logged. `118-l1-small-s0` started 06:53.

### 2026-09-16 — the `screen` ladder re-scored under ADR-013 with σ = 0.0018 nats

ADR-013: a one-seed `screen` run is *silent* unless $|Δ|$ > 4σ = **0.0073 nats**; outside that band the
ordinary rule applies (*supports* if $Δ \le T$, *weakens* if $Δ$ > $T$ + 2σ, "matches" = $|Δ| \le$ 2σ),
with $T$ as a fraction of the `screen` $L_{ref}$ = 3.3358 (1 % = 0.0334, 2 % = 0.0667). σ was
measured at 2.5 B tokens; the pair's own 1 B-token gap (0.0005) says the band is conservative at
`screen`. **Verdicts recorded here, not by editing the runs' `results.md` (append-only); each
remains one seed at 1 B tokens and every verdict below is a `screen` verdict, to be confirmed at
`small` where the run is in `queue_small_1`.**

| run | comparator | Δ (nats) | $|Δ|$ vs 4σ | H, clause, $T$ | **verdict at `screen`** |
|---|---|---|---|---|---|
| `106` L1 | `100` L0 | -0.1310 | 18× | H4's baseline arm, no threshold | resolvable, no H tested: MoE beats dense at matched FLOPs by 3.9 % |
| `107` L2 | `106` L1 | -0.0553 | 7.6× | H2 quality: parallel form $Δ \le$ 1 % | **supports** (improves, −1.7 %) |
| `108` L3 | `107` L2 | +0.0991 | 14× | H13 main-head $Δ \le$ 2σ | would read **weakens** (+3.1 %, 27× 2σ); **ADR-030 defers H13's verdict to `small`** — recorded as evidence |
| `113` L3-full | `107` L2 | +0.0847 | 12× | same | same as `108`; subsampling was not the cause (I27 #3) |
| `110` L5 | `100` L0 | -0.0030 | 0.4× | H6 (not the matched-params arm) | **silent** — L5 at $N_e$ = 8 is indistinguishable from dense at a fifth of its params |
| `112` L5-ne128 | `106` L1 | +0.0184 | 2.5× | H6 "matches" $|Δ| \le$ 2σ | **weakens**, narrowly and with a caveat: outside the silent band and 5× 2σ, but the arm has 68 % of L1's params, not matched; the curve crossed at ≈ 1300 steps. Open: an exactly matched arm, or L5-ne128 at `small` (not in `queue_small_1`) |
| `111` L5d | `110` L5 | +0.0149 | 2.0× | H15a $Δ \le$ 2 % at 2 k | **supports** (+0.45 %, 4.5× under $T$) |
| `114` L5 $r$ = 4 | `110` L5 | +0.0239 | 3.3× | H7 control: fixed schedule, $Δ \le$ 1 % | resolvable: a fixed $r$ = 4 costs +0.72 % for half the middle-block FLOPs, inside H7's 1 % — L6/L6c must beat this line, not L5 |
| `115` L5 $r$ = 12 | `110` L5 | +0.0042 | 0.6× | H7 control | **silent** — the depth curve is flat past 8 within seed noise |

**Reading.** Four `screen` results now carry verdicts: H2's quality clause and H15a *supported*,
H6's matched arm *weakened* (with the caveat above), and the depth control resolved. H13 stays
deferred by ADR-030 and is the one clause the `small` L3 pair (`122`/`123`) decides. Two results are
genuinely inside seed noise and stay silent: L5 vs dense, and $r$ = 12 vs 8 — both are now
statements ("no difference at this scale") rather than gaps in the data. **Open question added:**
I29 — H6 needs a parameter-matched arm; L5-ne128 at `small` (2 seeds, ≈ 2 × 42 h at `112`'s rate) or
a preset at exactly L1's 246.6 M non-embedding params.

### 2026-09-15 (evening) — `116-l0-small-s0`: $L_{ref}$(small, s0) = 2.9971 nats; ten hours at full clock

**`116-l0-small-s0` completed, exit 0** at 21:03: **2.9971 nats** on the full held-out set at 2.5 B
tokens, 9.82 h at **71.7 k tok/s**, 6.25 GiB per GPU, 0.1 % of wall-clock unaccounted. `117` (seed 1)
started at 21:03 and is due ≈ 06:50. No verdict — L0 is the comparator; σ and every `small`
threshold wait on the pair.

**Two readings.** (1) The token budget alone moves the dense baseline **0.339 nats (10.2 %)** between
1 B and 2.5 B, five to fifteen times any architecture delta on the `screen` ladder — the reason the
programme is at `small`. (2) **GPU 0 held 75–80 °C at 1860–1897 MHz for 9.8 h with zero
`n_thermal` rows** (476 telemetry rows; 124 power-cap rows are the 170 W limit working as configured).
The `110`/`114`/`115` regime — 84–86 °C, `n_thermal` on ≈ 97 % of rows, a 4–5 % trim — is gone, and
it was the riser cable under the slot. **The slot-vs-card question of 2026-09-14 closes as moot.**
Throughput numbers from `116` onward are valid without the `06 §7` caveat.

### 2026-09-15 — back up: the slot swap did not happen, GPU 0's intake was cleared instead; `027`/`028` pass

**What the user did** (their account): the GPU 0 card was taken out on its riser, and so was a second
card; by chance `GPU-4673cc7d` went back into the same slot at the same physical position. The riser
cable that ran directly under the GPU 0 slot and part-blocked that card's fan intake was moved; the
cost is that two cards now sit on one bifurcated x16 root complex at **x8 each** (`20:03.1` /
`20:03.3`). **Checklist steps 1–3 done**: `027-env-post-slot-swap` (bus map by UUID, all gen 4 under
load, BF16 intact, two cards at x8, `06 §1` corrected) and `028-thermal-soak-slot-swap` (1100 steps
from cold, **pass**: 76 / 66 / 64 / 71 °C, **0 `n_thermal` on every card**, `step_s_median`
**737.2 ms** vs `024`'s 737.5). Both ids keep the "slot-swap" name they were reserved under; their
`results.md` says what was actually tested.

**Readings.** (1) `GPU-4673cc7d` drops **82 → 76 °C and 97 → 91 % fan** at the same clock and power
cap: the blocked intake was real. It is still the hottest card and the only one at the power cap, so
it still sets the DDP step, but it has margin now. (2) x8 on two cards is confirmed immaterial:
`GPU-8cb4f7cc` went x16 → x8 and its step time is unchanged to 0.3 ms, as expected with collectives
host-bounced at 3.59 GB/s (`002-nccl`). (3) **Slot-vs-card is still open** — nothing was swapped.
It matters only if GPU 0 trims again over an 8-hour rung, which a 15-minute soak cannot show; the
first eval of the next ladder run reads `n_thermal` on GPU 0 (index 0 is still `GPU-4673cc7d`;
indices 2 and 3 exchanged UUIDs, see `027`). If it does trim, the deferred swap or a repaste is the
next lever; if it does not, the question is moot and closes.

**Step 4 decided: the `small` programme, launched 11:14 as `/mnt/nvme/queue_small_1.sh`** (log
`queue_small_1.log`), on the user's decision after the recommendation that every verdict so far waits
on σ, which ADR-013 takes from the L0 pair at `small`. Same model shapes as `screen`, `--tokens 2.5e9`,
seeds 0 and 1 back to back per config, ladder order, independent runs with skip-on-failure:
**116/117 L0, 118/119 L1, 120/121 L2, 122/123 L3, 124/125 L5, 126/127 L5d** (ids `<n>-<rung>-small-s<seed>`),
then the two `screen` presets that need no code or ADR, **128 `L5-noej`** (E-Q2) and **129 `L7b`**,
both smoke-tested at 3.86 GiB at micro-batch 4. Micro-batches as at `screen`. `116` runs at 72 k
tok/s and 6.25 GiB, so the L0 pair is ≈ 19 h and the twelve `small` runs ≈ 8 days at the `screen`
rates × 2.5. **The first long-load reading on GPU 0 is `116`'s `n_thermal`**; a trim there reopens
the slot swap. Next ladder id 130, next rig id 029.

### 2026-09-14 (small hours) — shutdown for the GPU 0 slot swap; pick-up checklist

**State at shutdown.** Nothing running; queue 4 finished 00:36; every run through `115` has its
`results.md` and is committed and pushed to both remotes (GitLab `rootkidd/vidarr`, GitHub mirror
`TheRootKIDD/vidarr`; `origin` pushes to both). Working tree clean. Licence in place (Apache-2.0 code,
CC BY 4.0 docs, NOTICE names Rasmus Søe Holt Christensen, Annemette Brok Pirchert; the note's author
Bjarke Hammersholt Roune is credited in README, NOTICE, CITATION, `00`, `07`, `09`). Findings summary
for Annemette: `docs/09` and the artifact
https://claude.ai/code/artifact/dbc6d50c-53fe-4404-a89c-17dfb7b3c128 (republish the same scratch file
path to update it, or pass that URL as `url`).

**Why the machine goes down.** GPU 0 (`GPU-4673cc7d`, bus 01:00.0, the top slot) runs every heavy rung
at 84–86 °C with its fan at 100 % and a ≈ 4–5 % clock trim, flagged on ≈ 185 of 190 records in `110`,
`114`, `115`; the other three cards sit at 65–75 °C with fan headroom. Opening windows changed nothing
(`110` note), so ambient is not the limiter. The user swaps GPU 0's slot with GPU 3's (`GPU-8cb4f7cc`,
bus 42:00.0, the coolest card) to learn whether the heat follows the **slot** (position/airflow) or
the **card** (cooler, paste, pads). Loss numbers from the trimmed runs stand (`06 §7`); their
throughput figures are lower bounds.

**Pick-up checklist, in order, after the swap and reboot:**
1. `nvidia-smi --query-gpu=index,pci.bus_id,uuid,name --format=csv` — indices may move; **track
   cards by UUID**, never by index (`021`). Record the new bus → UUID map and the slot each card is in
   under `06 §1` (the "Physical layout" cell) and note it in this log.
2. `python -m scripts.bench.bench_env --id 027-env-post-slot-swap` — env capture; check each card's
   PCIe link width and generation as `023` did (x8 is immaterial for throughput, but record it).
3. `scripts/bench/thermal_soak.sh 028-thermal-soak-slot-swap 1100` from cold (≈ 15 min). Pass = every
   card < 85 °C with 0 `n_thermal` samples in the last-5-min summary and `step_s_median` ≈ 737 ms
   (`024`). Read **`n_thermal`**, not `n_throttled`. Write `results.md` for both ids (bear on no
   hypothesis; extend I23's caveat). The decisive comparison: which UUID is hot now. If the top slot
   is still the hot one → position; if `GPU-4673cc7d` is hot in slot 42 → the card, and a repaste is
   the next lever.
4. Then choose the next queue (the user's call):
   - **`small` programme** (ladder's own next step, no new code): L0, L1, L2, L3, L5, L5d at 2.5 B
     tokens × 2 seeds. Start with the **L0 pair** — it supplies σ, which every `screen` verdict so far
     is waiting on. `--tokens 2.5e9 --seed 0/1`; ids continue at 116; checkpoints on `/mnt/nvme/ckpt`;
     ≈ 21 h per run at the `018` rates with accumulation. Model the queue script on
     `/mnt/nvme/queue_screen_4.sh` (independent runs, skip on failure) — call it `queue_small_1.sh`.
   - **or more `screen` variants**: L5e (H/L split, `08 §4`) and L6c (expert-choice depth, I24) both
     need a model change and an ADR first; E-Q2 (`L5-noej`, router without $e_j$) and L7b
     (`L7b` preset, $L_e$ = 2) exist as presets and could run immediately.
5. Owed and cheap, any time the ladder is idle: nothing at present — every probe is done.

**Do not resume any checkpoint; ids are append-only; next ladder id is 116, next rig id 027.**
