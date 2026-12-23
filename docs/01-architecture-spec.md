# bigmoe — Architecture specification v0.1

Status: DRAFT. Each section names the decisions it depends on (ADR-nnn, `docs/04`) or the questions it leaves open (Qn). Hardware appears only as abstract parameters; see `docs/02`.

## 0. Scope
Defines the model as a function from token sequences to next-token distributions, its parameters, its per-token compute, and the invariants the systems layer relies on. Excludes fabric, scheduling and placement (`docs/02`) and experiment design (`docs/03`).

## 1. Notation

| Symbol | Meaning | Tier-A `small` default |
|---|---|---|
| $V$ | vocabulary size | 32k |
| $d$ | model width (per stream) | 768 |
| $H, H_{kv}, d_h$ | query heads, KV heads (GQA), head dim | 12, 4, 64 |
| $E, F$ | number of early / final blocks (unshared weights) | 2, 2 |
| $F_p$ | of the $F$ final blocks, how many are prediction-only | 1 |
| $M$ | the single shared middle block | — |
| $j$ | middle-block iteration index, $1..r_t$ | — |
| $r_t$ | number of middle-block iterations executed for token $t$ | — |
| $r_{min}, r_{max}$ | bounds on $r_t$ | 2, 8 (`medium`: 16) |
| $e_j$ | depth embedding for iteration $j$ ($\in \mathbb{R}^{d_e}$) | $d_e$ = 64 |
| $c_t^{(j)}, p_t^{(j)}$ | context / prediction stream of token $t$ after iteration $j$ | $\in \mathbb{R}^d$ |
| $N_e$ | experts in $M$ | 8 (author, Q6); 128 for the parameter-matched H6 variant; 1 = dense recurrent block |
| $k$ | active experts per token per iteration | 2 (4 in the $N_e$ = 128 variant) |
| $U$ | hardware unit width, chips per unit (abstract) | 4 (simulated) |
| $s_{min}$ | minimum per-chip tile width | 128 |
| $d_{ff}$ | expert intermediate width | $\ge U s_{min}$ |
| $g$ | sub-experts per unit (granularity knob) | 1 |
| $L_e$ | FF layers inside one expert | 1 |
| $W$ | local attention range: tokens still in flight / the current segment (per-iteration KV) | 512 |
| $\mathcal{G}$ | global cache: one K/V entry per completed token, from its final middle-layer vector $c_s^{(r_s)}$ | — |
| $B_{idx}, K_{idx}$ | KV block size; blocks retrieved per query | 16, 32 |
| $d_{idx}$ | indexer dimension | 32 |
| $N_m, d_m, d_{enc}, k_m$ | knowledge-table size, key dim, encoder (value) dim, values retrieved | $2^{20}$, 128, 768, 32 (ADR-053) |
| $m$ | MTP depth (tokens predicted ahead, incl. next) | 4 |
| $\tau$ | tenant id | — |
| $b_w, b_{act}, b_{kv}$ | bytes per weight / activation / KV element | — |

Positions $t$ are causal. `screen`/`small`/`medium` sizes are anchored in `docs/06 §3` (ADR-015, ADR-018); `costmodel/` derives $d_{ff}$ from the FLOPs budget (single-stream `small`, $r$ = 8, $E$ = $F$ = 2, 1024 budget keys: 896 at $N_e$ = 8, $k$ = 2; 448 at $N_e$ = 128, $k$ = 4; 1792 dense — ADR-025/027; two streams do not fit the budget and run at 2× against a √2·$d$ comparator, ADR-026). Quality thresholds remain ADR-013.

## 2. Macro-structure

Embedding → $E$ early blocks → middle block $M$ applied $r_t$ times → $F$ final blocks (last $F_p$ prediction-only) → output heads.

- Early and final blocks are standard pre-norm blocks (parallel form, §4.1) with their own parameters; dense, SwiGLU width 4$d$ (ADR-006). They give the shared block a stable input distribution and specialise the output.
- $M$ holds "almost all" experts. One weight set, $r_t$ applications, conditioned on $j$ through $e_j$ (§4.2).
- $r_t$ is per token (§4.7). Prefill runs the same learned depth rule as training; a fixed prefill schedule is a measured inference option (ADR-007).
- The final middle-layer vector $c_t^{(r_t)}$ is the token's *global representation*: it is the only thing far tokens ever attend to (§4.3, v2 P7).

Rationale (note P6): $r_{max}$ stacked layers with $n$ experts each is a special case of one block applied $r_{max}$ times with $r_{max} n$ experts *if* the router can condition on $j$; the general case lets any expert be used at any depth. Caveat: attention parameters are shared across $j$ unless the per-iteration adapters of §4.2 are on. Only *weights* are shared: there is one KV cache per iteration (author, Q2; ADR-017).

## 3. Token state: two streams (note P12) — *optional* (ADR-020)

Status: the author calls this a nice but non-standard idea and suggests leaving it out; the default configuration is single-stream (`two_stream: false`), MTP heads read the single stream, and the two-stream model is the last ladder step (L4). Everything below applies when it is on.

Each token carries two vectors through every block:

- **Context stream** $c_t$ — what other tokens see. The *only* source of keys and values. Supervised only indirectly (gradient arrives through $p$).
- **Prediction stream** $p_t$ — predicts $x_{t+1..t+m}$. Never a key or value ("cannot be seen by attention"). Queries the context stream.

Initialisation, with a learned stream tag $e_p \in \mathbb{R}^d$:
$$c_t^{(0)} = \mathrm{Emb}(x_t), \qquad p_t^{(0)} = c_t^{(0)} + e_p .$$
Both streams pass through the *same* weights (batched as two rows). Only $c$ produces K/V; both produce Q.

Visibility (ADR-002):
- $c_t^{(j)}$ attends to $\{c_s^{(j)} : s \le t\}$.
- $p_t^{(j)}$ attends to $\{c_s^{(j)} : s \le t\}$ — including its own token's context.
- Variant L4b: $p_t^{(j)}$ attends to $\{c_s^{(j)} : s < t\}$ only; $c_t$ can then be computed one step behind $p_t$ (pipelined).

Consequences:
- **Prefill** computes only $c$ for prompt tokens (plus $p$ for the last prompt token) and skips the $F_p$ prediction-only blocks for all but the last token.
- **Decode** computes $c_t$ and $p_t$ for each accepted token; the $m$ MTP heads read only $p$ (§7).
- **KV cache** is a function of $c$ only.

Accounting (details §10). Relative to a single-stream model of equal *decode FLOPs per token* (width $\approx\sqrt2 d$): parameters halve, weight bytes per decode step halve, prefill FLOPs halve (one stream). Latency (author, Q1, reconciled in `docs/00 §P12`): the utilisation floor $b_{min}$ counts rows and a token is two rows, so a unit at the floor holds $b_{min}/2$ tokens and its step time halves; throughput per unit is unchanged; the halving applies to the weight-streaming part of the iteration, not to fabric round-trips. `costmodel/` reports the latency floor at full utilisation with and without two streams. The quality premise (two $d$-vectors through shared weights $\approx$ one $\sqrt2 d$-vector) is hypothesis H12.

## 4. The middle block $M$

For a stream vector $x \in \{c_t^{(j-1)}, p_t^{(j-1)}\}$ at iteration $j$:
$$u = \mathrm{LN}(x)\odot\big(1+\gamma(e_j)\big) + \beta(e_j)$$
$$x^{(j)} = x + \underbrace{\mathrm{Attn}\big(u;\ \mathcal{K}^{(j)}_{\le t}\big)}_{\text{parallel}} + \underbrace{\mathrm{MoE}(u, e_j, \tau)}_{\text{parallel}} + \underbrace{\mathrm{Mem}(u, e_j, \tau)}_{\text{parallel}}$$

### 4.1 Parallel branches (note P2)
All branches read the same normalised input and are summed; none sees another's output within the iteration. Systems consequence: the attention owner dispatches the MoE and memory requests *before* computing attention and sums on return (`02 §5.2`).

### 4.2 Depth conditioning (ADR-003)
$e_j$ is a learned embedding of $j$ (optionally also of $r_{max}$ and remaining budget). It enters the norm modulation above (AdaLN-style scale/shift), the router (§4.4), the halting head (§4.7) and, optionally, attention/expert projections through a per-iteration low-rank adapter
$$W \mapsto W + A_j B_j, \qquad \mathrm{rank}\ r_a \ll d .$$
Per-iteration adapters on attention are what lets the shared block simulate per-layer attention weights (`docs/00 §P6`, caveat 2). Default off; ladder step L5b.

**L5b, as built (ADR-032).** Attention only: the four projections $W_q, W_k, W_v, W_o$ each get their own $A_j B_j$ for $j = 1..r_{max}$, rank $r_a$ = 16 ($A_j \in \mathbb{R}^{r_a \times d_{in}}$ random with scale $1/\sqrt{d_{in}}$, $B_j$ = 0, so L5b starts as L5). At `small` that adds $r_{max} r_a (2 \cdot 2d + 2(d + H_{kv} d_h))$ ≈ 0.66 M parameters and ≈ +0.65 % training FLOPs, less than one 64-wide step of $d_{ff}$ (≈ 14 MFLOP/token). The experts are therefore pinned at L5's width (896) and the extra FLOPs are reported, not traded. The router, norms and experts stay as in L5. Because $W_k, W_v$ now differ by iteration, a halted token's K/V is recomputed at every later iteration from its held state (ADR-011's L5b clause), not frozen.

**L5c — unshared per-iteration attention (ADR-032).** The opposite end of the same axis: $r_{max}$ independent attention modules, iteration $j$ using its own $W_q^{(j)}, W_k^{(j)}, W_v^{(j)}, W_o^{(j)}$, while the depth-conditioned norms, router and the expert pool stay shared. FLOPs per token are identical to L5; parameters grow by $(r_{max} - 1)$ attention blocks (≈ +11 M at `small`). This is the attention-untied, experts-tied split of the tied-expert literature (`05`, Jaggi 2026). Halted tokens' K/V are recomputed per iteration as for L5b. L5b and L5c bracket the question "does the shared block lose by sharing attention?": L5c is the full answer at a parameter cost, L5b the cheap one. Both are defined over the L5 baseline's per-iteration global range only; combining either with $\mathcal{G}$ (L5d) needs a rule for which iteration's weights produce a $\mathcal{G}$ entry and is refused until an ADR gives one.

**L5e — slow/fast (H/L) split (ADR-034).** The middle block as specified is L, the fast block: attention + MoE, run every iteration, holding all the experts (P4 untouched; $d_{ff}$ pinned at 896). H, the slow block, is a dense block with its own weights. It has the skeleton's form (§5: parallel attention + SwiGLU, 12/4 heads), at $d_{ff}^H$ = 2048, and it is applied to the residual after iteration $j$ whenever $j \equiv K/2 \pmod K$, with $K$ = `middle.h_every`. At $K$ = $r_{max}$ = 8 it runs once, after iteration 4, so L's iterations 5–8 read what H wrote. Placed after iteration 8 instead, it would be indistinguishable from a deeper final skeleton. H's attention is causal over the segment's current states with its own projections. H writes only to tokens still active (ADR-010), and its keys come from every token's current state. H carries no $e_j$ while $K$ = $r_{max}$, because it runs at a single depth; $K < r_{max}$ needs an ADR that adds it. Cost at `small`: +6.29 M parameters, and +7.0 % training FLOPs on projections and FF (`08 §4`), ≈ +8.7 % with attention scores at ADR-027's 1024-key convention. As built that is 0.647 GFLOP per token, over the 0.6 GFLOP budget and +7.9 % over the other recurrent arms (ADR-093); it is reported as extra, not matched, and the L5-r9 control addresses it. L5e is refused with $\mathcal{G}$ (L5d) and with L5b/L5c until an ADR defines the combination.

### 4.3 Attention (v2 P7, ADR-021)
Grouped-query attention with rotary positions. Two key ranges, combined in **one softmax** over the concatenated keys (ADR-008; a gated two-branch form is an L9-time ablation only):
- **Local, per-iteration**: at iteration $j$, token $t$ attends to $\{c_s^{(j)} : t - W < s \le t\}$ — the per-iteration KV of tokens still in flight (the current segment). This is the only place per-iteration KV is used; these caches are transient and are discarded once a token leaves the local range (Q11 asks whether iterations $j' < j$ should also be visible locally; default: same iteration only).
- **Global, final-vector**: at every iteration, token $t$ attends to $\mathcal{G}_{<t-W} = \{K/V(c_s^{(r_s)})\}$ — one entry per *completed* token, computed once from its final middle-layer vector. Dense over $\mathcal{G}$ at Tier-A context lengths; indexed (§6) beyond that.
- **Visibility rule**: a token becomes globally visible only when its iterations are complete. Hence batches (segments) of one document are processed in order, each attending globally to the previous ones' final vectors, while parallelism comes from many documents in flight — Transformer-XL-style segment recurrence with a single global cache. Whether local attention should also reach into the previous segment's per-iteration caches is ADR-022; gradients do not flow into earlier segments' final vectors (ADR-023: stop-gradient; `through` is an ablation knob).
- **Consequence**: the persistent KV cache is one entry per token; only the last $W$ tokens of each in-flight sequence carry $r_{max}$ caches (ADR-017 as amended). Sharing K/V across iterations (L6b) now concerns the transient local caches only.
- **Baseline semantics** (ladder L5, before L5d): global attention over per-iteration caches of the same iteration, i.e. the standard layered semantics; L5d switches the global range to $\mathcal{G}$ and measures the cost (H15a).
- **Bridged source (ADR-062, accepted 2026-12-02 by ADR-085 with $j_b$ = 1):** $\mathcal{G}$'s entry for token $s$ is built from $c_s^{(j_b)}$, its state after iteration $j_b$ = 1, through separate bridge projections $W_K^b$, $W_V^b$ and their own norm, not from the final vector through the local $W_K$, $W_V$ (L5h; H20 supported at `small`, 2 k context: `207`/`208`). One entry per token and the visibility rule are unchanged; where this section says "final vector" for $\mathcal{G}$, read the bridged entry. A prefill token can then stop after iteration $j_b$ (0.34× of L5d's compute at 2 k, by arithmetic until S5). The 8 k end is ADR-086's; the `L5d` rung keeps the final-vector source as the comparator.
- **Proposed variants (Embla follow-ups, `03 §2.1`; not the default):**
  - L5d-nope drops RoPE on the global range (H22, ADR-063). NoPE keys are content-only, so they are the natural keys for the §6 index.
  - L9-relu2 scores the global range with ReLU² (H23). Its normaliser can be zero, which needs a two-branch combination: ADR-008 has to be amended for that variant.
  - L5g reuses the last full iteration's key selection in sparse iterations (H21).

### 4.4 Router
Input: $u$ (projected to $q = W_q u \in \mathbb{R}^{d_r}$), $e_j$, tenant $\tau$. With expert keys $\kappa_i$, per-expert bias $b_i$ and an additive mask $\mu_\tau \in \{0, -\infty\}^{N_e}$:
$$\ell_i = q(u, e_j)^\top \kappa_i + b_i + \mu_{\tau,i}, \qquad \mathcal{S} = \mathrm{Top}\text{-}k(\ell), \qquad g_i = \mathrm{softmax}_{i \in \mathcal{S}}(\ell)_i .$$
- **Large $N_e$**: product-key factorisation $\kappa_{(a,b)} = [\kappa^{(1)}_a; \kappa^{(2)}_b]$ so top-k costs $O(\sqrt{N_e})$. Hierarchical variant: pick unit first, then expert within unit — aligned with placement (ADR-004).
- **Balancing**: $b_i$ updated by a load controller (aux-loss-free balancing) plus a small sequence-level auxiliary loss. Within a segment the aux is summed over blocks and iterations; across segments (L5d's segment-recurrent training) it is **averaged**, so the balancing weight does not grow with context (ADR-038, I33; `router.segment_aux: sum` reproduces runs before it). Balancing must be *temporal* as well as spatial (`02 §5.3`); the router exposes $\ell$ so the scheduler can run expert-choice mode. **Arms with $N_e$ ≥ 128 (ADR-089):** Exact Quantile Balancing per optimiser step (`router.balance: eqb_step`) replaces the bias update and the aux loss; $N_e$ = 8 keeps the above. EQB per iteration is rejected.
- **Tenant mask**: shared experts always allowed; tenant-owned experts only for $\tau$.
- **Depth awareness**: $e_j$ is an input by default; the author expects the router can infer depth from the state alone (Q2), so E-Q2 ablates the router without $e_j$. Log the per-$j$ expert histogram — concentration on "early" experts at small $j$ is the diagnostic for `docs/00 §3.2`.

### 4.5 Experts (note P4, P8)
Gated FF stack with $L_e \in \{1, 2\}$ layers (residual + norm between layers when $L_e = 2$):
$$\mathrm{Exp}_i(u) = W^{down}_i\big(\mathrm{SiLU}(W^{gate}_i u)\odot W^{up}_i u\big) \quad (L_e = 1).$$

**Sizing invariant (hardware quantisation).** All experts in $M$ share one $d_{ff}$:
$$d_{ff} = \max\big(U \cdot s_{min},\ d_{ff}^{quality}\big),$$
the smallest width whose per-chip tensor-parallel slice $d_{ff}/U$ fills a tile, or a multiple. The systems layer never executes fewer weights than one expert at a time. In Tier A, $U$ and $s_{min}$ are simulated: they set $d_{ff}$ and the reported utilisation; no kernel changes.

**Granularity knob $g$ (ADR-047).** One unit may host $g$ sub-experts of width $d_{ff}/g$, executed expert-parallel inside the unit (each chip = one sub-expert) instead of one tensor-parallel expert. The router scores all $N_e g$ sub-experts and selects the top-$k g$, so active expert FLOPs ($3 k d\, d_{ff}$), total expert parameters and the unit count $N_e$ are those of $g$ = 1 (fine-grained segmentation). Selection is not limited to $k$ units: a token's $k g$ sub-experts can lie in up to $\min(k g, N_e)$ units, so clos traffic is identical to $g$ = 1 only under unit-limited routing, a separate variant (ADR-047 §2). This is the H4 experiment (L7).

**Status (ADR-048, 2026-11-03):** at `screen`, $g$ = 4 (`172`) was 0.0145 nats (4.8σ) *worse* than $g$ = 1 (`110`) at matched FLOPs, params and unit count. H4 closes there, not weakened, and the design keeps $g$ = 1. The knob stays as written for any reopening by ADR.

Parameters per expert ($L_e = 1$, SwiGLU): $3\, d\, d_{ff}$. With 2:4 sparsity the dense-equivalent width is $2 d_{ff}$ at equal FLOPs (§8).

### 4.6 Knowledge memory (note P17)
A retrieval branch with an expert's interface:
$$q_m = W_m [u; e_j], \qquad \mathcal{N} = \text{top-}k_m\ \text{of}\ q_m^\top \kappa_n, \qquad \mathrm{Mem}(u,e_j,\tau) = W_o \sum_{n \in \mathcal{N}} \alpha_n v_n .$$
- Table: $N_m$ entries with keys $\kappa_n \in \mathbb{R}^{d_m}$ (product keys for sub-linear lookup) and values $v_n \in \mathbb{R}^{d_v}$; entries carry a tenant tag (shared or $\tau$).
- **Population** (ADR-009, accepted; author's Q10 and addendum): corpus sentences → sentence vectors; no entailment extraction at first. Values are *parametric*: $v_n = g_\theta(\mathrm{enc}(s_n))$ with $s_n$ a sentence, $\mathrm{enc}$ a pretrained sentence encoder and $g_\theta$ trained with the model (the author's "layer in front"); keys $\kappa_n = h_\theta(\mathrm{enc}(s_n))$ likewise, product-key factorised for lookup. Fine-tuning $\mathrm{enc}$ itself by backpropagation (the author's preferred form if the table will grow) is variant L8c; replacing sentences by extracted entailments (atomic facts) is L8d, only if L8 shows the table is used. Because the map is learned rather than the entries, new sentences can be added later by running them through the same map.
- The table is "correct but not complete": training must not depend on coverage. Coverage is measured separately from model quality.

**L8, as built (ADR-053).** The form above is built as follows; the grid, $k_m$ and the read-out are changes ADR-053 makes so that it can be built and trained:
- **Table.** $N_m$ = 2²⁰ first sentences of English Wikipedia articles (`20231101.en`, CC BY-SA 3.0 / GFDL; 40–300 characters, lists and disambiguation pages dropped; sampled with seed 0), encoded once by the frozen `BAAI/bge-base-en-v1.5` (CLS pooling, L2-normalised, $d_{enc}$ = 768). The table is derived data, kept off the repo.
- **Product grid.** Each embedding's halves $e^1_n, e^2_n$ (384 each) are quantised by k-means codebooks $\mu^1, \mu^2$ of 1024 centroids, and every entry gets its own cell $(i, j)$ of the 1024 × 1024 grid by greedy balanced assignment. Keys are $\kappa_{(i,j)} = [h^1_\theta(\mu^1_i); h^2_\theta(\mu^2_j)]$, $h^{1,2}_\theta$: 384 → 64 ($d_m$ = 128), which amends ADR-009's per-entry key.
- **Lookup.** $q_m = W_m[u; e_j]$ (832 → 128) is split into halves; each half scores its 1024 sub-keys, the top 32 per half give 1,024 candidate cells scored $s^1 + s^2$, and the top $k_m$ = **32** are kept with $\alpha = \mathrm{softmax}(s)$. ($k_m$ = 1 gives $\alpha$ = 1 and no gradient into the query or the keys.)
- **Read-out.** $\mathrm{Mem} = W_v \sum_{n \in \mathcal{N}} \alpha_n e_n$ with $W_v$ = $W_o g_\theta$ (768 → $d$), one linear map applied after the weighted sum; $W_v$ starts at zero, so L8 starts as L5. The table $e$ and the codebooks $\mu$ are frozen buffers; $W_m$, $h^{1,2}_\theta$ and $W_v$ train. One module is shared by every middle iteration. Tenant tags are not built (L11).
- **Matched FLOPs.** The memory is inside the budget (§10), so the expert width is re-solved for L8 (≈ 711 against L5's 896, a confound ADR-053 records).

**L8q (ADR-055).** L8 plus a training-only target for the query. Each training window is cut into window-aligned chunks of 64 tokens. The frozen table encoder (BGE, as in the build, fp16, no gradient) encodes each chunk's decoded text and returns its PQ code $(a^*_c, b^*_c)$, the nearest codebook centroid per half. Tokens at positions $[64(c+1), 64(c+2))$ take chunk $c$'s code, so the target depends only on visible context. The first chunk gets no target, and a target is masked if an EOS lies in $[64c, 64(c+2))$. At every iteration the lookup's own half scores $s^{1,2}$ give
$$\mathcal{L}_q = \tfrac12\big[\mathrm{CE}(s^1, a^*) + \mathrm{CE}(s^2, b^*)\big],$$
averaged over valid tokens and iterations and added as $\lambda_q \mathcal{L}_q$ with $\lambda_q$ = 0.1. The query's inputs $[u; e_j]$ are detached for this loss, so it trains $W_m$ and $h^{1,2}_\theta$ only. Inference is unchanged, so active FLOPs are L8's. The teacher's cost is training-only and is reported as measured throughput.

**L8k (ADR-056).** L8q with fixed sub-keys scored by distance. For each half, $P^h$ is the top-64 principal-component projection (384 → 64) of the table's half-embeddings, centred at their mean $\bar e^h$. The sub-keys are $k^h_i = P^h(\mu^h_i - \bar e^h)$, frozen buffers built once with the table, and $h^{1,2}_\theta$ are removed. Each half scores $s^h_i = \tau\,(q^h \cdot k^h_i - \tfrac12\lVert k^h_i\rVert^2)$, which is $-\tfrac{\tau}{2}\lVert q^h - k^h_i\rVert^2$ up to a per-query constant. The product search, $k_m$, read-out and $\mathcal{L}_q$ are unchanged, and $\mathcal{L}_q$'s CE runs over these scores. $\tau = \exp(t)$ is one learned scalar, and $t$ starts at $-\ln$ of the median squared sub-key gap. $d_m$ stays 128, so FLOPs and expert width are L8q's.

**Closed at `screen` (ADR-057):** L8 (`173`), L8q (`174`) and L8k (not run: `044`'s ceiling is the grid's), and with them L8c and L8d. The paragraphs above stay as the record. H17 is tested by L8b.

**L8b (ADR-057).** Exact retrieval outside the model, with the same table and frozen encoder, read by the same branch slot at every middle iteration.
- **Neighbours.** At every boundary $b$ = 16, 32, … of the window, the decoded corpus tokens $[\max(b - 32, \text{start of the current document}), b)$ (at least 8, else no neighbours) are encoded by the frozen BGE as the table was. They are searched exactly (inner product) over the 2²⁰ table vectors on the GPU for the top $K$ = 8, $\mathcal{N}_b$. Positions $[b, b + 16)$ use $\mathcal{N}_b$, so every token they depend on precedes the position. Positions without neighbours get Mem = 0. Neighbours are computed online, in training and in evals, by the same code.
- **Branch.** $\kappa_n = W_\kappa e_n$ (768 → 128, once per boundary), $q = W_m[u; e_j]$ (832 → 128), $\alpha = \mathrm{softmax}_{n \in \mathcal{N}_b}(q \cdot \kappa_n/\sqrt{128})$, $\mathrm{Mem} = W_v \sum_n \alpha_n e_n$, with $W_v$ zero-initialised. $W_m$, $W_\kappa$ and $W_v$ train. There is no auxiliary loss.
- **Accounting.** About 1.51 MFLOP per token-iteration (§10), so the expert width re-solves to 704. The encoder and the search (≈ 0.55 + 0.1 GFLOP per token) are retrieval cost, outside the model's active FLOPs, and are reported as measured throughput.

**L8b-pv (ADR-060).** The same function as L8b, with $\kappa_n$ and $V_n = W_v e_n$ computed once per boundary (per segment, before the middle iterations) instead of at every token-iteration. Each iteration computes $q$, the $K$ scores, α and $\mathrm{Mem} = \sum_n \alpha_n V_n$, which equals $W_v \sum_n \alpha_n e_n$ because $W_v$ has no bias. The branch costs ≈ 2.5 MFLOP per token over 8 iterations, against L8b's 12.0 (§10), so the expert width re-solves to 832. Everything else is L8b's.

### 4.7 Iteration count $r_t$ (note P7)
**Status (ADR-046, 2026-11-02):** neither learned rule below (ACT, L6; expert-choice, L6c) beat a fixed $r$ at matched mean depth at `screen`, so both are closed there and the ladder trains with fixed $r$. The design and the ragged-depth semantics stay as written. They are P7, binding for `sim/` and for any reopening by ADR.

Halting head on the context stream at each iteration:
$$h_t^{(j)} = \sigma\big(w_h^\top [u; e_j]\big), \qquad r_t = \min\Big\{ j : \sum_{j' \le j} h_t^{(j')} \ge 1-\epsilon \Big\}\ \text{clipped to}\ [r_{min}, r_{max}] .$$
**Gradient path (ADR-041).** With the output fixed to the last state (ADR-010), a halting decision reaches the loss only through the integer $r_t$, so the halting head would learn from the ponder cost alone and collapse to $r_{min}$. The update of iteration $j$ is therefore scaled by the probability that the token is still running:
$$c_t^{(j)} = c_t^{(j-1)} + \big(1 - H_t^{(j-1)}\big)\,\Delta_t^{(j)}, \qquad H_t^{(j)} = \sum_{j' \le j} h_t^{(j')},\ H_t^{(0)} = 0 ,$$
which is Graves's mean-field ACT output written in residual form ($\sum_j p_j c^{(j)} = c^{(0)} + \sum_j (1 - H^{(j-1)}) \Delta^{(j)}$). The output is still the last computed state, now of the gated recursion, and later tokens attend to it (ADR-010/011 unchanged). Fixed-$r$ rungs carry no gate. Ponder cost $\lambda_p\,\overline{(r_t + R_t)}$ with remainder $R_t = 1 - H_t^{(r_t - 1)}$; $\lambda_p$ = 3·10⁻³ for L6 (ADR-041).

**Expert-choice depth (L6c, ADR-042; I24).** Instead of halting, a depth router scores each active token at the start of iteration $j > r_{min}$, $g_t^{(j)} = \sigma(w_g^\top [u; e_j])$, and the token continues iff $g_t^{(j)} \ge \tau_j$. The thresholds $\tau_j$ are buffers, an EMA of the batch quantile that keeps a fixed survival schedule $s_j$ (fraction of tokens still running at $j$; ADR-042: $s_j = 1 - 0.7\,(j-2)/6$ for $j \ge 2$, mean depth 5.55 at $r_{max}$ = 8). They are updated after each training step from earlier batches only, so the rule is causal and identical in training and evaluation (Expert-Threshold routing, `05`). A continuing token's update is scaled by its score, $c^{(j)} = c^{(j-1)} + g^{(j)} \Delta^{(j)}$ (MoR), which is the router's gradient path. Stopped tokens follow the ragged-depth rules below. The systems half of I24 (a capacity rule against P11's continuous execution) is a `sim/` question and stays open.

**Prefill (ADR-007).** Prefill runs the training forward: the same learned depth rule, ragged, in segment order. A fixed $r$ schedule for prefill is an inference option to be measured (continuation loss after a fixed-$r$ prefill of an L6/L6c checkpoint, and TTFT in S5), not a training mode.

Training regimes, in order:
1. **Fixed** $r$, sampled per batch from a schedule — establishes the recurrent model.
2. **ACT-style**: ponder cost $\lambda_p \sum_t r_t$; output = the last computed state (ADR-010, accepted; author's Q5).
3. **RL fine-tuning** of the halting policy (optionally also $k$ and $K_{idx}$) against a compute-aware reward — only after 1–2 are stable.

**Ragged-depth semantics (binding; author's Q5).** If token $s$ halted at $r_s < j$, then for all $j > r_s$: $c_s^{(j)} := c_s^{(r_s)}$ (state copy — later tokens attend to the last computed vector). Its K/V for iterations $> r_s$ are computed once from that state and stored as a single entry shared by all later iterations (ADR-011, accepted): exact when attention weights are shared across iterations, recomputed per iteration only if per-iteration attention adapters (L5b) are on. Consequence: "fewer iterations → less KV cache" holds — a token halted at $r_s$ stores $r_s + 1$ KV entries instead of $r_{max}$.

### 4.8 Decode with per-iteration caches (ADR-049)
Decode appends one position per sequence and must compute exactly what the training forward computes at that position. For L5 (`global_source = per_iteration`, fixed $r$) the state is one K/V cache per early block, per middle-block iteration $j$ = 1..$r$ and per final block, each over every past position. Iteration $j$ of the new token writes its own K/V into cache $j$ and attends over cache $j$, itself included. That is training's causal attention over same-iteration keys. Prefill fills the caches by the same computation over the prompt, in chunks. **Binding test:** prefill followed by teacher-forced decode reproduces the full forward's logits at every position (fp32, 1e-4). Per token, the cache holds $(E + r + F) \cdot 2 H_{kv} d_h\, b_{kv}$ bytes, 12 KiB at L5 in bf16. The middle iteration is also exposed in its two halves, the owner's (DepthNorm, attention, router; then the gate-weighted sum and residual) and the experts', which is how S0 runs it expert-parallel (`06 §6`). Other rungs (L5d's final-vector cache, two streams, L5b/L5c/L5e, learned depth) have no decode path yet; each needs its own semantics written here first.

## 5. Early and final blocks
Standard blocks (attention + FF, parallel form, own weights). Final blocks $1..F-F_p$ process both streams; the last $F_p$ process only $p$ and are skipped in prefill except for the last token. Output head tied to the embedding by default.

## 6. Indexed attention (note P15)

### 6.1 Tiers
| Tier | Contents | Access | Selection |
|---|---|---|---|
| Hot | last $W$ tokens: per-iteration caches (transient) + recent $\mathcal{G}$ entries | dense | none |
| Warm | older $\mathcal{G}$ blocks | block scores | indexer top-$K_{idx}$ |
| Cold | ancient $\mathcal{G}$ blocks | ANN index (HNSW/IVF) | indexer query → ANN |

After v2 every tier beyond the local range holds **final-vector entries only** — one per token — and the index is one structure per sequence, shared by all iterations and heads; only the query changes per (token, iteration).

### 6.2 Indexer
Terminology: the note's "index" is the sub-linear structure over the keys (the author: $n$ is the width of attention, i.e. the number of keys — Q9); the *indexer* below is our scoring module that decides which blocks to fetch from it. The author has not designed this part; §6 is ours.

One low-dimensional indexer per iteration, shared across heads: $q_{idx} = W_{idx}[u; e_j] \in \mathbb{R}^{d_{idx}}$. Each block has a summary key $\kappa_{blk}$ (mean or learned pooling of its final vectors $c_s^{(r_s)}$). Score → top-$K_{idx}$ blocks → all heads attend to those blocks' tokens with normal K/V. This bounds queries to one per (token, iteration) rather than one per head (lightning-indexer / NSA-style block selection).

*Proposed alternative (L9-relu2, `03 §2.1`):* if global scoring is ReLU², the indexer can be trained as a classifier of "block holds a key with nonzero weight" against the model's own exact-zero support, instead of by KL to a softmax teacher. Over NoPE keys (L5d-nope) the block summaries carry no position, only content.

### 6.3 Training with the index in the loop
- Warm up with dense attention; enable the indexer; train its scores against the dense teacher's block-attention mass (KL); then end-to-end through the selected values only (top-k is non-differentiable; gradient flows through the selected set).
- Curriculum on $W$ and $K_{idx}$.

### 6.4 Cold tier and ragged depth
Blocks of $\mathcal{G}$ enter the cold index when older than the warm horizon; the ANN key is $\kappa_{blk}$; insertion is incremental per block, once, when the block's tokens complete. A halted token's global entry is simply its last computed vector (ADR-010/011). Cold-tier hits per token are a *measured* quantity (`02 §7`); the "KV on SSD" claim rests entirely on them being rare.

## 7. Multi-token prediction (note P13)
$m$ heads on $p_t^{out}$ ($c_t^{out}$ single-stream): head 1 predicts $x_{t+1}$ (main loss); heads $2..m$ predict $x_{t+2..t+m}$ as **independent heads** — RMSNorm → linear $d \to d$ adapter → tied output embedding — with each position contributing to exactly one auxiliary head per step (`mtp.subsample`, ADR-012; sequential modules are L3c, below). Loss weights $\lambda_2 \ge \lambda_3 \ge \lambda_4$. Decode: draft $m$ tokens from the heads, verify with one pass computing $c$ for all drafts and $p$ for the last accepted token. **I26** (resolved for the designs here): a token's $\mathcal{G}$ entry exists only after its final iteration (`§4.3`), so drafts within one window are mutually invisible to *global* attention until verified. That is vacuous for ADR-012's independent heads, which never attend to each other. It is also vacuous for L3c's anchored modules (below), whose drafts are never attended positions. It would bite an EAGLE-style drafter that appends drafts as positions, or tree verification. Neither is specified. Acceptance rate per head is a first-class metric, and it is defined as **greedy acceptance against head 1** (I27): head $j$'s draft of $x_{t+j}$, made at position $t$, is *accepted* when it equals head 1's own greedy prediction of $x_{t+j}$, made at position $t+j-1$. Head 1's prediction is the main head itself, `head(h)` = $\mathrm{RMSNorm}_{out}(h)\,E^\top$, output norm included (I34: the code before 2026-10-21 omitted the norm). This is the quantity H13's thresholds (ADR-013) are written against; it is not top-1 accuracy against the ground-truth token, which is logged beside it under a distinct name (`mtp_accept_h*` vs `mtp_top1_h*`). The two differ because a draft is accepted when it agrees with the verifier, not when it is right, and acceptance is the larger. The quantity that determines speculative-decode speed-up is the *expected accepted run length* per verify pass — sequential, stopping at the first rejection — which `scripts/analysis/probe_mtp_acceptance.py` reports beside the per-head marginals.

**L3b — forward MTP curriculum (ADR-036; I20's recovery variant).** The heads, adapters, subsampling and loss weights are L3's; only the training schedule changes. The token budget is split into $m$ equal phases. In phase $i$ ($i$ = 1..$m$) heads $2..i$ train, so phase 1 is next-token only and head $m$ trains in the last $1/m$ of the budget (the NTP → MTP forward curriculum of Aynetdinov et al. 2025, `05`). Each position trains exactly one of the heads active in its phase, so a phase costs at most one extra logits pass, and phase 1 costs none. Inactive heads keep their zero-initialised adapters and receive a zero gradient, so DDP sees every parameter. Evaluation always runs every head, so acceptance is reported at every eval and scored at the end. Config: `mtp.curriculum: none | forward`.

**L3c — sequential MTP modules (ADR-039; DeepSeek-V3 style).** L3 with each independent head $j$ = 2..$m$ replaced by a module: $z^{(j)}_t = W^{(j)}_p[\mathrm{RMSNorm}(h^{(j-1)}_t);\ \mathrm{RMSNorm}(E\,x^{in,j}_t)]$ ($W_p$: $2d \to d$; $h^{(1)}$ = the trunk's final hidden state), $h^{(j)} = \mathrm{Block}^{(j)}(z^{(j)})$ (one dense parallel block, $d_{ff}$ = `mtp.module_d_ff` = 2048, causal over all positions), logits $\mathrm{RMSNorm}^{(j)}(h^{(j)})\,E^\top$, predicting $x_{t+j}$. **Training** is teacher-forced: $x^{in,j}_t = x_{t+j-1}$. Every module runs on every position, and each valid position trains exactly one module's loss (ADR-012's subsampling), so the extra logits cost stays one pass. **Evaluation and decode** use the *anchored greedy chain*: $x^{in,2}_t$ = head 1's greedy prediction at $t$, and $x^{in,j}_t$ = module $j-1$'s draft at $t$. A module's state at an earlier anchor is the one computed when that position was the anchor, and it is kept. Drafts are therefore only ever embeddings at the anchor, never attended positions (I26). Decode costs $m-1$ dependent single-position block passes per verify cycle, where independent heads need one pass. Config: `mtp.style: sequential`, layered arch only, no curriculum. About +22 M parameters at $m$ = 4.

## 8. Numerics and sparsity (note P3)
- Precision ladder: BF16 → FP8 weights+activations (block scaling) → FP4 weights (NVFP4-style) — separate ladder steps.
- Sparsity (ADR-019, accepted; author's Q7): weights only, no activation sparsity; after 1 % of the token budget, derive a 2:4 mask per expert weight matrix by magnitude and keep it fixed. Compared against dense at matched FLOPs (dense-equivalent width doubles). Periodic mask updates (RigL) are out of scope.
- Weight-tied recurrence: monitor residual-norm growth across $j$; use the norm modulation of §4.2 and, if needed, a learned per-iteration residual scale.

## 9. Per-tenant adapters (note P18)
- Tenant id $\tau$ travels with the token. Adapter: rank-$r_a$ LoRA on the shared block's $W_Q$, $W_O$ and router projection $W_q$ (not on experts), applied per vector via batched-gather matmul.
- Tenant experts: extra experts unlocked by $\mu_\tau$; trained on tenant data with the spine frozen.
- Tenant memory entries: appended to the knowledge table with the tenant tag.

## 10. Accounting (per token, per iteration, both streams unless noted; FLOPs count multiply-add as 2)
- Attention projections: Q and O on both streams: $2 \cdot 2 \cdot 2 d^2$; K and V on $c$ only: $2 \cdot 2\, d\, H_{kv} d_h$.
- Attention scores: $2 \cdot 2\, d\,(W + |\mathcal{G}_{visible}|)$ per stream, with $|\mathcal{G}_{visible}| = K_{idx} B_{idx}$ once indexed. **Budget convention (ADR-027):** at the training context un-indexed, $W + |\mathcal{G}_{visible}|$ averages $(L+1)/2$ = 1024 keys at $L$ = 2048; that is the figure every `06 §3` anchor uses.
- KV bytes: persistent $2 H_{kv} d_h b_{kv}$ per token (one $\mathcal{G}$ entry); transient $\le W \cdot r_{max} \cdot 2 H_{kv} d_h b_{kv}$ per in-flight sequence.
- MoE: $2 \cdot k \cdot 3\, d\, d_{ff}\, L_e$ per stream; router $O(d_r \sqrt{N_e})$.
- Memory (ADR-053): $2 (d + d_e) d_m + 2 d_m \sqrt{N_m} + 2 k_m d_{enc} + 2 d_{enc} d$ per stream (query, sub-key scores, weighted sum, read-out; the 1,024-candidate top-$k$ is not counted) — ≈ 1.70 MFLOP per token-iteration at `small`/`screen`. The table is data, not parameters; the trainable parameters are $(d + d_e) d_m + d_{enc} d_m / 2 + d_{enc} d$ ($W_m$, $h^{1,2}_\theta$, $W_v$). With fixed keys (L8k, ADR-056) the $h^{1,2}_\theta$ term is replaced by one scalar τ; FLOPs are unchanged (the ½‖k‖² bias is not counted). L8b (ADR-057): $2 (d + d_e) d_m + 2 d_m K + 2 K d_{enc} + 2 d_{enc} d + 2 d_{enc} d_m K / s$ (query, scores over the $K$ neighbours, weighted sum, read-out, the neighbour key map amortised over a boundary of $s$ tokens) ≈ 1.51 MFLOP per token-iteration; trainable $(d + d_e) d_m + d_{enc} d_m + d_{enc} d$ ($W_m$, $W_\kappa$, $W_v$). L8b-pv (ADR-060), maps hoisted to the boundary: $2 (d + d_e) d_m + 2 d_m K + 2 K d$ per token-iteration plus $(2 d_{enc} d_m + 2 d_{enc} d) K / s$ once per token (≈ 0.227 MFLOP per token-iteration + 0.69 MFLOP per token, ≈ 2.5 MFLOP per token at $r$ = 8; the costmodel spreads the per-token term over $r_{max}$ iterations); same parameters; width 832.
- Prefill: $c$ only → drop the per-stream doubling → ≈ ½ of decode per token.
- Fabric bytes per token per iteration (activations): $2 \cdot k \cdot d \cdot b_{act}$ **per stream** (dispatch + combine; two streams double it — ADR-027), before multicast/reduction dedup.

Worked examples for the Tier-A `small` config and for a note-scale config ($d$ = 8192, $U$ = 64, $s_{min}$ = 256 → $d_{ff}$ = 16384, $N_e$ = 65 536, $k$ = 8, $r_{max}$ = 128, $L_e$ = 1: ≈ 0.4 B params per expert, ≈ 13 GFLOP per token per iteration for two streams) live in `costmodel/` and must match `docs/02 §2`.

## 11. Config schema (YAML sketch)
```yaml
model:
  d: 768
  heads: 12
  kv_heads: 4
  head_dim: 64
  vocab: 32000
  early_blocks: 2
  final_blocks: 2
  pred_only_final: 1
  middle:
    r_min: 2
    r_max: 8                       # 16 at `medium`
    depth_embed: 64
    per_iter_lora_rank: 0          # 16 = L5b (ADR-032)
    shared_attention: true         # false = L5c, one attention block per iteration (ADR-032)
    h_every: 0                     # K; 8 = L5e, a dense H block after iteration K/2 (ADR-034)
    h_d_ff: 2048                   # H block's SwiGLU width (L5e)
    # input_mix: residual | attention_residual                # proposed L5f (03 s2.1)
  streams:
    two_stream: false              # true = L4 (optional, last ladder step)
    p_sees_own_context: true       # false = L4b
  router:
    k: 2                           # 4 in the n_experts=128 variant
    n_experts: 8                   # author's local default; 128 = parameter-matched H6 variant; 1 = dense recurrent block
    product_keys: true
    hierarchical: false
    balance: aux_free
    segment_aux: mean              # ADR-038; sum = runs before it (111, 134/135, 159), which configs without the key do not reproduce
    # balance (ADR-089): aux_free | eqb_iteration | eqb_step. New arms with n_experts >= 128 set eqb_step; n_experts = 8 keeps aux_free;
    # presets keep aux_free so that runs before ADR-089 reproduce; eqb_iteration is rejected
  experts:
    unit_width: 4                  # U (simulated)
    tile_min: 128                  # s_min
    d_ff: null                     # derived unless overridden
    layers: 1                      # L_e
    granularity: 1                 # g
  attention:
    window: 512                    # local range W (in-flight / segment)
    global_source: per_iteration   # L5 baseline; final_vector = v2 design (L5d, ADR-021)
    segment_memory_grad: stop      # ADR-023: stop | through
    prev_segment_local: false      # ADR-022
    kv_share_every: 1              # L6b (transient local caches only)
    index: { enabled: false, block: 16, topk: 32, indexer_dim: 32 }
    # proposed (Embla follow-ups, 03 s2.1; not built):
    #   global_source: bridged + bridge_iteration: int          # L5h (ADR-062)
    #   rope_scope: all | local | none                          # L5d-nope (ADR-063); all = current
    #   global_scoring: softmax | relu2                         # L9-relu2 (needs ADR-008 amended)
    #   schedule: [F,S,S,S, F,S,S,S]; k_sel: 1024               # L5g
  memory: { enabled: false, n_entries: 1048576, grid: 1024, key_dim: 128, topk: 32, half_topk: 32, values: parametric,   # L8 (ADR-053)
            encoder: bge-base-en-v1.5, source: wiki-20231101-lead, table: /mnt/nvme/memory/wiki-20231101-lead, encoder_finetune: false,
            query_aux: null, keys: learned }   # GPU product-key memory (L8); L8b = chunk retrieval; L8c = encoder fine-tune
            # L8k (ADR-056): keys: pca_fixed (frozen per-half PCA-64 of the codebooks, distance score, learned tau); learned = L8/L8q
            # L8b (ADR-057): mode: retrieved, retrieval: { stride: 16, window: 32, min_tokens: 8, k: 8 }; mode: product_key = L8 (closed)
            # L8q (ADR-055): query_aux: { lambda_q: 0.1, chunk: 64, teacher: bge-base-en-v1.5 }; null = off
  halting: { mode: fixed, ponder_cost: 0.0, output: last, halted_kv: once,   # mode: fixed | act (L6) | expert (L6c)
             gate: true,                     # ADR-041/042: scale updates by the running probability (act) or the score (expert)
             survival: linear, survival_last: 0.3, tau_momentum: 0.99 }   # L6c schedule s_j and threshold EMA (ADR-042)
  mtp: { m: 4, style: independent, subsample: auto, curriculum: none, module_d_ff: 2048 }   # ADR-012; m: 1 disables; curriculum: forward = L3b (ADR-036); style: sequential = L3c (ADR-039, layered only)
  # engram (proposed L8e, ADR-065): { enabled: false, rows: 2097152, ngrams: [2, 3], placement: host | gpu }
  numerics: { dtype: bf16, sparsity_2_4: false }   # mask, when on, is fixed after 1% of tokens (ADR-019)
  tenants: { lora_rank: 0 }
```

## 12. Dependencies
Accepted: ADR-001 ($U$ abstract), ADR-002 (stream visibility), ADR-003 (depth conditioning), ADR-004 (router shape), ADR-009 (parametric memory values), ADR-010 (last state), ADR-011 (halted-token KV once), ADR-016 (lockstep training), ADR-017 (per-iteration KV), ADR-018 (local expert count), ADR-019 (weight-only fixed 2:4 mask), ADR-020 (two streams optional), ADR-021 (v2 attention: local per-iteration, global final-vector). ADR-022 (sliding local window), ADR-007 (prefill = learned depth rule), ADR-008 (one softmax), ADR-041 (gated ACT, L6), ADR-042 (threshold expert-choice depth, L6c), ADR-006 (dense skeleton), ADR-012 (independent MTP heads), ADR-023 (stop-gradient memory), ADR-025/026/027 (widths, L4 budget, key convention), ADR-013/014/015 (thresholds, corpus, envelope). ADR-029 (reference-implementation decisions, `model/README.md`). ADR-089 (EQB per step for $N_e$ ≥ 128; accepts ADR-064 in reduced scope). Pending: ADR-007, 008, 024; ADR-065 (Embla follow-up, proposed 2026-11-18; ADR-062 accepted by ADR-085, ADR-063 withdrawn, ADR-064 accepted by ADR-089). Open: Q9 (indexer is ours; the index lives over $\mathcal{G}$), Q11, Q12.
