"""Training FLOPs per token *as built* (ADR-093, ADR-096 §6).

`solve.py` sizes the expert width against a budget charged at 1024 keys per query for every
attention block (ADR-027). The presets do not all attend that many: L5d's skeleton attends
within its 512-token segment, the global cache grows segment by segment, L5g's sparse
iterations read k_sel of it, and some arms add work the solve never sees (L5e's H block,
L5f's mixes, L5g's scoring pass, L8e's projection, the cache's own K/V projection). This module
counts, per block, the keys the reference implementation actually attends and, per arm, the
extra passes, so every arm's training cost can be quoted beside its loss.

Convention (the costmodel's, `docs/01 §10`): a multiply-add is 2 FLOPs; matmuls only (norms,
softmax, rotary and elementwise ops are not counted); the output head and the embedding are
excluded; training = 3 × the forward of everything that takes a gradient, plus 1 × the
no-grad passes; activation recomputation is not counted. Mean keys per query over a causal
range of n tokens is (n + 1) / 2.

Three figures per arm:
- `training`: the arm as specified (L5g's sparse iterations read only the selected keys).
- `executed`: what the reference implementation computes. It differs only for L5g, whose
  sparse iterations mask the cache rather than skip it (`model/middle.py`).
- `outside`: forward FLOPs per token spent outside the model and outside every budget:
  L8b's retrieval (the frozen encoder on each boundary's query, plus the exact search).

Pure functions; the argument is a `model.config.ModelCfg` (imported for typing only, so
`model.config`'s own import of the costmodel stays acyclic).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from costmodel.config import Model as CmModel
from costmodel.flops import memory_flops

if TYPE_CHECKING:
    from model.config import ModelCfg

# L8b's frozen query encoder (BAAI/bge-base-en-v1.5, `docs/01 §4.6`): 12 layers, width 768,
# FF 3072. Its weights are fixed by the table build, so these are the encoder's, not a guess.
ENCODER_LAYERS = 12
ENCODER_D = 768
ENCODER_FF = 3072


@dataclass(frozen=True)
class AsBuilt:
    """Per-token FLOPs of one arm (forward figures; see the module docstring)."""

    context: int
    skeleton: float  # early + final blocks (layered: all blocks), forward
    middle: float  # r_max middle-block iterations, forward
    extra: float  # passes with a gradient beyond those (H block, mixes, G entries, W_e, MTP)
    no_grad: float  # forward-only passes (L5g's scoring pass)
    masked: float  # attention computed but masked out (L5g's S iterations), forward
    outside: float  # L8b retrieval: encoder + search, forward, outside the count
    parts: dict[str, float] = field(default_factory=dict)

    @property
    def forward(self) -> float:
        return self.skeleton + self.middle + self.extra + self.no_grad

    @property
    def training(self) -> float:
        """3 × forward of the trained passes, plus the no-grad passes once."""
        return 3.0 * (self.skeleton + self.middle + self.extra) + self.no_grad

    @property
    def executed(self) -> float:
        """`training` plus the masked attention the reference implementation still computes."""
        return self.training + 3.0 * self.masked


def causal_keys(n: int) -> float:
    """Mean keys per query over a causal range of n tokens."""
    return (n + 1) / 2


def attention_flops(cfg: ModelCfg, n_keys: float, lora_rank: int = 0) -> float:
    """One attention block for one query: Q, K, V, O projections (+ L5b's adapters) and
    the score / value products over `n_keys` keys."""
    a, d = cfg.attention, cfg.d
    qw, kvw = a.heads * a.head_dim, a.kv_heads * a.head_dim
    proj = 2 * (2 * d * qw + 2 * d * kvw)
    if lora_rank:  # L5b: A_j B_j on each of the four projections (ADR-032)
        proj += 2 * lora_rank * ((d + qw) + 2 * (d + kvw) + (qw + d))
    return float(proj + 2 * 2 * qw * n_keys)


def swiglu_flops(d: int, d_ff: int) -> float:
    return float(2 * 3 * d * d_ff)


def moe_flops(cfg: ModelCfg, depth_dim: int) -> float:
    """Routed experts (k g active of width d_ff / g), shared experts, and the router
    (query projection plus plain or product key scores)."""
    e, r, d = cfg.experts, cfg.router, cfg.d
    width = cfg.expert_width() // e.granularity
    active = r.k * e.granularity + e.n_shared
    experts = active * swiglu_flops(d, width) * e.layers
    d_in = d + (depth_dim if r.use_depth_embed else 0)
    n_sub = r.n_experts * e.granularity
    n_keys = _isqrt_ceil(n_sub) if r.product_keys else n_sub
    return float(experts + 2 * d_in * r.d_r + 2 * r.d_r * n_keys)


def dense_block_flops(cfg: ModelCfg, d_ff: int, n_keys: float) -> float:
    return attention_flops(cfg, n_keys) + swiglu_flops(cfg.d, d_ff)


def global_keys(cfg: ModelCfg, kind: str) -> float:
    """Mean keys per query in the global range of one iteration of kind F / S / L, over the
    segments of one context: segment s sees s × W entries of G (ADR-021)."""
    a = cfg.attention
    if not a.has_global or kind == "L":
        return 0.0
    w = a.window
    sizes = [s * w for s in range(cfg.context // w)]
    if kind == "S":
        sizes = [min(a.k_sel, n) for n in sizes]
    return sum(sizes) / len(sizes)


def retrieval_flops(cfg: ModelCfg) -> float:
    """L8b's retrieval per model token: one encoder forward over a <= window-token query and
    an exact inner-product search over the table, once per boundary of `stride` tokens."""
    mc = cfg.memory
    if not (mc.enabled and mc.mode == "retrieved" and mc.retrieval is not None):
        return 0.0
    rc = mc.retrieval
    n = rc.window
    layer = (
        2 * (4 * ENCODER_D * ENCODER_D + 2 * ENCODER_D * ENCODER_FF) * n
        + 2 * 2 * ENCODER_D * n * n  # bidirectional attention: every query sees n keys
    )
    search = 2 * mc.n_entries * mc.encoder_dim
    return float((ENCODER_LAYERS * layer + search) / rc.stride)


def as_built_flops(cfg: ModelCfg) -> AsBuilt:
    """Per-token FLOPs of `cfg` at its own context, as the reference implementation runs it
    (fixed depth r_max; variable-depth arms are counted at their upper bound)."""
    a, m, d, t = cfg.attention, cfg.middle, cfg.d, cfg.context
    parts: dict[str, float] = {}
    if cfg.arch == "layered":
        keys = causal_keys(t)
        per = attention_flops(cfg, keys) + (
            moe_flops(cfg, 0) if cfg.ff == "moe" else swiglu_flops(d, cfg.dense_d_ff)
        )
        parts["blocks"] = cfg.layers * per
        extra = _mtp_flops(cfg, keys)
        if extra:
            parts["mtp"] = extra
        return AsBuilt(t, parts["blocks"], 0.0, extra, 0.0, 0.0, 0.0, parts)

    s = cfg.n_streams
    seg = a.window if a.has_global else t
    local = causal_keys(seg)  # L5: the whole context; L5d family: the segment (= the window)
    # skeleton: dense parallel blocks over their segment, K/V once, Q/O and scores per stream
    skel_attn = attention_flops(cfg, local)
    kv_once = 2 * 2 * d * a.kv_heads * a.head_dim
    skel = (cfg.early_blocks + cfg.final_blocks) * (
        s * (skel_attn - kv_once) + kv_once + s * swiglu_flops(d, cfg.skeleton_width)
    )
    parts["skeleton"] = skel

    # the middle block, r_max iterations
    sched = a.schedule or ("F",) * m.r_max
    # the memory branch (L8 family) per iteration and stream; L8b-pv's per-boundary maps are
    # spread over r_max inside it (ADR-060)
    cm = CmModel(d=d, depth_embed=m.depth_embed, r_max=m.r_max, mem=cfg.cm_memory())
    mem_it = memory_flops(cm, 1)
    halt = 2 * (d + m.depth_embed)
    middle = masked = 0.0
    for kind in sched:
        g = global_keys(cfg, kind)
        att = attention_flops(cfg, local + g, m.per_iter_lora_rank)
        middle += s * (att - kv_once) + kv_once + s * moe_flops(cfg, m.depth_embed)
        middle += s * mem_it + halt
        if kind == "S":
            masked += s * 2 * 2 * a.heads * a.head_dim * (global_keys(cfg, "F") - g)
    parts["middle"] = middle

    extra = no_grad = 0.0
    if a.has_global:  # one G entry per token: the K/V projection of its source (L5h: bridge)
        parts["g_entry"] = kv_once
        extra += kv_once
    if m.h_every:  # L5e: the dense H block after iteration j = K/2 (mod K) (ADR-034)
        n_h = sum(1 for j in range(1, m.r_max + 1) if j % m.h_every == m.h_every // 2)
        parts["h_block"] = n_h * s * dense_block_flops(cfg, m.h_d_ff, local)
        extra += parts["h_block"]
    if m.input_mix == "attention_residual":  # L5f: scores and sum over j sources, then r + 1
        n_src = sum(range(1, m.r_max + 1)) + (m.r_max + 1)
        parts["mix"] = 2 * 2 * d * n_src
        extra += parts["mix"]
    if cfg.engram.enabled:  # L8e: W_e once per token (ADR-071)
        parts["engram"] = 2 * d * d
        extra += parts["engram"]
    if a.schedule and "S" in a.schedule:  # L5g: every F iteration scores all of G, no grad
        qw = a.heads * a.head_dim
        n_f = sum(1 for k in a.schedule if k == "F")
        parts["scoring"] = n_f * (2 * d * qw + 2 * qw * global_keys(cfg, "F"))
        no_grad += parts["scoring"]
    outside = retrieval_flops(cfg)
    if outside:
        parts["retrieval_outside"] = outside
    if masked:
        parts["masked"] = masked
    return AsBuilt(t, skel, middle, extra, no_grad, masked, outside, parts)


def _mtp_flops(cfg: ModelCfg, keys: float) -> float:
    """L3/L3b: each position trains one auxiliary head's d x d adapter (ADR-012); L3c: m - 1
    sequential modules over every position (2d -> d projection and a dense block). The extra
    logits passes are head FLOPs and excluded with the head."""
    mt, d = cfg.mtp, cfg.d
    if mt.m <= 1:
        return 0.0
    if mt.style == "sequential":
        return (mt.m - 1) * (2 * 2 * d * d + dense_block_flops(cfg, mt.module_d_ff, keys))
    return 2.0 * d * d


def _isqrt_ceil(n: int) -> int:
    r = math.isqrt(n)
    return r if r * r == n else r + 1
