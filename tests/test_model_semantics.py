"""Unit tests of `model/` against `docs/01`: shapes, causal masks, stream visibility
(ADR-002), local/global ranges (ADR-021/022/023), halting and ragged-depth
semantics (ADR-010/011), MTP subsampling (ADR-012), router balance, widths and
parameter counts (ADR-025). Everything runs on CPU at toy size."""

from __future__ import annotations

import dataclasses as dc
import math
from pathlib import Path

import pytest
import torch
from torch import nn

from costmodel.config import Attention as CmAttention
from costmodel.config import Experts as CmExperts
from costmodel.config import Model as CmModel
from costmodel.params import dense_baseline_params, total_params
from model.block import Block
from model.config import (
    HaltingCfg,
    MemoryCfg,
    ModelCfg,
    QueryAuxCfg,
    RetrievalCfg,
    StreamsCfg,
    ladder,
)
from model.layers import Expert, causal_mask, local_window_mask
from model.middle import IterState
from model.model import BigMoE
from model.moe import MoE

STEPS = [
    "L0",
    "L1",
    "L1-fg",
    "L2",
    "L3",
    "L3b",
    "L3c",
    "L5",
    "L5-ne1",
    "L5-ne13",
    "L5-pm",
    "L5-noej",
    "L5b",
    "L5c",
    "L5d",
    "L5d-nope",
    "L5d-nope-all",
    "L5h-jb1",
    "L5h-jb2",
    "L9-2b",
    "L9-relu2",
    "L5-eqb-iter",
    "L5-eqb-step",
    "L5g-fsss",
    "L5f",
    "L5-qat0",
    "L0-qat0",
    "L5e",
    "L6",
    "L6c",
    "L7-g4",
    "L7b",
    "L8",
    "L8q",
    "L8k",
    "L8b",
    "L8b-pv",
    "L4",
]

# L8 at toy size: a 4 x 4 random grid of 16-d vectors, 4 of 9 candidates read (ADR-053)
TOY_MEM = MemoryCfg(enabled=True, grid=4, key_dim=8, topk=4, half_topk=3, encoder_dim=16)
# L8q at toy size: chunks of 8 tokens in the 64-token context (ADR-055)
TOY_QA = QueryAuxCfg(chunk=8)
# L8b at toy size: a boundary every 8 tokens, queries of <= 16 tokens (>= 4), 4 neighbours
TOY_RC = RetrievalCfg(stride=8, window=16, min_tokens=4, k=4)


def tiny(step: str, **kw) -> ModelCfg:
    c = ladder(step)
    c = dc.replace(
        c,
        d=64,
        vocab=97,
        context=64,
        layers=3,
        dense_d_ff=128,
        attention=dc.replace(
            c.attention,
            heads=4,
            kv_heads=2,
            head_dim=16,
            window=16,
            # L5g: the schedule's first r_max = 3 letters, k_sel 8 of up to 48 G keys
            schedule=c.attention.schedule[:3],
            k_sel=8 if c.attention.k_sel else 0,
            # L5h: the bridge iteration within the tiny loop
            bridge_iteration=min(c.attention.bridge_iteration, 3),
        ),
        experts=dc.replace(c.experts, d_ff=32),
        # L5e: K = 4 so that H runs inside the tiny loop, once, after iteration 2
        middle=dc.replace(c.middle, r_max=3, depth_embed=8, h_every=4 if c.middle.h_every else 0),
        memory=dc.replace(
            TOY_MEM,
            query_aux=TOY_QA if c.memory.query_aux else None,
            keys=c.memory.keys,
            mode=c.memory.mode,
            retrieval=TOY_RC if c.memory.retrieval else None,
            hoist=c.memory.hoist,
        )
        if c.memory.enabled
        else c.memory,
    )
    c = dc.replace(c, **kw)
    c.validate()
    return c


def r_for(cfg: ModelCfg) -> int | None:
    return None if cfg.halting.mode != "fixed" else cfg.middle.r_max


# ---- shapes and the ladder ------------------------------------------------------------
@pytest.mark.parametrize("step", STEPS)
def test_every_rung_builds_and_trains_one_step(step: str) -> None:
    torch.manual_seed(0)
    cfg = tiny(step)
    m = BigMoE(cfg)
    toks = torch.randint(0, cfg.vocab, (2, cfg.context + 1))
    out = m.loss(toks, r=r_for(cfg))
    assert torch.isfinite(out.loss)
    out.loss.backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    h, ex = m.forward_hidden(toks[:, :-1], r=r_for(cfg))
    assert h.shape == (2, cfg.context, cfg.d)
    if cfg.arch == "recurrent":
        assert ex.r_map.shape == (2, cfg.context)
        assert (ex.r_map <= cfg.middle.r_max).all()


def test_derived_widths_follow_adr_025_027() -> None:
    assert ladder("L5").expert_width() == 896
    assert ladder("L5-ne128").expert_width() == 448
    assert ladder("L5-ne1").expert_width() == 1792
    assert ladder("L7b").expert_width() == 448  # L_e = 2 halves the width at matched FLOPs
    assert ladder("L5b").expert_width() == ladder("L5c").expert_width() == 896  # pinned, ADR-032
    assert ladder("L5-ne13").expert_width() == 896  # pinned, ADR-033
    assert ladder("L5e").expert_width() == 896  # pinned, ADR-034
    assert ladder("L5-pm").expert_width() == ladder("L5-ne128").expert_width() == 448  # ADR-035
    d = ladder("L7-g4").to_dict()["derived"]
    assert d["sub_expert_width"] == 224 and d["n_sub_experts"] == 32
    assert ladder("L1").expert_width() == 1024  # dense 2048 / k = 2


def test_l7_granularity_matches_l5() -> None:
    """ADR-047: g = 4 picks k*g sub-experts of width d_ff/g — same FLOPs, params, unit count."""
    from model.moe import MoE

    l5, l7 = ladder("L5"), ladder("L7-g4")
    assert l7.router.n_experts == l5.router.n_experts  # unit count
    d = l7.to_dict()["derived"]
    assert d["active_sub_experts"] == 8 and d["n_sub_experts"] == 32
    # active expert width per token: k * d_ff == (k g) * (d_ff / g)
    assert d["active_sub_experts"] * d["sub_expert_width"] == l5.router.k * l5.expert_width()
    with torch.device("meta"):
        m5, m7 = MoE(l5, depth_dim=0), MoE(l7, depth_dim=0)
    n5 = sum(p.numel() for p in m5.experts.parameters())
    n7 = sum(p.numel() for p in m7.experts.parameters())
    assert n5 == n7  # total expert params
    torch.manual_seed(0)
    moe = MoE(l7, depth_dim=0)
    route = moe.router(torch.randn(16, l7.d))
    assert route.idx.shape == (16, 8)
    assert all(len(set(row.tolist())) == 8 for row in route.idx)  # distinct sub-experts
    assert torch.allclose(route.gate.sum(-1), torch.ones(16))


def test_param_counts_match_costmodel() -> None:
    with torch.device("meta"):
        l5 = BigMoE(ladder("L5")).n_params()
        l0 = BigMoE(ladder("L0")).n_params()
    cm = CmModel(
        d=768,
        vocab=32000,
        early_blocks=2,
        final_blocks=2,
        r_max=8,
        attn=CmAttention(12, 4, 64),
        experts=CmExperts(n_e=8, k=2, d_ff=896, L_e=1),
    )
    ref = total_params(cm)
    assert abs(l5["total"] - ref["total"]) / ref["total"] < 0.005
    dense = dense_baseline_params(12, 768, CmAttention(12, 4, 64), 2048, 32000)
    assert abs(l0["total"] - dense["total"]) / dense["total"] < 0.005


# ---- masks --------------------------------------------------------------------------
def test_masks() -> None:
    m = causal_mask(4, 4, torch.device("cpu"))
    assert m.tolist() == [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]]
    w = local_window_mask(5, 2, torch.device("cpu"))
    assert w.int().tolist() == [
        [1, 0, 0, 0, 0],
        [1, 1, 0, 0, 0],
        [0, 1, 1, 0, 0],
        [0, 0, 1, 1, 0],
        [0, 0, 0, 1, 1],
    ]
    off = causal_mask(2, 5, torch.device("cpu"), offset=3)  # queries at absolute 3, 4
    assert off.int().tolist() == [[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]]


LEAK_STEPS = [
    "L0", "L1", "L1-fg", "L2", "L5", "L5b", "L5c", "L5d", "L5e", "L5f", "L5g-fsss", "L5g-fs7",
    "L5h-jb1", "L5h-jb2", "L5d-nope", "L9-2b", "L9-relu2", "L8", "L8e", "L8b", "L8b-pv",
]


def leak_cfg(step: str) -> ModelCfg:
    """`tiny(step)`; L8e with a 256-row GPU table (the host table is the trainer's)."""
    if step == "L8e":
        return dc.replace(
            tiny("L5"), engram=dc.replace(ladder("L8e").engram, rows=256, placement="gpu")
        )
    return tiny(step)


@pytest.mark.parametrize("train", [False, True], ids=["eval", "train"])
@pytest.mark.parametrize("step", LEAK_STEPS)
def test_no_future_leakage(step: str, train: bool) -> None:
    """Changing tokens >= t must not change hidden states at positions < t (ADR-096 §4).
    Zero-initialised parameters (the memory's W_v, the engram's W_e, L5f's mix queries, LoRA
    B, DepthNorm's modulation, the halting head) are set non-zero first, so a leak through a
    branch that starts at zero is not hidden. Train mode runs with gradients on, through the
    activation-checkpointed iterations, as the trainer does. Cut points fall inside segment 0,
    at a segment start and mid-segment (window 16)."""
    torch.manual_seed(0)
    cfg = leak_cfg(step)
    m = BigMoE(cfg).train(train)
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() and not p.any():
                p.normal_(0.0, 0.1)
    g = torch.Generator().manual_seed(1)
    toks = torch.randint(3, cfg.vocab, (2, cfg.context), generator=g)  # no EOS (id 2)
    r = r_for(cfg)

    def hidden(x: torch.Tensor) -> torch.Tensor:
        with torch.set_grad_enabled(train):
            h, _ = m.forward_hidden(x, r=r)
        return h.detach()

    base = hidden(toks)
    for t in (5, 16, 40):
        alt = toks.clone()
        alt[:, t:] = torch.randint(3, cfg.vocab, (2, cfg.context - t), generator=g)
        h = hidden(alt)
        assert torch.allclose(base[:, :t], h[:, :t], atol=1e-5), (step, t)
        assert not torch.allclose(base[:, t:], h[:, t:]), (step, t)


def test_final_vector_global_reaches_later_segments_only() -> None:
    """L5d: a token in segment 1 influences segment 2 through G; segment 2 never
    influences segment 1; and within a segment the local range is the window."""
    torch.manual_seed(0)
    cfg = tiny("L5d")  # window 16 -> 4 segments of 16
    m = BigMoE(cfg).eval()
    toks = torch.randint(0, cfg.vocab, (1, cfg.context))
    alt = toks.clone()
    alt[0, 3] = (alt[0, 3] + 1) % cfg.vocab  # segment 0
    with torch.no_grad():
        h1, _ = m.forward_hidden(toks, r=3)
        h2, _ = m.forward_hidden(alt, r=3)
    assert not torch.allclose(h1[0, 16:32], h2[0, 16:32])  # segment 1 sees it through G
    alt2 = toks.clone()
    alt2[0, 20] = (alt2[0, 20] + 1) % cfg.vocab  # segment 1
    with torch.no_grad():
        h3, _ = m.forward_hidden(alt2, r=3)
    assert torch.allclose(h1[0, :16], h3[0, :16], atol=1e-5)  # segment 0 unchanged


def test_segment_memory_gradient_knob() -> None:
    cfg = tiny("L5d")
    m = BigMoE(cfg)
    x = torch.randn(1, 16, cfg.d, requires_grad=True)
    pos = torch.arange(16)
    k, _ = m.middle.global_entry(x, pos)
    k.sum().backward()
    assert x.grad is None  # ADR-023 default: no gradient into the earlier segment's vectors
    assert m.middle.g_norm.weight.grad is not None  # but the cache's own parameters train
    cfg2 = tiny("L5d", attention=dc.replace(tiny("L5d").attention, segment_memory_grad="through"))
    m2 = BigMoE(cfg2)
    x2 = torch.randn(1, 16, cfg.d, requires_grad=True)
    k2, _ = m2.middle.global_entry(x2, pos)
    k2.sum().backward()
    assert x2.grad is not None and x2.grad.abs().sum() > 0


# ---- streams (ADR-002) ------------------------------------------------------------------
def test_context_stream_never_sees_the_prediction_stream() -> None:
    torch.manual_seed(0)
    cfg = tiny("L4")
    blk = Block(cfg, "dense", 128, "parallel").eval()
    c = torch.randn(1, 8, cfg.d)
    p1, p2 = torch.randn(1, 8, cfg.d), torch.randn(1, 8, cfg.d)
    pos = torch.arange(8)
    with torch.no_grad():
        c1, _, _ = blk(c, p1, pos)
        c2, _, _ = blk(c, p2, pos)
    assert torch.allclose(c1, c2)


@pytest.mark.parametrize("sees_own", [True, False])
def test_prediction_stream_visibility_of_own_context(sees_own: bool) -> None:
    torch.manual_seed(0)
    cfg = tiny("L4", streams=StreamsCfg(two_stream=True, p_sees_own_context=sees_own))
    blk = Block(cfg, "dense", 128, "parallel").eval()
    c = torch.randn(1, 8, cfg.d)
    p = torch.randn(1, 8, cfg.d)
    c_alt = c.clone()
    c_alt[0, 5] += 1.0
    pos = torch.arange(8)
    with torch.no_grad():
        _, p1, _ = blk(c, p, pos)
        _, p2, _ = blk(c_alt, p, pos)
    changed_at_5 = not torch.allclose(p1[0, 5], p2[0, 5])
    assert changed_at_5 == sees_own  # L4b: p_t sees c_{<t} only
    assert not torch.allclose(p1[0, 6:], p2[0, 6:])  # later positions see it either way
    assert torch.allclose(p1[0, :5], p2[0, :5])


# ---- ragged depth (ADR-010 / ADR-011) ----------------------------------------------------
def test_halted_tokens_keep_state_and_a_single_kv_entry() -> None:
    torch.manual_seed(0)
    base = tiny("L6", halting=HaltingCfg(mode="act", ponder_cost=0.0, epsilon=0.01))
    cfg = dc.replace(base, middle=dc.replace(base.middle, r_max=4))  # room for a 4th iteration
    m = BigMoE(cfg).eval()
    mid = m.middle
    b, t = 1, 16
    c = torch.randn(b, t, cfg.d)
    pos = torch.arange(t)
    # make the halting head fire: bias so that sigmoid ~ 1 for even positions, ~0 for odd
    with torch.no_grad():
        mid.halt.weight.zero_()
        mid.halt.bias.fill_(-20.0)
    st = IterState(
        c=c,
        p=None,
        active=torch.ones(b, t, dtype=torch.bool),
        r=torch.zeros(b, t, dtype=torch.long),
        cum_halt=torch.zeros(b, t),
        remainder=torch.zeros(b, t),
        frozen_kv=None,
        frozen=torch.zeros(b, t, dtype=torch.bool),
        loads=[],
    )
    # force even positions to halt after iteration 2 (= r_min) by seeding cum_halt
    st.cum_halt[0, ::2] = 1.0
    states, frozen_kvs = [], []
    with torch.no_grad():
        for j in range(1, 4):
            st, _ = mid.iteration(st, j, pos, None, force_active=False)
            states.append(st.c.clone())
            frozen_kvs.append(None if st.frozen_kv is None else st.frozen_kv[0].clone())
    even, odd = slice(0, None, 2), slice(1, None, 2)
    # even tokens halted at r = 2 (r_min): state after iteration 3 equals state after 2
    assert (st.r[0, even] == 2).all() and (st.r[0, odd] == 3).all()
    assert torch.allclose(states[2][0, even], states[1][0, even])
    assert not torch.allclose(states[2][0, odd], states[1][0, odd])
    # their K/V were frozen at iteration 3 (the first after halting) and are marked frozen
    assert st.frozen[0, even].all() and not st.frozen[0, odd].any()
    assert frozen_kvs[1] is None and frozen_kvs[2] is not None
    # a further iteration must reuse the frozen K/V unchanged
    with torch.no_grad():
        st4, _ = mid.iteration(st, 4, pos, None, force_active=False)
    assert torch.equal(st4.frozen_kv[0][:, :, even], frozen_kvs[2][:, :, even])
    assert torch.allclose(st4.c[0, even], states[1][0, even])


def test_fixed_mode_runs_exactly_r_iterations() -> None:
    cfg = tiny("L5")
    m = BigMoE(cfg).eval()
    toks = torch.randint(0, cfg.vocab, (2, cfg.context))
    with torch.no_grad():
        _, ex = m.forward_hidden(toks, r=2)
    assert (ex.r_map == 2).all()
    assert len(ex.loads) == 2


# ---- L6: gated ACT (ADR-041) ------------------------------------------------------------
@pytest.mark.parametrize("gate", [True, False])
def test_act_gate_is_the_halting_heads_only_path_from_the_main_loss(gate: bool) -> None:
    torch.manual_seed(0)
    base = tiny("L6")
    cfg = dc.replace(base, halting=dc.replace(base.halting, ponder_cost=0.0, gate=gate))
    m = BigMoE(cfg).train()
    toks = torch.randint(0, cfg.vocab, (2, cfg.context + 1))
    m.loss(toks).main.backward()
    g = m.middle.halt.weight.grad
    moved = g is not None and bool(g.abs().sum() > 0)
    assert moved == gate  # ungated, the loss cannot see h (ADR-010's last state only)


def test_act_gate_is_graves_mean_field_output() -> None:
    """With the gate, the last state equals c0 + sum_j (1 - H^(j-1)) * Delta_j, i.e. Graves's
    halting-weighted mean of the states when no token halts inside the loop."""
    torch.manual_seed(0)
    cfg = tiny("L6", halting=HaltingCfg(mode="act", ponder_cost=0.0, epsilon=0.01))
    m = BigMoE(cfg).eval()
    mid = m.middle
    b, t = 1, 8
    pos = torch.arange(t)
    c0 = torch.randn(b, t, cfg.d)
    st = IterState(
        c=c0,
        p=None,
        active=torch.ones(b, t, dtype=torch.bool),
        r=torch.zeros(b, t, dtype=torch.long),
        cum_halt=torch.zeros(b, t),
        remainder=torch.zeros(b, t),
        frozen_kv=None,
        frozen=torch.zeros(b, t, dtype=torch.bool),
        loads=[],
    )
    with torch.no_grad():
        st1, _ = mid.iteration(st, 1, pos, None, force_active=False)
        st2, _ = mid.iteration(st1, 2, pos, None, force_active=False)
        # ungated reference for iteration 2 from the same input state
        ref = dc.replace(cfg, halting=dc.replace(cfg.halting, gate=False))
        mid.cfg = ref
        st2u, _ = mid.iteration(dc.replace(st1, loads=[]), 2, pos, None, force_active=False)
        mid.cfg = cfg
    assert st1.active.all() and st2.active.all()  # nothing halts at the init bias
    w = (1 - st1.cum_halt)[..., None]
    assert torch.allclose(st2.c, st1.c + w * (st2u.c - st1.c), atol=1e-5)


# ---- L6c: expert-choice depth by learned thresholds (ADR-042) -------------------------------
def tiny_l6c(r_max: int = 3, **halting) -> ModelCfg:
    base = tiny("L6c")
    return dc.replace(
        base,
        middle=dc.replace(base.middle, r_max=r_max),
        halting=dc.replace(base.halting, **halting),
    )


def test_l6c_survival_schedule_has_mean_depth_5_55() -> None:
    h = ladder("L6c").halting
    s = [h.survival_fraction(j, 2, 8) for j in range(1, 9)]
    assert s[:2] == [1.0, 1.0] and abs(s[-1] - 0.3) < 1e-9
    assert abs(sum(s) - 5.55) < 1e-9


@pytest.mark.parametrize("train", [False, True])
def test_l6c_is_causal(train: bool) -> None:
    """Perturbing token t changes no hidden state before t, in training and in evaluation."""
    torch.manual_seed(0)
    cfg = tiny_l6c()
    m = BigMoE(cfg).train(train)
    m.middle.depth_tau[3] = 0.5  # a threshold that splits the toy scores
    toks = torch.randint(0, cfg.vocab, (1, cfg.context))
    t = 40
    alt = toks.clone()
    alt[0, t] = (alt[0, t] + 1) % cfg.vocab
    outs = []
    for x in (toks, alt):
        m.middle._tau_sum = m.middle._tau_n = None  # same tau for both passes
        with torch.no_grad():
            outs.append(m.forward_hidden(x))
    (h1, ex1), (h2, _) = outs
    assert set(ex1.r_map.unique().tolist()) == {2, 3}  # some tokens stopped at r_min
    assert torch.allclose(h1[0, :t], h2[0, :t], atol=1e-5)
    assert not torch.allclose(h1[0, t:], h2[0, t:])


def test_l6c_stopped_tokens_stay_stopped_and_keep_their_state() -> None:
    torch.manual_seed(0)
    cfg = tiny_l6c(r_max=5)
    m = BigMoE(cfg).eval()
    mid = m.middle
    mid.depth_tau[3:] = 0.5
    b, t = 2, 16
    pos = torch.arange(t)
    st = IterState(
        c=torch.randn(b, t, cfg.d),
        p=None,
        active=torch.ones(b, t, dtype=torch.bool),
        r=torch.zeros(b, t, dtype=torch.long),
        cum_halt=torch.zeros(b, t),
        remainder=torch.zeros(b, t),
        frozen_kv=None,
        frozen=torch.zeros(b, t, dtype=torch.bool),
        loads=[],
    )
    with torch.no_grad():
        for j in range(1, 6):
            prev = st
            st, _ = mid.iteration(st, j, pos, None, force_active=False)
            assert not (st.active & ~prev.active).any()  # nested
            stopped = ~st.active
            assert torch.equal(st.c[stopped], prev.c[stopped]) or j <= 2
            assert (st.r[stopped] == prev.r[stopped]).all() or j <= 2
    assert (st.r >= 2).all() and (st.r < 5).any()


def test_l6c_thresholds_move_only_in_training() -> None:
    torch.manual_seed(0)
    cfg = tiny_l6c()
    m = BigMoE(cfg)
    toks = torch.randint(0, cfg.vocab, (2, cfg.context))
    assert torch.isnan(m.middle.depth_tau[3])
    m.train()
    with torch.no_grad():
        m.forward_hidden(toks)
        assert torch.isnan(m.middle.depth_tau[3])  # queued, not applied (recompute-safe)
        m.forward_hidden(toks)
    tau = m.middle.depth_tau.clone()
    assert torch.isfinite(tau[3])
    m.eval()
    with torch.no_grad():
        m.forward_hidden(toks)
        m.forward_hidden(toks)
    assert torch.equal(m.middle.depth_tau.nan_to_num(), tau.nan_to_num())


def test_l6c_mean_depth_follows_the_schedule() -> None:
    torch.manual_seed(0)
    cfg = tiny_l6c(r_max=8, tau_momentum=0.5)
    m = BigMoE(cfg).train()
    with torch.no_grad():
        for _ in range(25):
            _, ex = m.forward_hidden(torch.randint(0, cfg.vocab, (8, cfg.context)))
    want = sum(cfg.halting.survival_fraction(j, 2, 8) for j in range(1, 9))  # 5.55
    assert abs(float(ex.r_map.float().mean()) - want) < 0.5


# ---- MTP (ADR-012) ------------------------------------------------------------------------
def test_mtp_subsampling_covers_every_position_once() -> None:
    torch.manual_seed(0)
    cfg = tiny("L3", mtp=dc.replace(tiny("L3").mtp, m=2))  # one auxiliary head -> all positions
    m = BigMoE(cfg).eval()
    toks = torch.randint(0, cfg.vocab, (2, cfg.context + 1))
    h, _ = m.forward_hidden(toks[:, :-1])
    aux, metrics = m.mtp.aux_losses(h, toks, m.emb.weight, m.out_norm, None)
    # manual: head 2 predicts x_{t+2} for t < T - 2, over all such positions
    valid = cfg.context - 2
    hs = m.mtp.adapters[0](h[:, :valid])
    logits = hs @ m.emb.weight.t()
    ref = torch.nn.functional.cross_entropy(
        logits.reshape(-1, cfg.vocab).float(), toks[:, 2 : 2 + valid].reshape(-1)
    )
    assert torch.allclose(aux, cfg.mtp.lambdas[1] * ref, atol=1e-5)
    # I27: both metrics logged under names that cannot be confused, and acceptance is
    # agreement with head 1's prediction of the same token from position t+1.
    assert "mtp_acc_h2" not in metrics
    draft = logits.argmax(-1)  # head 2's draft of x_{t+2}, made at t
    top1 = (draft == toks[:, 2 : 2 + valid]).float().mean()
    pred1 = m.head(h).argmax(-1)  # head 1 = the main head, output norm included (I34)
    accept = (draft == pred1[:, 1 : 1 + valid]).float().mean()
    assert abs(metrics["mtp_top1_h2"] - float(top1)) < 1e-6
    assert abs(metrics["mtp_accept_h2"] - float(accept)) < 1e-6


def test_mtp_full_trains_every_head_on_every_position() -> None:
    """L3-full (I27 #3): subsample = 1.0 gives each head the full-position loss."""
    torch.manual_seed(0)
    cfg = tiny("L3", mtp=dc.replace(tiny("L3").mtp, m=3, subsample=1.0))
    m = BigMoE(cfg).eval()
    toks = torch.randint(0, cfg.vocab, (2, cfg.context + 1))
    h, _ = m.forward_hidden(toks[:, :-1])
    aux, metrics = m.mtp.aux_losses(h, toks, m.emb.weight, m.out_norm, None)
    valid = cfg.context - 3
    ref = 0.0
    for j in (2, 3):
        logits = m.mtp.adapters[j - 2](h[:, :valid]) @ m.emb.weight.t()
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, cfg.vocab).float(), toks[:, j : j + valid].reshape(-1)
        )
        assert abs(metrics[f"mtp_loss_h{j}"] - float(loss)) < 1e-5
        ref = ref + cfg.mtp.lambdas[j - 1] * loss
    assert torch.allclose(aux, ref, atol=1e-5)


# ---- router and MoE ---------------------------------------------------------------------
def test_router_gates_loads_and_bias_controller() -> None:
    torch.manual_seed(0)
    cfg = tiny("L1")
    moe = MoE(cfg)
    u = torch.randn(50, cfg.d)
    route = moe.router(u)
    assert route.idx.shape == (50, cfg.router.k)
    assert torch.allclose(route.gate.sum(-1), torch.ones(50), atol=1e-5)
    assert torch.allclose(route.load.sum(), torch.tensor(1.0))
    before = moe.router.bias.clone()
    load = torch.zeros(cfg.router.n_experts)
    load[0] = 1.0  # expert 0 takes everything
    moe.router.update_bias(load)
    assert moe.router.bias[0] < before[0] and (moe.router.bias[1:] > before[1:]).all()


def test_moe_with_one_expert_is_that_expert() -> None:
    torch.manual_seed(0)
    cfg = tiny("L5-ne1")
    moe = MoE(cfg)
    u = torch.randn(3, 5, cfg.d)
    y, _ = moe(u)
    assert torch.allclose(y, moe.experts[0](u), atol=1e-6)


def test_two_layer_expert_has_residual_and_norm() -> None:
    e = Expert(8, 16, layers=2)
    assert len(e.ffs) == 2 and len(e.norms) == 1
    x = torch.randn(4, 8)
    assert e(x).shape == (4, 8)


# ---- per-iteration attention: L5b / L5c (ADR-032) -----------------------------------------
def test_l5b_starts_as_l5_and_adds_the_stated_parameters() -> None:
    """B_j = 0 at init: L5b with L5's weights computes exactly L5."""
    torch.manual_seed(0)
    cfg_b = tiny("L5b")
    m_b = BigMoE(cfg_b).eval()
    m_5 = BigMoE(tiny("L5")).eval()
    missing, unexpected = m_5.load_state_dict(m_b.state_dict(), strict=False)
    assert not missing and unexpected and all(".lora." in k for k in unexpected)
    toks = torch.randint(0, cfg_b.vocab, (2, cfg_b.context))
    with torch.no_grad():
        hb, _ = m_b.forward_hidden(toks, r=cfg_b.middle.r_max)
        h5, _ = m_5.forward_hidden(toks, r=cfg_b.middle.r_max)
    assert torch.allclose(hb, h5, atol=1e-6)
    a = cfg_b.attention
    q_o = 2 * (cfg_b.d + a.heads * a.head_dim)
    k_v = 2 * (cfg_b.d + a.kv_heads * a.head_dim)
    expected = cfg_b.middle.r_max * cfg_b.middle.per_iter_lora_rank * (q_o + k_v)
    assert sum(p.numel() for k, p in m_b.named_parameters() if ".lora." in k) == expected


def test_l5b_adapter_of_iteration_j_acts_only_from_iteration_j() -> None:
    torch.manual_seed(0)
    cfg = tiny("L5b")
    m = BigMoE(cfg).eval()
    toks = torch.randint(0, cfg.vocab, (1, cfg.context))
    with torch.no_grad():
        h1, _ = m.forward_hidden(toks, r=1)
        h2, _ = m.forward_hidden(toks, r=2)
        m.middle.attn.lora["q"].b[1].normal_()  # iteration 2's adapter only
        h1b, _ = m.forward_hidden(toks, r=1)
        h2b, _ = m.forward_hidden(toks, r=2)
    assert torch.allclose(h1, h1b)
    assert not torch.allclose(h2, h2b)


def test_l5_ne13_matches_l5c_params_at_l5_flops() -> None:
    """ADR-033: same k and width as L5 (so the same FLOPs), parameters within 1 % of L5c."""
    ne13, l5c = ladder("L5-ne13"), ladder("L5c")
    assert ne13.router.k == l5c.router.k == 2
    assert ne13.expert_width() == l5c.expert_width() == 896
    p13, pc = BigMoE(ne13).n_params()["total"], BigMoE(l5c).n_params()["total"]
    assert abs(p13 - pc) / pc < 0.01


def test_l5c_has_one_attention_per_iteration_and_shares_the_rest() -> None:
    torch.manual_seed(0)
    cfg = tiny("L5c")
    m = BigMoE(cfg).eval()
    m_5 = BigMoE(tiny("L5"))
    per_attn = sum(p.numel() for p in m.middle.attn.parameters())
    assert m.n_params()["total"] - m_5.n_params()["total"] == (cfg.middle.r_max - 1) * per_attn
    assert {id(m.middle.attention_at(j)) for j in range(1, cfg.middle.r_max + 1)} == {
        id(x) for x in [m.middle.attn, *m.middle.attn_rest]
    }
    toks = torch.randint(0, cfg.vocab, (1, cfg.context))
    with torch.no_grad():
        h1, _ = m.forward_hidden(toks, r=1)
        h2, _ = m.forward_hidden(toks, r=2)
        m.middle.attn_rest[0].wq.weight.mul_(2.0)  # iteration 2's attention only
        h1b, _ = m.forward_hidden(toks, r=1)
        h2b, _ = m.forward_hidden(toks, r=2)
    assert torch.allclose(h1, h1b)
    assert not torch.allclose(h2, h2b)


@pytest.mark.parametrize("step", ["L5b", "L5c"])
def test_per_iteration_attention_recomputes_halted_kv(step: str) -> None:
    """ADR-011: with attention weights varying by iteration nothing is frozen; the halted
    token's state is held and its K/V comes from that state at every iteration."""
    torch.manual_seed(0)
    cfg = tiny(step, halting=HaltingCfg(mode="act", ponder_cost=0.0, epsilon=0.01))
    mid = BigMoE(cfg).eval().middle
    b, t = 1, 8
    st = IterState(
        c=torch.randn(b, t, cfg.d),
        p=None,
        active=torch.ones(b, t, dtype=torch.bool),
        r=torch.zeros(b, t, dtype=torch.long),
        cum_halt=torch.zeros(b, t),
        remainder=torch.zeros(b, t),
        frozen_kv=None,
        frozen=torch.zeros(b, t, dtype=torch.bool),
        loads=[],
    )
    with torch.no_grad():
        mid.halt.weight.zero_()
        mid.halt.bias.fill_(-20.0)
    st.cum_halt[0, ::2] = 1.0  # even tokens halt at r_min = 2
    with torch.no_grad():
        for j in range(1, 4):
            prev = st.c.clone()
            st, _ = mid.iteration(st, j, torch.arange(t), None, force_active=False)
    assert (st.r[0, ::2] == 2).all() and (st.r[0, 1::2] == 3).all()
    assert torch.allclose(st.c[0, ::2], prev[0, ::2])  # held state (ADR-010)
    assert st.frozen_kv is None and not st.frozen.any()


def test_per_iteration_attention_refuses_undefined_combinations() -> None:
    l5b = ladder("L5b")
    with pytest.raises(NotImplementedError):
        g = dc.replace(l5b.attention, global_source="final_vector")
        dc.replace(l5b, attention=g).validate()
    with pytest.raises(ValueError):
        dc.replace(l5b, middle=dc.replace(l5b.middle, shared_attention=False)).validate()


# ---- L5e: the slow dense H block (ADR-034) -------------------------------------------------
def test_l5e_h_acts_only_after_iteration_k_half() -> None:
    torch.manual_seed(0)
    cfg = tiny("L5e")  # K = 4 -> H after iteration 2
    m = BigMoE(cfg).eval()
    toks = torch.randint(0, cfg.vocab, (1, cfg.context))
    with torch.no_grad():
        h1, _ = m.forward_hidden(toks, r=1)
        h2, _ = m.forward_hidden(toks, r=2)
        for p in m.h_block.parameters():
            p.mul_(2.0)
        h1b, _ = m.forward_hidden(toks, r=1)
        h2b, _ = m.forward_hidden(toks, r=2)
    assert torch.allclose(h1, h1b)
    assert not torch.allclose(h2, h2b)


def test_l5e_h_writes_active_tokens_only() -> None:
    """ADR-010: a halted token keeps its state; H still reads it as a key."""
    torch.manual_seed(0)
    cfg = tiny("L5e")
    m = BigMoE(cfg).eval()
    b, t = 1, cfg.context
    c = torch.randn(b, t, cfg.d)
    active = torch.ones(b, t, dtype=torch.bool)
    active[0, ::3] = False
    st = IterState(
        c=c,
        p=None,
        active=active,
        r=torch.zeros(b, t, dtype=torch.long),
        cum_halt=torch.zeros(b, t),
        remainder=torch.zeros(b, t),
        frozen_kv=None,
        frozen=torch.zeros(b, t, dtype=torch.bool),
        loads=[],
    )
    with torch.no_grad():
        out = m._apply_h(st, torch.arange(t))
    assert torch.equal(out.c[~active], c[~active])
    assert not torch.allclose(out.c[active], c[active])


def test_l5e_adds_one_dense_block_of_the_stated_size() -> None:
    m_e, m_5 = BigMoE(tiny("L5e")), BigMoE(tiny("L5"))
    per_h = sum(p.numel() for p in m_e.h_block.parameters())
    assert m_e.n_params()["total"] - m_5.n_params()["total"] == per_h
    full = ladder("L5e")
    a = full.attention
    attn = 2 * full.d * a.heads * a.head_dim + 2 * full.d * a.kv_heads * a.head_dim
    ff = 3 * full.d * full.middle.h_d_ff
    n = sum(p.numel() for p in Block(full, "dense", full.middle.h_d_ff, "parallel").parameters())
    assert attn + ff <= n < attn + ff + 4 * full.d  # + norms
    assert abs(n - 6.29e6) < 0.01e6  # 01 §4.2


def test_l5e_refuses_undefined_combinations() -> None:
    base = ladder("L5e")
    with pytest.raises(NotImplementedError):
        g = dc.replace(base.attention, global_source="final_vector")
        dc.replace(base, attention=g).validate()
    with pytest.raises(NotImplementedError):
        dc.replace(base, middle=dc.replace(base.middle, shared_attention=False)).validate()
    with pytest.raises(ValueError):
        dc.replace(base, middle=dc.replace(base.middle, h_every=3)).validate()


# ---- L3b: forward MTP curriculum (ADR-036) -------------------------------------------------
def test_l3b_phases_switch_heads_on_in_order() -> None:
    m = BigMoE(tiny("L3b"))
    got = []
    for f in (0.0, 0.24, 0.25, 0.49, 0.5, 0.74, 0.75, 0.999):
        m.set_progress(f)
        got.append(m.mtp.active_heads)
    assert got == [0, 0, 1, 1, 2, 2, 3, 3]
    m3 = BigMoE(tiny("L3"))
    m3.set_progress(0.0)
    assert m3.mtp.active_heads == 3  # no curriculum: every head, always


@pytest.mark.parametrize("frac, trained", [(0.1, []), (0.3, [2]), (0.6, [2, 3]), (0.9, [2, 3, 4])])
def test_l3b_trains_only_the_active_heads(frac: float, trained: list[int]) -> None:
    torch.manual_seed(0)
    cfg = tiny("L3b")
    m = BigMoE(cfg).train()
    for a in m.mtp.adapters:
        torch.nn.init.normal_(a[1].weight, std=0.02)  # off zero-init so gradients are visible
    m.set_progress(frac)
    toks = torch.randint(0, cfg.vocab, (2, cfg.context + 1))
    out = m.loss(toks)
    out.loss.backward()
    for i, a in enumerate(m.mtp.adapters):
        g = a[1].weight.grad
        assert g is not None  # every head stays in the graph (DDP)
        assert (g.abs().sum() > 0) == (i + 2 in trained)
    assert sorted(int(k[-1]) for k in out.metrics if k.startswith("mtp_loss_h")) == trained


def test_l3b_evaluates_every_head_in_every_phase() -> None:
    torch.manual_seed(0)
    cfg = tiny("L3b")
    m = BigMoE(cfg).eval()
    m.set_progress(0.0)  # phase 1: no head trains
    toks = torch.randint(0, cfg.vocab, (2, cfg.context + 1))
    with torch.no_grad():
        out = m.loss(toks)
    assert {k for k in out.metrics if k.startswith("mtp_accept_h")} == {
        "mtp_accept_h2",
        "mtp_accept_h3",
        "mtp_accept_h4",
    }


# ---- L5-pm: I29's parameter-matched H6 arm (ADR-035) ---------------------------------------
def test_l5_pm_matches_l1_non_embedding_params_at_l5_ne128_flops() -> None:
    pm, ne128 = ladder("L5-pm"), ladder("L5-ne128")
    assert pm.router.k == ne128.router.k == 4
    assert pm.expert_width() == ne128.expert_width()
    l1_non_emb = 246_577_920  # `106-l1-screen/summary.json`
    assert abs(BigMoE(pm).n_params()["non_embedding"] - l1_non_emb) / l1_non_emb < 0.005


# ---- ADR-038 (I33): router aux averaged over segments ----------------------------------------
@pytest.mark.parametrize("step, n_seg", [("L5d", 4), ("L5", 1)])
def test_router_aux_is_averaged_over_segments(step: str, n_seg: int) -> None:
    torch.manual_seed(0)
    cfg = tiny(step)  # L5d: window 16, context 64 -> 4 segments; L5: one segment
    m = BigMoE(cfg).train()
    toks = torch.randint(0, cfg.vocab, (2, cfg.context))
    with torch.no_grad():
        mean = m.forward_hidden(toks, r=cfg.middle.r_max)[1].router_aux
        m.cfg = dc.replace(cfg, router=dc.replace(cfg.router, segment_aux="sum"))
        summed = m.forward_hidden(toks, r=cfg.middle.r_max)[1].router_aux
    assert float(mean) > 0
    assert torch.allclose(summed, n_seg * mean, rtol=1e-5)


# ---- L3c: sequential MTP modules (ADR-039) -------------------------------------------------
def test_l3c_refuses_undefined_combinations() -> None:
    l3c = ladder("L3c")
    with pytest.raises(NotImplementedError):
        dc.replace(ladder("L5"), mtp=l3c.mtp).validate()
    with pytest.raises(ValueError):
        dc.replace(l3c, mtp=dc.replace(l3c.mtp, curriculum="forward")).validate()


def test_l3c_adds_three_modules_of_the_stated_size() -> None:
    l3, l3c = ladder("L3"), ladder("L3c")
    d = l3.d
    blk = Block(l3c, "dense", l3c.mtp.module_d_ff, "parallel")
    block = sum(p.numel() for p in blk.parameters())
    per_module = 2 * d * d + block + 3 * d  # projection, block, three RMSNorms
    adapters = 3 * (d * d + d)  # L3's heads: RMSNorm + d->d
    diff = BigMoE(l3c).n_params()["total"] - BigMoE(l3).n_params()["total"]
    assert diff == 3 * per_module - adapters
    assert abs(3 * per_module - 22.4e6) / 22.4e6 < 0.01  # ADR-039: about +22.4 M


def _l3c_chain(m: BigMoE, h: torch.Tensor, x_in: list[torch.Tensor]) -> list[torch.Tensor]:
    """Module states for given inputs x_in[i] (module j = i + 2), as ADR-039 writes them."""
    pos = torch.arange(h.shape[1])
    out, prev = [], h
    for i, x in enumerate(x_in):
        prev = m.mtp.module(i, prev, torch.nn.functional.embedding(x, m.emb.weight), pos)
        out.append(prev)
    return out


def test_l3c_module_j_never_sees_its_own_target() -> None:
    """Teacher forcing feeds x_{t+j-1}; perturbing x_q leaves module j unchanged at s <= q - j."""
    torch.manual_seed(0)
    cfg = tiny("L3c")
    m = BigMoE(cfg).eval()
    toks = torch.randint(0, cfg.vocab, (1, cfg.context + 1))
    q = 40
    alt = toks.clone()
    alt[0, q] = (alt[0, q] + 1) % cfg.vocab
    t = cfg.context
    idx = [(torch.arange(t) + j - 1).clamp(max=t) for j in range(2, cfg.mtp.m + 1)]
    with torch.no_grad():
        a = _l3c_chain(m, m.forward_hidden(toks[:, :-1])[0], [toks[:, i] for i in idx])
        b = _l3c_chain(m, m.forward_hidden(alt[:, :-1])[0], [alt[:, i] for i in idx])
    for i, (ha, hb) in enumerate(zip(a, b, strict=True)):
        j = i + 2
        assert torch.allclose(ha[0, : q - j + 1], hb[0, : q - j + 1], atol=1e-5)
        assert not torch.allclose(ha[0, q - j + 1 :], hb[0, q - j + 1 :])


def test_l3c_evaluation_runs_the_anchored_greedy_chain() -> None:
    """At evaluation module 2 reads head 1's draft and module j reads module j-1's draft."""
    torch.manual_seed(0)
    cfg = tiny("L3c")
    m = BigMoE(cfg).eval()
    toks = torch.randint(0, cfg.vocab, (2, cfg.context + 1))
    with torch.no_grad():
        h, _ = m.forward_hidden(toks[:, :-1])
        _, metrics = m.mtp.aux_losses(h, toks, m.emb.weight, m.out_norm, None)
        pred1 = m.head(h).argmax(-1)
        drafts, x, prev = [], pred1, h
        pos = torch.arange(h.shape[1])
        for i in range(cfg.mtp.m - 1):
            prev = m.mtp.module(i, prev, torch.nn.functional.embedding(x, m.emb.weight), pos)
            x = (m.mtp.out_norms[i](prev) @ m.emb.weight.t()).argmax(-1)
            drafts.append(x)
    valid = cfg.context - cfg.mtp.m
    for i, d in enumerate(drafts):
        j = i + 2
        accept = (d[:, :valid] == pred1[:, j - 1 : j - 1 + valid]).float().mean()
        top1 = (d[:, :valid] == toks[:, j : j + valid]).float().mean()
        assert abs(metrics[f"mtp_accept_h{j}"] - float(accept)) < 1e-6
        assert abs(metrics[f"mtp_top1_h{j}"] - float(top1)) < 1e-6


def test_l3c_trains_every_module_and_the_trunk() -> None:
    torch.manual_seed(0)
    cfg = tiny("L3c")
    m = BigMoE(cfg).train()
    toks = torch.randint(0, cfg.vocab, (2, cfg.context + 1))
    out = m.loss(toks)
    out.mtp.backward()
    for i in range(cfg.mtp.m - 1):
        g = m.mtp.projs[i].weight.grad
        assert g is not None and g.abs().sum() > 0
    assert m.blocks[0].attn.parameters().__next__().grad is not None  # MTP trains the trunk
    assert sorted(int(k[-1]) for k in out.metrics if k.startswith("mtp_loss_h")) == [2, 3, 4]


# ---- L8: the knowledge memory (ADR-053) ------------------------------------------------
def _l8_with_live_readout(seed: int = 0) -> tuple[ModelCfg, BigMoE]:
    torch.manual_seed(seed)
    cfg = tiny("L8")
    m = BigMoE(cfg)
    nn.init.normal_(m.middle.mem.out.weight, std=0.1)  # W_v off zero so the branch is live
    return cfg, m


def test_l8_lookup_shapes_and_product_grid_matches_exhaustive() -> None:
    """Top-k over the half_topk^2 candidates equals the exact top-k over all grid^2 cells
    whenever half_topk >= topk (every member of the exact top-k is in both halves' top lists)."""
    from model.memory import KnowledgeMemory

    torch.manual_seed(0)
    mc = MemoryCfg(enabled=True, grid=16, key_dim=8, topk=4, half_topk=4, encoder_dim=16)
    mem = KnowledgeMemory(mc, d=12, depth_dim=4)
    u, e = torch.randn(3, 5, 12), torch.randn(4)
    cells, score = mem.lookup(u, e)
    assert cells.shape == score.shape == (3, 5, 4)
    assert (cells >= 0).all() and (cells < 256).all()
    q = mem.q(torch.cat([u, e.expand(3, 5, -1)], -1))
    k1, k2 = mem.sub_keys()
    q1, q2 = q.chunk(2, -1)
    full = ((q1 @ k1.T)[..., :, None] + (q2 @ k2.T)[..., None, :]).flatten(-2)  # [3, 5, 256]
    ref_score, ref_cells = full.topk(4, dim=-1)
    assert torch.allclose(score, ref_score, atol=1e-5)
    assert torch.equal(cells.sort(-1).values, ref_cells.sort(-1).values)


def test_l8_starts_as_a_no_op() -> None:
    """W_v = 0: L8 at initialisation computes exactly what L5 does with the same weights."""
    torch.manual_seed(0)
    l8 = BigMoE(tiny("L8")).eval()
    torch.manual_seed(0)
    l5 = BigMoE(tiny("L5")).eval()
    l5.load_state_dict(l8.state_dict(), strict=False)
    toks = torch.randint(0, 97, (2, 64))
    with torch.no_grad():
        h8, _ = l8.forward_hidden(toks, r=3)
        h5, _ = l5.forward_hidden(toks, r=3)
    assert torch.allclose(h8, h5, atol=1e-6)


def test_l8_readout_is_the_weighted_sum_and_table_gets_no_gradient() -> None:
    cfg, m = _l8_with_live_readout()
    mem = m.middle.mem
    assert not any(n.endswith(("table", "mu1", "mu2")) for n, _ in mem.named_parameters())
    assert not {"table", "mu1", "mu2"} & {k.split(".")[-1] for k in m.state_dict()}
    u, e = torch.randn(2, 3, cfg.d), torch.randn(cfg.middle.depth_embed)
    cells, score = mem.lookup(u, e)
    alpha = torch.softmax(score, -1)
    ref = mem.out((alpha[..., None] * mem.table[cells].float()).sum(-2))
    assert torch.allclose(mem(u, e), ref, atol=1e-2)  # bf16 table
    toks = torch.randint(0, cfg.vocab, (2, cfg.context + 1))
    m.loss(toks, r=cfg.middle.r_max).loss.backward()
    assert not mem.table.requires_grad and mem.table.grad is None
    for p in (mem.q.weight, mem.h1.weight, mem.h2.weight, mem.out.weight):
        assert p.grad is not None and p.grad.abs().sum() > 0  # the query and keys learn (k_m > 1)


def test_l8_probe_knobs() -> None:
    cfg, m = _l8_with_live_readout()
    m.eval()
    mem = m.middle.mem
    toks = torch.randint(0, cfg.vocab, (1, cfg.context))
    mem.record = True
    with torch.no_grad():
        h1, _ = m.forward_hidden(toks, r=3)
    assert len(mem.records) == 3  # one call per iteration
    assert mem.records[0][0].shape == (1, cfg.context, TOY_MEM.topk)
    mem.record, mem.random_cells = False, True
    with torch.no_grad():
        h2, _ = m.forward_hidden(toks, r=3)
    assert not torch.allclose(h1, h2)


def test_l8_width_and_flops_follow_costmodel() -> None:
    """ADR-053 §6: 1.70 MFLOP per token-iteration inside the budget; the width is re-solved."""
    from costmodel.config import Model as CmM
    from costmodel.flops import memory_flops
    from costmodel.params import memory_params

    l8 = ladder("L8")
    assert l8.expert_width() == 704  # 712.6 exact, snapped to 64 (L5: 896)
    d, de = l8.d, l8.middle.depth_embed
    model = CmM(d=d, depth_embed=de, mem=l8.cm_memory())
    assert memory_flops(model) == 2 * 832 * 128 + 2 * 128 * 1024 + 2 * 32 * 768 + 2 * 768 * 768
    assert abs(memory_flops(model) - 1.70e6) < 0.01e6
    with torch.device("meta"):
        mem = BigMoE(dc.replace(l8, memory=dc.replace(l8.memory, table=None))).middle.mem
    assert sum(p.numel() for p in mem.parameters()) == memory_params(model)


# ---- L8q: the query-side retrieval loss (ADR-055) --------------------------------------
def _toy_encode(ids: list[list[int]]) -> torch.Tensor:
    """A deterministic stand-in for the teacher: a fixed random embedding per token, averaged."""
    g = torch.Generator().manual_seed(7)
    table = torch.randn(97, TOY_MEM.encoder_dim, generator=g)
    return torch.nn.functional.normalize(
        torch.stack([table[torch.tensor(x)].mean(0) for x in ids]), dim=-1
    )


def _toy_codebooks() -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(3)
    half = TOY_MEM.encoder_dim // 2
    mu1 = torch.randn(TOY_MEM.grid, half, generator=g)
    return mu1, torch.randn(TOY_MEM.grid, half, generator=g)


def test_l8q_targets_are_causal() -> None:
    """A target's value at position p depends only on inputs before p (ADR-055 §2)."""
    from scripts.train.teacher import targets

    torch.manual_seed(0)
    mu1, mu2 = _toy_codebooks()
    inp = torch.randint(3, 97, (2, 64))  # no EOS, so every chunk after the first has a target
    base = targets(inp, 8, _toy_encode, mu1, mu2)
    assert (base[:, :8] == -1).all() and (base[:, 8:] >= 0).all()
    for x in range(64):
        pert = inp.clone()
        pert[:, x] = 3 + (pert[:, x] - 3 + 1) % 94  # a different non-EOS token
        t2 = targets(pert, 8, _toy_encode, mu1, mu2)
        assert torch.equal(t2[:, : x + 1], base[:, : x + 1]), x
    # a chunk's own code reaches exactly the next chunk's tokens
    assert torch.equal(base[:, 8:16], base[:, 8:9].expand(-1, 8, -1))


def test_l8q_targets_mask_documents() -> None:
    """A target is masked if an EOS lies in its chunk or in the chunk it supervises."""
    from scripts.train.teacher import EOS, targets

    torch.manual_seed(0)
    mu1, mu2 = _toy_codebooks()
    inp = torch.randint(3, 97, (1, 64))
    inp[0, 20] = EOS  # chunk 2
    t = targets(inp, 8, _toy_encode, mu1, mu2)
    assert (t[0, 0:8] == -1).all()  # first chunk: never a target
    assert (t[0, 8:16] >= 0).all()  # chunk 0 -> chunk 1: no EOS in either
    assert (t[0, 16:32] == -1).all()  # chunk 1 -> 2 and chunk 2 -> 3 touch the EOS
    assert (t[0, 32:] >= 0).all()


def _l8q_model(lambda_q: float = 0.1, seed: int = 0) -> tuple[ModelCfg, BigMoE]:
    torch.manual_seed(seed)
    cfg = tiny("L8q")
    qa = QueryAuxCfg(chunk=8, lambda_q=lambda_q)
    cfg = dc.replace(cfg, memory=dc.replace(cfg.memory, query_aux=qa))
    m = BigMoE(cfg)
    nn.init.normal_(m.middle.mem.out.weight, std=0.1)
    return cfg, m


def _toy_targets(cfg: ModelCfg, b: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(1)
    t = torch.randint(0, cfg.memory.grid, (b, cfg.context, 2), generator=g)
    t[:, :8] = -1
    return t


def test_l8q_loss_trains_only_the_query_and_keys() -> None:
    """The query's inputs are detached: L_q reaches W_m and h^{1,2} and nothing else."""
    cfg, m = _l8q_model()
    m.train()
    toks = torch.randint(0, cfg.vocab, (2, cfg.context))
    _, ex = m.forward_hidden(toks, r=cfg.middle.r_max, q_target=_toy_targets(cfg, 2))
    assert ex.q_loss is not None and ex.q_loss > 0
    ex.q_loss.backward()
    mem = m.middle.mem
    learn = {id(p) for p in (mem.q.weight, mem.h1.weight, mem.h2.weight)}
    for n, p in m.named_parameters():
        if id(p) in learn:
            assert p.grad is not None and p.grad.abs().sum() > 0, n
        else:
            assert p.grad is None or p.grad.abs().sum() == 0, n


def test_l8q_lambda_zero_and_no_target_reproduce_l8() -> None:
    cfg, m = _l8q_model(lambda_q=0.0)
    m.eval()
    toks = torch.randint(0, cfg.vocab, (2, cfg.context + 1))
    with torch.no_grad():
        plain = m.loss(toks, r=cfg.middle.r_max)
        with_t = m.loss(toks, r=cfg.middle.r_max, q_target=_toy_targets(cfg, 2))
        l8 = BigMoE(dc.replace(cfg, memory=dc.replace(cfg.memory, query_aux=None))).eval()
        l8.load_state_dict(m.state_dict())
        ref = l8.loss(toks, r=cfg.middle.r_max)
    assert torch.equal(plain.loss, with_t.loss) and torch.equal(plain.loss, ref.loss)
    assert "q_loss" in with_t.metrics and "q_loss" not in plain.metrics


def test_l8q_checkpointed_iterations_match() -> None:
    """L_q and its gradient are the same with and without recomputing iterations in backward."""
    cfg, base = _l8q_model(seed=2)
    gen = torch.Generator().manual_seed(9)
    toks = torch.randint(0, cfg.vocab, (2, cfg.context + 1), generator=gen)
    grads, losses = [], []
    for ckpt in (True, False):
        m = BigMoE(dc.replace(cfg, checkpoint_iterations=ckpt))
        m.load_state_dict(base.state_dict())
        m.train()
        o = m.loss(toks, r=cfg.middle.r_max, q_target=_toy_targets(cfg, 2))
        o.loss.backward()
        losses.append(o.metrics["q_loss"])
        grads.append(m.middle.mem.q.weight.grad.clone())
    assert abs(losses[0] - losses[1]) < 1e-5
    assert torch.allclose(grads[0], grads[1], atol=1e-5)


# ---- L8k: fixed PCA sub-keys scored by distance (ADR-056) ---------------------------------


def _l8k_model(seed: int = 0) -> tuple[ModelCfg, BigMoE]:
    torch.manual_seed(seed)
    cfg = tiny("L8k")
    m = BigMoE(cfg)
    nn.init.normal_(m.middle.mem.out.weight, std=0.1)
    return cfg, m


def test_l8k_keys_are_fixed_pca_of_the_codebooks() -> None:
    from model.memory import pca_halves

    cfg, m = _l8k_model()
    mem = m.middle.mem
    assert mem.fixed and not hasattr(mem, "h1") and not hasattr(mem, "h2")
    names = {n for n, _ in mem.named_parameters()}
    assert names == {"q.weight", "out.weight", "log_tau"}
    assert not {"k1", "k2"} & {k.split(".")[-1] for k in m.state_dict()}  # rebuilt, not saved
    (m1, P1, v1), (m2, P2, _) = pca_halves(mem.table.float(), cfg.memory.key_dim // 2)
    assert torch.allclose(mem.k1, (mem.mu1 - m1) @ P1.T, atol=1e-2)
    assert torch.allclose(mem.k2, (mem.mu2 - m2) @ P2.T, atol=1e-2)
    assert torch.allclose(P1 @ P1.T, torch.eye(P1.shape[0]), atol=1e-4) and 0 < v1 <= 1


def test_l8k_score_is_negative_half_squared_distance() -> None:
    """s^h_i = -tau/2 |q - k_i|^2 + c(q); a query equal to a key ranks that key first."""
    _, m = _l8k_model()
    mem = m.middle.mem
    with torch.no_grad():
        mem.log_tau.fill_(0.7)
    q1, q2 = torch.randn(5, mem.k1.shape[1]), torch.randn(5, mem.k2.shape[1])
    s1, s2 = mem.score_halves(q1, q2)
    tau = math.exp(0.7)
    for s, q, k in ((s1, q1, mem.k1), (s2, q2, mem.k2)):
        c = s + 0.5 * tau * torch.cdist(q, k).pow(2)
        assert torch.allclose(c, c[:, :1].expand_as(c), atol=1e-4)
    s1, s2 = mem.score_halves(mem.k1, mem.k2)
    assert torch.equal(s1.argmax(-1), torch.arange(len(mem.k1)))
    assert torch.equal(s2.argmax(-1), torch.arange(len(mem.k2)))


def test_l8k_loss_trains_only_the_query_and_tau() -> None:
    cfg, m = _l8k_model()
    m.train()
    toks = torch.randint(0, cfg.vocab, (2, cfg.context))
    _, ex = m.forward_hidden(toks, r=cfg.middle.r_max, q_target=_toy_targets(cfg, 2))
    assert ex.q_loss is not None and ex.q_loss > 0
    ex.q_loss.backward()
    mem = m.middle.mem
    learn = {id(mem.q.weight), id(mem.log_tau)}
    for n, p in m.named_parameters():
        if id(p) in learn:
            assert p.grad is not None and p.grad.abs().sum() > 0, n
        else:
            assert p.grad is None or p.grad.abs().sum() == 0, n
    assert mem.k1.grad is None and not mem.k1.requires_grad


def test_l8k_matches_l8q_flops_width_and_counts_its_params() -> None:
    """ADR-056 §4: same FLOPs and width as L8q; the h^{1,2} term becomes one scalar."""
    from costmodel.config import Model as CmM
    from costmodel.flops import memory_flops
    from costmodel.params import memory_params

    l8q, l8k = ladder("L8q"), ladder("L8k")
    assert l8k.expert_width() == l8q.expert_width() == 704
    de = l8k.middle.depth_embed
    mq, mk = (CmM(d=c.d, depth_embed=de, mem=c.cm_memory()) for c in (l8q, l8k))
    assert memory_flops(mq) == memory_flops(mk)
    assert memory_params(mq) - memory_params(mk) == 2 * 384 * 64 - 1
    cfg, m = _l8k_model()
    tm = CmM(d=cfg.d, depth_embed=cfg.middle.depth_embed, mem=cfg.cm_memory())
    assert sum(p.numel() for p in m.middle.mem.parameters()) == memory_params(tm)


def test_l8k_checkpointed_iterations_match() -> None:
    cfg, base = _l8k_model(seed=2)
    gen = torch.Generator().manual_seed(9)
    toks = torch.randint(0, cfg.vocab, (2, cfg.context + 1), generator=gen)
    grads = []
    for ckpt in (True, False):
        m = BigMoE(dc.replace(cfg, checkpoint_iterations=ckpt))
        m.load_state_dict(base.state_dict())
        m.train()
        o = m.loss(toks, r=cfg.middle.r_max, q_target=_toy_targets(cfg, 2))
        o.loss.backward()
        grads.append((m.middle.mem.q.weight.grad.clone(), m.middle.mem.log_tau.grad.clone()))
    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(*grads, strict=True))


# ---- L8b: exact retrieval outside the model (ADR-057) ---------------------------------------


def _l8b_model(seed: int = 0) -> tuple[ModelCfg, BigMoE]:
    torch.manual_seed(seed)
    cfg = tiny("L8b")
    m = BigMoE(cfg)
    nn.init.normal_(m.middle.mem.out.weight, std=0.1)
    return cfg, m


def test_l8b_boundary_queries_are_causal_and_stay_in_the_document() -> None:
    from model.memory import boundary_queries

    eos = 2
    row = [5, 6, 7, 8, 9, 10, eos, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    where, spans = boundary_queries(torch.tensor([row]), stride=4, window=6, min_tokens=2, eos=eos)
    by = dict(zip(where, spans, strict=True))
    assert by[(0, 1)] == [5, 6, 7, 8]  # b = 4: [0, 4)
    assert (0, 2) not in by  # b = 8: after the EOS at 6 only [7, 8) = 1 token < min_tokens
    assert by[(0, 3)] == [11, 12, 13, 14, 15]  # b = 12: [max(6, 7), 12) = positions 7..11
    for (_, _i), sp in by.items():
        assert len(sp) <= 6 and eos not in sp  # every token precedes b = 4 i


def test_l8b_exact_topk_matches_brute_force() -> None:
    from model.memory import exact_topk

    g = torch.Generator().manual_seed(3)
    table = torch.nn.functional.normalize(torch.randn(500, 24, generator=g), dim=-1)
    q = torch.randn(37, 24, generator=g)
    for tab in (table, table.to(torch.bfloat16)):
        got = exact_topk(q, tab, k=5, tile=8)
        ref = (q @ tab.float().T).topk(5, dim=-1).indices
        assert torch.equal(got, ref)


def test_l8b_neighbours_depend_only_on_earlier_tokens() -> None:
    cfg, m = _l8b_model()
    mem = m.middle.mem
    s = cfg.memory.retrieval.stride
    g = torch.Generator().manual_seed(4)
    toks = torch.randint(3, cfg.vocab, (3, cfg.context), generator=g)
    a = mem.neighbours(toks)
    cut = 3 * s + 2
    toks2 = toks.clone()
    toks2[:, cut:] = torch.randint(3, cfg.vocab, (3, cfg.context - cut), generator=g)
    b = mem.neighbours(toks2)
    assert torch.equal(a[:, : cut // s + 1], b[:, : cut // s + 1])  # rows serving positions < cut
    assert (a[:, 0] == -1).all() and (a[:, 1:] >= 0).all()  # no EOS: every later boundary valid
    toks3 = toks.clone()
    toks3[:, 2 * s - 1] = 2  # an EOS right before boundary 2: nothing of that document precedes
    c = mem.neighbours(toks3)
    assert (c[:, 2] == -1).all()


def test_l8b_branch_is_zero_without_neighbours_and_reads_the_table() -> None:
    cfg, m = _l8b_model()
    mem = m.middle.mem
    nb = cfg.context // cfg.memory.retrieval.stride
    u, e = torch.randn(2, cfg.context, cfg.d), torch.randn(cfg.middle.depth_embed)
    none = torch.full((2, nb, cfg.memory.retrieval.k), -1, dtype=torch.long)
    assert torch.equal(mem(u, e, none), torch.zeros_like(mem(u, e, none)))
    one = none.clone()
    one[:, 1:, 0] = 5  # a single neighbour: alpha = 1 on it, Mem = W_v e_5
    out = mem(u, e, one)
    s = cfg.memory.retrieval.stride
    ref = mem.out(mem.table[5].to(mem.out.weight.dtype))
    assert torch.allclose(out[:, s:], ref.expand_as(out[:, s:]), atol=1e-3)
    assert torch.equal(out[:, :s], torch.zeros_like(out[:, :s]))


def test_l8b_zero_readout_reproduces_l5_and_params_follow_costmodel() -> None:
    from costmodel.config import Model as CmM
    from costmodel.params import memory_params

    cfg, m = _l8b_model()
    nn.init.zeros_(m.middle.mem.out.weight)
    l5 = BigMoE(dc.replace(cfg, memory=MemoryCfg()))
    missing = l5.load_state_dict(m.state_dict(), strict=False)
    assert all(k.startswith("middle.mem.") for k in missing.unexpected_keys)
    toks = torch.randint(0, cfg.vocab, (2, cfg.context + 1))
    m.eval()
    l5.eval()
    with torch.no_grad():
        assert torch.allclose(m.loss(toks).loss, l5.loss(toks).loss, atol=1e-5)
    tm = CmM(d=cfg.d, depth_embed=cfg.middle.depth_embed, mem=cfg.cm_memory())
    assert sum(p.numel() for p in m.middle.mem.parameters()) == memory_params(tm)


def test_l8b_width_and_flops_follow_costmodel() -> None:
    from costmodel.config import Model as CmM
    from costmodel.flops import memory_flops

    c = ladder("L8b")
    assert c.expert_width() == 704
    f = memory_flops(CmM(d=c.d, depth_embed=c.middle.depth_embed, mem=c.cm_memory()))
    assert f == 2 * 832 * 128 + 2 * 128 * 8 + 2 * 8 * 768 + 2 * 768 * 768 + 2 * 768 * 128 * 8 / 16
    assert abs(f - 1.51e6) < 0.01e6


def test_l8b_checkpointed_iterations_match() -> None:
    cfg, base = _l8b_model(seed=2)
    gen = torch.Generator().manual_seed(9)
    toks = torch.randint(3, cfg.vocab, (2, cfg.context + 1), generator=gen)
    grads = []
    for ckpt in (True, False):
        m = BigMoE(dc.replace(cfg, checkpoint_iterations=ckpt))
        m.load_state_dict(base.state_dict())
        m.train()
        m.loss(toks, r=cfg.middle.r_max).loss.backward()
        mem = m.middle.mem
        grads.append((mem.q.weight.grad.clone(), mem.kappa.weight.grad.clone()))
    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(*grads, strict=True))


# ---- L8b-pv: the maps once per boundary (ADR-060) ------------------------------------------


def _pv_pair(seed: int = 0) -> tuple[ModelCfg, BigMoE, BigMoE]:
    """L8b and L8b-pv at equal weights (the same parameter set; only the compute order differs)."""
    cfg, b = _l8b_model(seed)
    pv = BigMoE(dc.replace(cfg, memory=dc.replace(cfg.memory, hoist=True)))
    pv.load_state_dict(b.state_dict())
    return cfg, b, pv


def test_l8b_pv_equals_l8b_forward_and_backward() -> None:
    cfg, b, pv = _pv_pair(seed=5)
    gen = torch.Generator().manual_seed(11)
    toks = torch.randint(3, cfg.vocab, (2, cfg.context + 1), generator=gen)
    for m in (b, pv):
        m.train()
        m.loss(toks, r=cfg.middle.r_max).loss.backward()
    with torch.no_grad():
        b.eval(), pv.eval()
        assert torch.allclose(b.loss(toks).loss, pv.loss(toks).loss, atol=1e-5)
    for (n1, p1), (n2, p2) in zip(b.named_parameters(), pv.named_parameters(), strict=True):
        assert n1 == n2
        if p1.grad is None:
            assert p2.grad is None, n1
            continue
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-4), n1


def test_l8b_pv_branch_matches_and_is_zero_without_neighbours() -> None:
    cfg, b, pv = _pv_pair()
    mem = pv.middle.mem
    nb = cfg.context // cfg.memory.retrieval.stride
    u, e = torch.randn(2, cfg.context, cfg.d), torch.randn(cfg.middle.depth_embed)
    g = torch.Generator().manual_seed(1)
    nbr = torch.randint(0, cfg.memory.n_entries, (2, nb, cfg.memory.retrieval.k), generator=g)
    nbr[:, 0] = -1
    nbr[0, 3, :2] = -1  # a partly valid boundary
    with torch.no_grad():
        ref = b.middle.mem(u, e, nbr)
        got = mem(u, e, nbr, mem.prepare(nbr))
        assert torch.allclose(got, ref, atol=1e-5)
        none = torch.full_like(nbr, -1)
        assert torch.equal(mem(u, e, none, mem.prepare(none)), torch.zeros_like(ref))


def test_l8b_pv_checkpointed_iterations_match() -> None:
    cfg, _, base = _pv_pair(seed=2)
    gen = torch.Generator().manual_seed(9)
    toks = torch.randint(3, cfg.vocab, (2, cfg.context + 1), generator=gen)
    grads = []
    for ckpt in (True, False):
        m = BigMoE(dc.replace(cfg, memory=base.cfg.memory, checkpoint_iterations=ckpt))
        m.load_state_dict(base.state_dict())
        m.train()
        m.loss(toks, r=cfg.middle.r_max).loss.backward()
        mem = m.middle.mem
        grads.append(
            (mem.q.weight.grad.clone(), mem.kappa.weight.grad.clone(), mem.out.weight.grad.clone())
        )
    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(*grads, strict=True))


def test_l8b_pv_width_and_flops_follow_costmodel() -> None:
    from costmodel.config import Model as CmM
    from costmodel.flops import memory_flops
    from costmodel.params import memory_params

    c = ladder("L8b-pv")
    assert c.expert_width() == 832
    cm = CmM(d=c.d, depth_embed=c.middle.depth_embed, mem=c.cm_memory())
    per_iter = 2 * 832 * 128 + 2 * 128 * 8 + 2 * 8 * 768
    per_token = (2 * 768 * 128 + 2 * 768 * 768) * 8 / 16
    assert memory_flops(cm) == per_iter + per_token / 8
    assert abs(8 * memory_flops(cm) - 2.5e6) < 0.05e6
    l8b = ladder("L8b")
    assert memory_params(cm) == memory_params(
        CmM(d=l8b.d, depth_embed=l8b.middle.depth_embed, mem=l8b.cm_memory())
    )


def test_medium_presets_follow_06_s3_and_costmodel() -> None:
    """ADR-061: `medium` = d 1024, 16/4 heads, r 16, 2.0 GFLOP; L5 1920 (06 §3), L8b-pv 1856."""
    from costmodel.config import Model as CmM
    from costmodel.flops import memory_flops

    l5, pv = ladder("L5-medium"), ladder("L8b-pv-medium")
    for c in (l5, pv):
        assert (c.d, c.attention.heads, c.attention.kv_heads, c.middle.r_max) == (1024, 16, 4, 16)
        assert c.budget_flops_per_token == 2.0e9 and c.skeleton_width == 4096
        assert abs(c.derive_width().relative_error) < 0.01
    assert l5.expert_width() == 1920 and pv.expert_width() == 1856
    assert pv.memory == ladder("L8b-pv").memory  # the memory itself is 178/179's
    cm = CmM(d=1024, r_max=16, depth_embed=pv.middle.depth_embed, mem=pv.cm_memory())
    per_iter = 2 * (1024 + 64) * 128 + 2 * 128 * 8 + 2 * 8 * 1024
    per_token = (2 * 768 * 128 + 2 * 768 * 1024) * 8 / 16
    assert memory_flops(cm) == per_iter + per_token / 16


def test_l8b_pv_random_rows_probe_keeps_the_valid_set() -> None:
    cfg, _, pv = _pv_pair()
    mem = pv.middle.mem
    nb = cfg.context // cfg.memory.retrieval.stride
    nbr = torch.full((1, nb, cfg.memory.retrieval.k), -1, dtype=torch.long)
    nbr[:, 2:, :] = 3
    u, e = torch.randn(1, cfg.context, cfg.d), torch.randn(cfg.middle.depth_embed)
    mem.random_cells = True
    try:
        with torch.no_grad():
            out = mem(u, e, nbr, mem.prepare(nbr))
    finally:
        mem.random_cells = False
    s = cfg.memory.retrieval.stride
    assert torch.equal(out[:, : 2 * s], torch.zeros_like(out[:, : 2 * s]))


TABLE_DIR = Path("/mnt/nvme/memory/wiki-20231101-lead")
ENC_DIR = Path("/mnt/nvme/memory/encoder/bge-base-en-v1.5")


@pytest.mark.skipif(
    not (torch.cuda.is_available() and TABLE_DIR.exists() and ENC_DIR.exists()),
    reason="needs a GPU, build 040 and the encoder",
)
def test_l8q_teacher_matches_the_table_encoding() -> None:
    """The training-time teacher reproduces 040's encoding of the same sentences."""
    import json

    import numpy as np

    from scripts.train.teacher import CORPUS_TOKENIZER, BgeTeacher

    rows = [json.loads(x) for x in TABLE_DIR.joinpath("sentences.jsonl").open().readlines()[:16]]
    t = BgeTeacher(ENC_DIR, CORPUS_TOKENIZER, torch.device("cuda:0"), max_tokens=512)
    emb = t.encode_texts([r["sentence"] for r in rows]).cpu()
    table = np.load(TABLE_DIR / "table.npy", mmap_mode="r")
    ref = torch.from_numpy(np.array(table[[r["cell"] for r in rows]], dtype=np.float32))
    cos = (emb * torch.nn.functional.normalize(ref, dim=-1)).sum(-1)
    assert cos.min() > 0.999


# ---- ADR-066: L5d-nope (RoPE on the local range only) ----------------------------------
def test_nope_split_head_equals_explicit_two_query_attention() -> None:
    """The widened-head trick: plain keys scored by the unrotated query, the rest by the
    rotated one, in one softmax with the 1/sqrt(dh) scale."""
    from model.layers import Attention, apply_rotary, rotary_cos_sin

    torch.manual_seed(0)
    att = Attention(32, heads=4, kv_heads=2, head_dim=8, theta=10_000.0)
    b, tq, ng = 2, 5, 7
    x = torch.randn(b, tq, 32)
    pos = torch.arange(20, 20 + tq)
    kg, vg = att.kv(torch.randn(b, ng, 32), torch.arange(ng), rotate=False)
    kl, vl = att.kv(x, pos)
    k, v = torch.cat([kg, kl], 2), torch.cat([vg, vl], 2)
    mask = torch.cat([torch.ones(tq, ng, dtype=torch.bool), causal_mask(tq, tq, x.device)], 1)
    out = att(x, pos, (k, v), mask, n_plain=ng)
    # explicit reference
    q = att.wq(x).view(b, tq, 4, 8).transpose(1, 2)
    cos, sin = rotary_cos_sin(pos, 8, 10_000.0)
    qr = apply_rotary(q, cos, sin)
    kk, vv = k.repeat_interleave(2, 1), v.repeat_interleave(2, 1)
    sc = torch.cat(
        [q @ kk[:, :, :ng].transpose(-1, -2), qr @ kk[:, :, ng:].transpose(-1, -2)], -1
    ) / math.sqrt(8)
    sc = sc.masked_fill(~mask, float("-inf"))
    ref = att.wo((sc.softmax(-1) @ vv).transpose(1, 2).reshape(b, tq, -1))
    assert torch.allclose(out, ref, atol=1e-5)


def test_nope_global_entries_are_position_free_and_all_is_unchanged() -> None:
    torch.manual_seed(0)
    x = torch.randn(1, 16, 64)
    for scope, free in (("all", False), ("local", True), ("none", True)):
        cfg = tiny("L5d", attention=dc.replace(tiny("L5d").attention, rope_scope=scope))
        m = BigMoE(cfg)
        k1, _ = m.middle.global_entry(x, torch.arange(16))
        k2, _ = m.middle.global_entry(x, torch.arange(100, 116))
        assert torch.allclose(k1, k2) == free, scope


def test_nope_local_matches_l5d_before_any_global_entry() -> None:
    """With the same weights, L5d-nope equals L5d on the first segment (no G yet) and differs
    once G exists; NoPE-everywhere differs from the start (the skeleton loses RoPE too)."""
    torch.manual_seed(0)
    base = BigMoE(tiny("L5d")).eval()
    toks = torch.randint(0, 97, (1, 64))
    with torch.no_grad():
        h0, _ = base.forward_hidden(toks, r=3)
        for step, same_first in (("L5d-nope", True), ("L5d-nope-all", False)):
            m = BigMoE(tiny(step)).eval()
            m.load_state_dict(base.state_dict())
            h, _ = m.forward_hidden(toks, r=3)
            assert torch.allclose(h[0, :16], h0[0, :16], atol=1e-5) == same_first, step
            assert not torch.allclose(h[0, 16:], h0[0, 16:], atol=1e-5), step
    m = BigMoE(tiny("L5d-nope-all"))
    assert not any(mod.rope for mod in m.modules() if hasattr(mod, "rope"))


# ---- ADR-067: L5h (G bridged from iteration j_b) ----------------------------------------
def test_l5h_widths_match_l5d() -> None:
    assert {ladder(f"L5h-jb{j}").expert_width() for j in (1, 2, 4, 8)} == {
        ladder("L5d").expert_width()
    }


def test_l5h_at_the_last_iteration_with_copied_projections_is_l5d() -> None:
    torch.manual_seed(0)
    base = BigMoE(tiny("L5d")).eval()
    cfg = tiny("L5h-jb1", attention=dc.replace(tiny("L5h-jb1").attention, bridge_iteration=3))
    m = BigMoE(cfg).eval()
    missing, unexpected = m.load_state_dict(base.state_dict(), strict=False)
    assert set(missing) == {"middle.bridge_k.weight", "middle.bridge_v.weight"} and not unexpected
    with torch.no_grad():
        m.middle.bridge_k.weight.copy_(base.middle.attn.wk.weight)
        m.middle.bridge_v.weight.copy_(base.middle.attn.wv.weight)
        toks = torch.randint(0, 97, (1, 64))
        assert torch.allclose(m.forward_hidden(toks, r=3)[0], base.forward_hidden(toks, r=3)[0])


def test_l5h_entries_come_from_the_bridge_iteration() -> None:
    torch.manual_seed(0)
    m = BigMoE(tiny("L5h-jb2")).eval()
    states: list[torch.Tensor] = []
    inputs: list[torch.Tensor] = []
    it, ge = m._iterate, m.middle.global_entry

    def rec_it(st, j, *a, **k):  # noqa: ANN001, ANN202
        out = it(st, j, *a, **k)
        if j == 2:
            states.append(out[0].c)
        return out

    def rec_ge(c, pos):  # noqa: ANN001, ANN202
        inputs.append(c)
        return ge(c, pos)

    m._iterate, m.middle.global_entry = rec_it, rec_ge
    with torch.no_grad():
        m.forward_hidden(torch.randint(0, 97, (1, 64)), r=3)
    assert len(inputs) == 4 and all(torch.equal(a, b) for a, b in zip(inputs, states, strict=True))


# ---- ADR-068: two-branch combination and ReLU^2 global scoring ----------------------------
def test_relu2_weights_rows_sum_to_one_or_are_zero() -> None:
    from model.layers import _relu2_weights

    torch.manual_seed(0)
    q, k = torch.randn(2, 4, 6, 16), torch.randn(2, 4, 9, 16)
    a = _relu2_weights(q, k, 0)
    s = a.sum(-1)
    assert ((s - 1).abs() < 1e-4).logical_or(s == 0).all()
    assert (a >= 0).all()
    z = _relu2_weights(q, -q.clone()[:, :, :1].expand(2, 4, 9, 16).contiguous(), 0)  # all <= 0
    assert torch.isfinite(z).all() and (z[:, :, 0] == 0).all()
    capped = _relu2_weights(q, k, 2)
    assert ((capped > 0).sum(-1) <= 2).all()


def test_two_branch_is_gated_local_plus_global() -> None:
    from model.layers import Attention

    torch.manual_seed(0)
    att = Attention(32, 4, 2, 8, 10_000.0, two_branch=True)
    with torch.no_grad():
        att.g_gate.fill_(30.0)  # sigmoid ~ 1
    b, tq, ng = 1, 5, 7
    x = torch.randn(b, tq, 32)
    pos = torch.arange(20, 20 + tq)
    kg, vg = att.kv(torch.randn(b, ng, 32), torch.arange(ng))
    kl, vl = att.kv(x, pos)
    mask_l = causal_mask(tq, tq, x.device)
    mask = torch.cat([torch.ones(tq, ng, dtype=torch.bool), mask_l], 1)
    out = att(x, pos, (torch.cat([kg, kl], 2), torch.cat([vg, vl], 2)), mask, n_glob=ng)
    one = Attention(32, 4, 2, 8, 10_000.0)
    one.load_state_dict(att.state_dict(), strict=False)
    with torch.no_grad():
        one.wo.weight.copy_(att.wo.weight)
    ref = one(x, pos, (kl, vl), mask_l) + one(x, pos, (kg, vg), None)
    assert torch.allclose(out, ref, atol=1e-5)


def test_l9_first_segment_matches_l5d_nope_and_logs_zero_fraction() -> None:
    torch.manual_seed(0)
    base = BigMoE(tiny("L5d-nope")).eval()
    toks = torch.randint(0, 97, (1, 64))
    for step in ("L9-2b", "L9-relu2"):
        m = BigMoE(tiny(step)).eval()
        missing, _ = m.load_state_dict(base.state_dict(), strict=False)
        assert missing == ["middle.attn.g_gate"]
        with torch.no_grad():
            h, _ = m.forward_hidden(toks, r=3)
            h0, _ = base.forward_hidden(toks, r=3)
        assert torch.allclose(h[0, :16], h0[0, :16], atol=1e-5), step
    m = BigMoE(tiny("L9-relu2"))
    out = m.loss(torch.randint(0, 97, (2, 65)), r=3)
    assert 0.0 <= out.metrics["g_zero_frac"] <= 1.0 and 0.0 <= out.metrics["g_vskip_frac"] <= 1.0


# ---- ADR-069: Exact Quantile Balancing ---------------------------------------------------
def test_eqb_solve_gives_every_expert_its_share() -> None:
    from model.router import _eqb_solve

    torch.manual_seed(0)
    for n_e, k in ((8, 2), (128, 4)):
        lg = torch.randn(20_000, n_e) + torch.linspace(0, 3, n_e)  # skewed: later experts favoured
        b, err = _eqb_solve(lg, torch.zeros(n_e), k, float(lg.shape[0]), rounds=6, steps=40)
        sel = (lg + b).topk(k, -1).indices
        share = torch.bincount(sel.reshape(-1), minlength=n_e).float() / lg.shape[0]
        assert err < 0.05 and (share - k / n_e).abs().max() / (k / n_e) < 0.05, (n_e, err)


def test_eqb_records_forward_logits_only_and_updates_biases() -> None:
    torch.manual_seed(0)
    for step in ("L5-eqb-iter", "L5-eqb-step"):
        m = BigMoE(tiny(step)).train()
        rt = m.middle.moe.router
        out = m.loss(torch.randint(0, 97, (2, 65)), r=3)
        n_rec = len(rt._eqb_buf)
        assert n_rec == 3  # one call per iteration (L5: one segment)
        out.loss.backward()
        assert len(rt._eqb_buf) == n_rec  # backward replays do not record
        rt.eqb_update()
        assert not rt._eqb_buf and rt.last_eqb_err is not None
        if step == "L5-eqb-iter":
            assert rt.bias_iter.shape[0] == 4 and rt.bias_iter[1:].abs().sum() > 0
        else:
            assert rt.bias.abs().sum() > 0
        assert float(out.router_aux.detach()) == 0.0  # EQB has no auxiliary loss


# ---- ADR-070: L5g (per-iteration global schedule with selection reuse) ---------------------
def _l5g(sched: str, k_sel: int) -> ModelCfg:
    base = tiny("L5d")
    return dc.replace(
        base, attention=dc.replace(base.attention, schedule=tuple(sched), k_sel=k_sel)
    )


def test_l5g_all_full_or_selecting_everything_is_l5d() -> None:
    torch.manual_seed(0)
    base = BigMoE(tiny("L5d")).eval()
    toks = torch.randint(0, 97, (2, 64))
    with torch.no_grad():
        h0, _ = base.forward_hidden(toks, r=3)
        for sched, k_sel in (("FFF", 0), ("FSS", 64)):  # 64 >= |G| = 48: S keeps every key
            m = BigMoE(_l5g(sched, k_sel)).eval()
            m.load_state_dict(base.state_dict())
            h, _ = m.forward_hidden(toks, r=3)
            assert torch.allclose(h, h0, atol=1e-5), sched


def test_l5g_sparse_and_local_iterations_change_the_far_range_only() -> None:
    torch.manual_seed(0)
    base = BigMoE(tiny("L5d")).eval()
    toks = torch.randint(0, 97, (1, 64))
    with torch.no_grad():
        h0, _ = base.forward_hidden(toks, r=3)
        for sched in ("FSS", "FLL"):
            m = BigMoE(_l5g(sched, 4)).eval()
            m.load_state_dict(base.state_dict())
            h, _ = m.forward_hidden(toks, r=3)
            assert torch.allclose(h[0, :16], h0[0, :16], atol=1e-5)  # first segment: no G
            assert not torch.allclose(h[0, 16:], h0[0, 16:], atol=1e-5), sched


def test_l5g_selection_keeps_k_sel_keys_per_token_and_kv_head() -> None:
    torch.manual_seed(0)
    m = BigMoE(_l5g("FSS", 4)).eval()
    seen: list[torch.Tensor] = []
    it = m._iterate

    def rec(st, j, *a, **k):  # noqa: ANN001, ANN202
        out = it(st, j, *a, **k)
        if out[0].g_sel is not None:
            seen.append(out[0].g_sel)
        return out

    m._iterate = rec
    with torch.no_grad():
        m.forward_hidden(torch.randint(0, 97, (2, 64)), r=3)
    assert seen and all((g.sum(-1) == 4).all() and g.shape[:2] == (2, 2) for g in seen)


# ---- ADR-071: L8e (hashed n-gram engram) ---------------------------------------------------
def _l8e(placement: str = "gpu") -> ModelCfg:
    base = tiny("L5")
    return dc.replace(
        base, engram=dc.replace(ladder("L8e").engram, rows=256, placement=placement)
    )


def test_engram_ids_are_deterministic_in_range_and_order_specific() -> None:
    from model.engram import ngram_ids

    cfg = _l8e().engram
    toks = torch.randint(0, 97, (2, 40))
    a, b = ngram_ids(toks, cfg, 97), ngram_ids(toks.clone(), cfg, 97)
    assert torch.equal(a, b) and a.shape == (2, 40, 2)
    assert (a >= 0).all() and (a < cfg.rows).all()
    assert (a[..., 0] != a[..., 1]).float().mean() > 0.9  # 2-gram and 3-gram rows differ
    alt = toks.clone()
    alt[0, 10] = (alt[0, 10] + 1) % 97
    c = ngram_ids(alt, cfg, 97)
    changed = (c != a).any(-1)[0]
    assert changed[10:13].all() and not changed[:10].any() and not changed[13:].any()


def test_engram_zero_init_is_l5_and_its_input_is_not_accumulated() -> None:
    torch.manual_seed(0)
    base = BigMoE(tiny("L5")).eval()
    m = BigMoE(_l8e()).eval()
    missing, _ = m.load_state_dict(base.state_dict(), strict=False)
    assert all(k.startswith("engram.") for k in missing)
    toks = torch.randint(0, 97, (1, 64))
    with torch.no_grad():
        assert torch.allclose(m.forward_hidden(toks, r=3)[0], base.forward_hidden(toks, r=3)[0])
        m.engram.proj.weight.normal_()
        assert not torch.allclose(
            m.forward_hidden(toks, r=3)[0], base.forward_hidden(toks, r=3)[0]
        )
    assert ladder("L8e").expert_width() <= ladder("L5").expert_width()


def test_engram_host_lazy_adam_first_step_equals_dense_adam() -> None:
    from scripts.train.engram_host import HostEngram

    torch.manual_seed(0)
    cfg = _l8e("host")
    m = BigMoE(cfg).train()
    he = HostEngram(cfg.engram, cfg.d, "pytest-engram", rank=0, world=1, seed=0)
    try:
        ref = nn.Embedding(cfg.engram.rows, cfg.d)
        with torch.no_grad():
            ref.weight.copy_(he.master)
        m.engram.attach_host_table(he.values)
        out = m.loss(torch.randint(0, 97, (2, 65)), r=3)
        with torch.no_grad():
            m.engram.proj.weight.normal_()  # so the rows get a non-zero gradient
        out = m.loss(torch.randint(0, 97, (2, 65)), r=3)
        m.engram.pending = m.engram.pending[-1:]
        out.loss.backward()
        ids, rows = m.engram.pending[0]
        g = torch.zeros_like(ref.weight)
        g.index_add_(0, ids.reshape(-1), rows.grad.reshape(-1, cfg.d).repeat_interleave(2, 0))
        ref.weight.grad = g
        opt = torch.optim.Adam(ref.parameters(), lr=1e-2, betas=(0.9, 0.95), eps=1e-8)
        opt.step()
        he.step(m.engram, 1e-2, (0.9, 0.95), 1e-8)
        assert torch.allclose(he.master, ref.weight, atol=1e-6)
        assert torch.equal(he.values, he.master.to(torch.bfloat16))
    finally:
        he.close()


def test_engram_host_owner_partitioned_update_equals_the_one_process_updater() -> None:
    """ADR-087: `world` ranks, each applying the rows it owns (row % world), give bit for bit
    the state the one-process updater of ADR-071 gave; the exchange buffers grow when needed."""
    import dataclasses as dc
    from types import SimpleNamespace

    from scripts.train.engram_host import HostEngram

    world, d, n_ord = 4, 8, 2
    cfg = dc.replace(ladder("L8e").engram, rows=64)
    hosts = [HostEngram(cfg, d, "pytest-engram-ranks", r, world, seed=0) for r in range(world)]
    try:
        gen = torch.Generator().manual_seed(1)
        master, m, v = hosts[0].master.clone(), torch.zeros(64, d), torch.zeros(64, d)
        lr, (b1, b2), eps = 1e-2, (0.9, 0.95), 1e-8
        for step, tokens in enumerate((5, 23, 11), start=1):  # 23 > 5: the buffers must grow
            parts = []
            for h in hosts:
                pending = []
                for _ in range(2):  # two forwards per step (accumulation)
                    ids = torch.randint(0, 64, (1, tokens, n_ord), generator=gen)
                    rows = torch.zeros(1, tokens, d, requires_grad=True)
                    rows.grad = torch.randn(1, tokens, d, generator=gen)
                    pending.append((ids, rows))
                # the reference: ADR-071's rank-side sum, then rank 0's merge of all ranks
                flat = torch.cat([i.reshape(-1) for i, _ in pending])
                gr = torch.cat([r.grad.reshape(-1, d) for _, r in pending])
                uid, inv = torch.unique(flat, return_inverse=True)
                acc = torch.zeros(uid.numel(), d).index_add_(0, inv, gr.repeat_interleave(n_ord, 0))
                parts.append((uid, acc / world))
                h.scatter(SimpleNamespace(pending=pending))
            for h in hosts:
                h.apply(lr, (b1, b2), eps)
            u, inv = torch.unique(torch.cat([p_[0] for p_ in parts]), return_inverse=True)
            g = torch.zeros(u.numel(), d).index_add_(0, inv, torch.cat([p_[1] for p_ in parts]))
            mu = m[u].mul_(b1).add_(g, alpha=1 - b1)
            vu = v[u].mul_(b2).addcmul_(g, g, value=1 - b2)
            m[u], v[u] = mu, vu
            mhat, vhat = mu / (1 - b1**step), vu / (1 - b2**step)
            master[u] = master[u] - lr * mhat / (vhat.sqrt() + eps)
            assert int(hosts[0].touched.sum()) == u.numel()
            assert torch.equal(hosts[0].m, m) and torch.equal(hosts[0].v, v)
            assert torch.equal(hosts[0].master, master)
            assert torch.equal(hosts[0].values, master.to(torch.bfloat16))
    finally:
        hosts[0].close()


def test_engram_host_resume_restores_master_moments_and_t(tmp_path: Path) -> None:
    """ADR-096 §1: a run resumed from a checkpoint continues the table's Adam exactly as the
    uninterrupted run does (master, m, v, t restored), where a fresh table would not; and a
    checkpoint without the state, or from another step, is refused."""
    from types import SimpleNamespace

    from scripts.train.engram_host import STATE_META, HostEngram, load_state_meta

    d, n_ord = 8, 2
    cfg = dc.replace(ladder("L8e").engram, rows=64)
    lr, betas, eps = 1e-2, (0.9, 0.95), 1e-8

    def steps(h: HostEngram, seed: int, n: int) -> None:
        gen = torch.Generator().manual_seed(seed)
        for _ in range(n):
            ids = torch.randint(0, 64, (1, 7, n_ord), generator=gen)
            rows = torch.zeros(1, 7, d, requires_grad=True)
            rows.grad = torch.randn(1, 7, d, generator=gen)
            h.scatter(SimpleNamespace(pending=[(ids, rows)]))
            h.apply(lr, betas, eps)

    def state(h: HostEngram) -> list[torch.Tensor]:
        return [h.master.clone(), h.m.clone(), h.v.clone(), h.values.clone()]

    ref = HostEngram(cfg, d, "pytest-engram-resume-a", 0, 1, seed=0)
    try:
        steps(ref, 1, 3)
        ref.save(tmp_path, step=3)
        steps(ref, 2, 2)  # the uninterrupted run
        want, t_want = state(ref), ref.t
    finally:
        ref.close()
    assert load_state_meta(tmp_path) == {"step": 3, "t": 3, "rows": 64, "d": d}
    res = HostEngram(cfg, d, "pytest-engram-resume-b", 0, 1, seed=0, restore=tmp_path)
    fresh = HostEngram(cfg, d, "pytest-engram-resume-c", 0, 1, seed=0)
    try:
        assert res.t == 3 and res.restored_step == 3 and fresh.restored_step is None
        steps(res, 2, 2)
        steps(fresh, 2, 2)
        assert res.t == t_want == 5
        for got, exp in zip(state(res), want, strict=True):
            assert torch.equal(got, exp)
        assert not torch.equal(fresh.master, want[0])  # the old resume path: a restarted table
    finally:
        res.close()
        fresh.close()
    (tmp_path / STATE_META).unlink()
    with pytest.raises(RuntimeError, match="no L8e optimiser state"):
        HostEngram(cfg, d, "pytest-engram-resume-d", 0, 1, seed=0, restore=tmp_path)


# ---- ADR-072: L5f (attention residuals over iterations) ------------------------------------
def test_l5f_mix_is_uniform_at_init_and_learns() -> None:
    torch.manual_seed(0)
    m = BigMoE(tiny("L5f")).train()
    out = m.loss(torch.randint(0, 97, (2, 65)), r=3)
    w = m.last_mix_weights  # iterations 1..3, then the final blocks' mix
    assert [x.numel() for x in w] == [1, 2, 3, 4]
    assert all(torch.allclose(x, torch.full_like(x, 1 / x.numel()), atol=1e-6) for x in w)
    out.loss.backward()
    mid = m.middle
    assert mid.res_final.grad is not None and mid.res_final.grad.abs().sum() > 0
    assert mid.res_w.grad is not None and mid.res_w.grad.abs().sum() > 0
    with pytest.raises(NotImplementedError):
        tiny("L5f", attention=dc.replace(tiny("L5d").attention))


# ---- ADR-073: L10b′ (4-bit weight fake-quant) ----------------------------------------------
def test_fp4_e2m1_rounds_to_the_grid_per_group() -> None:
    from model.quant import fake_quant

    w = torch.tensor([[6.0, 0.2, 0.3, 2.4, 2.6, 5.1, -1.2, -0.76] + [0.0] * 56])
    q = fake_quant(w, "fp4_e2m1", 64)
    assert q[0, :8].tolist() == [6.0, 0.0, 0.5, 2.0, 3.0, 6.0, -1.0, -1.0]
    two = torch.cat([w, w * 0.5], dim=1)  # second group: absmax 3 -> scale 0.5
    q2 = fake_quant(two, "fp4_e2m1", 64)
    assert torch.allclose(q2[0, 64:72], q[0, :8] * 0.5)
    i4 = fake_quant(torch.linspace(-1, 1, 64)[None], "int4", 64)
    assert i4.unique().numel() <= 16 and (i4 - torch.linspace(-1, 1, 64)).abs().max() < 0.07


def test_qat_linear_is_straight_through_and_swaps_only_attention_and_ffn() -> None:
    from model.quant import QATLinear, set_qat

    torch.manual_seed(0)
    m = BigMoE(tiny("L5-qat0"))
    swapped = [mod for mod in m.modules() if isinstance(mod, QATLinear)]
    assert swapped and not isinstance(m.middle.moe.router.wq, QATLinear)
    assert set_qat(m, True) == len(swapped)
    lin = swapped[0]
    x = torch.randn(3, lin.in_features)
    lin.weight.grad = None
    lin(x).sum().backward()
    g_q = lin.weight.grad.clone()
    lin.qat_on = False
    lin.weight.grad = None
    lin(x).sum().backward()
    assert torch.allclose(g_q, lin.weight.grad)


# ---- ADR-074 (I43): what the bias controller sees -----------------------------------------
def test_controller_as_built_sees_iteration_1_and_all_calls_sees_every_iteration() -> None:
    torch.manual_seed(0)
    m = BigMoE(tiny("L5-balfix")).train()
    moe = m.middle.moe
    seen = []
    orig = moe.router.forward

    def rec(*a, **k):  # noqa: ANN002, ANN003, ANN202
        out = orig(*a, **k)
        seen.append((k.get("j"), out.load))
        return out

    moe.router.forward = rec
    out = m.loss(torch.randint(0, 97, (2, 65)), r=3)
    assert len(moe.call_loads) == 3  # the forward's three iterations, recorded
    out.loss.backward()  # checkpoint replays: 3, 2, 1 -- not recorded
    assert len(moe.call_loads) == 3 and seen[-1][0] == 1  # last_route = iteration 1's replay
    assert torch.allclose(torch.stack(moe.call_loads).mean(0),
                          torch.stack([ld for _, ld in seen[:3]]).mean(0))

