"""The as-built FLOPs count (ADR-093, ADR-096 §6), the router and L8e accounting fixes, and
L1-fg's shapes, parameters and FLOPs against L1 (ADR-094 §1)."""

from __future__ import annotations

import dataclasses as dc

import pytest
import torch

from costmodel.as_built import as_built_flops, causal_keys
from costmodel.config import Experts, Model
from costmodel.flops import dense_baseline_flops_per_token, router_flops
from model.config import ladder, ladder_steps
from model.model import BigMoE
from scripts.analysis.flops_as_built import at_context

GF = 1e9


def gf(step: str, context: int = 2048) -> float:
    return as_built_flops(at_context(ladder(step), context)).training / GF


def router_query(step: str) -> float:
    """The router's query projection over the r_max iterations, training (3 x forward)."""
    c = ladder(step)
    return 3 * c.middle.r_max * 2 * (c.d + c.middle.depth_embed) * c.router.d_r / GF


def test_l0_is_the_dense_baseline_formula() -> None:
    ref = 3 * dense_baseline_flops_per_token(12, 768, 2048, 768, 256, causal_keys(2048), 32000)
    assert gf("L0") * GF == pytest.approx(ref)
    assert gf("L0") == pytest.approx(0.566, abs=5e-4)  # the audit's figure


def test_audit_figures() -> None:
    """ADR-093's table. L5 family, L5e and L8b's retrieval reproduce as counted. The audit's
    L5d / L5h and 8 k figures leave out the router's query projection (2 (d + d_e) d_r per
    iteration, 0.0051 GFLOP at r = 8); with it removed they reproduce too."""
    for arm in ("L5", "L5-ne128", "L5-pm", "L5c", "L7b", "L8e", "L5f"):
        assert 0.5995 <= gf(arm) <= 0.6035, arm
    assert gf("L5e") == pytest.approx(0.647, abs=5e-4)
    assert gf("L5d") - router_query("L5d") == pytest.approx(0.569, abs=6e-4)
    assert gf("L5h-jb1") == pytest.approx(gf("L5d"))
    assert gf("L5", 8192) - router_query("L5") == pytest.approx(0.934, abs=6e-4)
    assert gf("L5d", 8192) - router_query("L5d") == pytest.approx(0.795, abs=6e-4)
    out = as_built_flops(ladder("L8b-pv")).outside / GF
    assert out == pytest.approx(0.44, abs=0.01)


def test_l5g_counts_selected_keys_and_the_scoring_pass() -> None:
    ab = as_built_flops(ladder("L5g-fsss"))
    c = ladder("L5g-fsss")
    # 6 sparse iterations read k_sel = 128 of G (segment 0 has none): mean 96 keys, not 768
    qw = c.attention.heads * c.attention.head_dim
    assert ab.masked == pytest.approx(6 * 4 * qw * (768 - 96))
    assert ab.executed - ab.training == pytest.approx(3 * ab.masked)
    assert ab.no_grad == pytest.approx(2 * (2 * 768 * qw + 2 * qw * 768))
    assert ab.training < as_built_flops(ladder("L5d")).training < ab.executed


def test_router_term_uses_plain_keys_when_built_with_them() -> None:
    plain = Model(experts=Experts(n_e=128, k=4, product_keys=False))
    prod = Model(experts=Experts(n_e=128, k=4, product_keys=True))
    q = 2 * (768 + 64) * 128
    assert router_flops(plain) == q + 2 * 128 * 128
    assert router_flops(prod) == q + 2 * 128 * 12  # ceil(sqrt(128)) = 12


def test_no_existing_preset_changes_its_solved_width() -> None:
    """ADR-096 §6's fixes (plain-key router term, 6 d^2 for L8e, N_e g keys for L7) leave every
    recorded width where it was: old runs stay reproducible."""
    widths = {
        "L5": 896, "L5-ne1": 1792, "L5-ne128": 448, "L7b": 448, "L7-g4": 896, "L8e": 896,
        "L8": 704, "L8b": 704, "L8b-pv": 832, "L4": 960, "L5-medium": 1920,
        "L8b-pv-medium": 1856, "L5d": 896, "L5h-jb1": 896, "L5f": 896,
    }
    for arm, w in widths.items():
        assert ladder(arm).expert_width() == w, arm


def test_every_preset_has_an_as_built_count() -> None:
    for step in ladder_steps():
        for ctx in (2048, 8192):
            ab = as_built_flops(at_context(ladder(step), ctx))
            assert ab.training > 0 and ab.executed >= ab.training, (step, ctx)


# ---- L1-fg (ADR-094 §1) ---------------------------------------------------------------------
def test_l1fg_matches_l1_in_active_and_total_ff_width() -> None:
    l1, fg = ladder("L1"), ladder("L1-fg")
    assert l1.expert_width() == 1024 and fg.expert_width() == 256
    active_l1 = l1.router.k * l1.expert_width()
    active_fg = (fg.router.k + fg.experts.n_shared) * fg.expert_width()
    assert active_fg == active_l1 == 2048
    total_l1 = l1.router.n_experts * l1.expert_width()
    total_fg = (fg.router.n_experts + fg.experts.n_shared) * fg.expert_width()
    assert total_fg == total_l1 == 8192


def test_l1fg_params_equal_l1s_up_to_the_router_keys() -> None:
    with torch.device("meta"):
        p1 = BigMoE(ladder("L1")).n_params()
        pf = BigMoE(ladder("L1-fg")).n_params()
    d_r = ladder("L1").router.d_r
    assert pf["total"] - p1["total"] == 12 * (31 - 8) * d_r  # one key per routed expert


def test_l1fg_flops_within_one_percent_of_l1() -> None:
    for ctx in (2048, 8192):
        assert abs(gf("L1-fg", ctx) / gf("L1", ctx) - 1) < 0.01


def test_l1fg_shared_expert_runs_on_every_token_with_gate_one() -> None:
    from model.moe import MoE

    torch.manual_seed(0)
    cfg = dc.replace(ladder("L1-fg"), d=32)
    moe = MoE(cfg)
    assert len(moe.shared) == 1 and len(moe.experts) == 31 and moe.router.k == 7
    x = torch.randn(2, 5, 32)
    with torch.no_grad():
        full, _ = moe(x)
        route = moe.last_route
        assert route is not None and route.idx.shape == (10, 7)
        shared_out = moe.shared[0](x.reshape(-1, 32)).view_as(x)
        for p in moe.shared.parameters():
            p.zero_()
        routed_only, _ = moe(x)  # the routing does not depend on the shared expert
    assert torch.equal(moe.last_route.idx, route.idx)
    torch.testing.assert_close(full - routed_only, shared_out, atol=1e-6, rtol=1e-5)


def test_existing_presets_have_no_shared_experts() -> None:
    for step in ladder_steps():
        if step != "L1-fg":
            assert ladder(step).experts.n_shared == 0, step
