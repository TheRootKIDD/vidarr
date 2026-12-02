"""ADR-088: starting a run from a finished run's checkpoint (`--init-from`)."""

from __future__ import annotations

from pathlib import Path

import torch

from model.model import BigMoE
from scripts.train.train import TrainArgs, load_init, lr_at, make_optimizer
from tests.test_model_semantics import tiny


def _step(model: BigMoE, opt: torch.optim.Optimizer, toks: torch.Tensor, lr: float) -> float:
    for g in opt.param_groups:
        g["lr"] = lr
    loss = model(toks, r=3).loss
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    return float(loss.detach())


def test_init_from_reproduces_the_checkpoint_and_its_next_step(tmp_path: Path) -> None:
    a = TrainArgs(rung="L5", id="t", tokens=1e6, init_from=str(tmp_path / "latest.pt"))
    cfg = tiny("L5")
    torch.manual_seed(0)
    batches = [torch.randint(0, cfg.vocab, (2, cfg.context + 1)) for _ in range(4)]
    m = BigMoE(cfg)
    opt = make_optimizer(m, a)
    for b in batches[:2]:  # a "finished run": two steps, so the Adam moments are not zero
        _step(m, opt, b, 6e-4)
    state = {"model": m.state_dict(), "opt": opt.state_dict(), "step": 2, "tokens": 7}
    torch.save(state, a.init_from)

    torch.manual_seed(1)  # a different initialisation, to be overwritten
    m2 = BigMoE(cfg)
    opt2 = make_optimizer(m2, a)
    assert load_init(m2, opt2, Path(a.init_from), "cpu") == (2, 7)
    m.eval(), m2.eval()
    with torch.no_grad():  # zero further steps: the same function
        assert torch.equal(m(batches[2], r=3).main, m2(batches[2], r=3).main)
    m.train(), m2.train()
    # the floor learning rate at every further step, whatever the total
    assert lr_at(0, 192, a) == lr_at(191, 192, a) == a.lr * a.min_lr_frac
    for i, b in enumerate(batches[2:]):  # further steps equal the run continued in process
        lr = lr_at(i, 2, a)
        assert _step(m, opt, b, lr) == _step(m2, opt2, b, lr)
    for p, q in zip(m.parameters(), m2.parameters(), strict=True):
        assert torch.equal(p, q)


def test_without_init_from_the_schedule_is_unchanged() -> None:
    a = TrainArgs(rung="L5", id="t", tokens=1e6)
    assert lr_at(0, 100, a) == a.lr / 2  # warm-up of 2 steps
    assert abs(lr_at(100, 100, a) - a.lr * a.min_lr_frac) < 1e-12
