"""Training GFLOP per token *as built* for every ladder preset (ADR-093, ADR-096 §6).

Prints one row per preset at 2 k and at 8 k. At 8 k the expert width is pinned at the 2 k
solve, as the 8 k runs did (`experts.d_ff=896`, `queue_screen_28`). Columns, all per token:

- `solve`: what `costmodel/solve.py` charges for the preset's width (1024 keys everywhere,
  ADR-027; recurrent arms only, at 2 k);
- `as built`: 3 × forward of the trained passes + the no-grad passes (`costmodel/as_built.py`);
- `executed`: as built plus attention the reference code computes and masks (L5g only);
- `vs L0`: as built relative to L0's at the same context;
- `outside`: forward GFLOP outside the model and every budget (L8b's retrieval).

    python -m scripts.analysis.flops_as_built            # table
    python -m scripts.analysis.flops_as_built --json     # machine-readable
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace

from costmodel.as_built import as_built_flops
from model.config import ModelCfg, ladder, ladder_steps


def at_context(cfg: ModelCfg, context: int) -> ModelCfg:
    """`cfg` at another context with the expert width pinned at its own solve."""
    if context == cfg.context:
        return cfg
    pinned = replace(cfg.experts, d_ff=cfg.expert_width())
    return replace(cfg, context=context, experts=pinned)


def rows(contexts: tuple[int, ...] = (2048, 8192)) -> list[dict[str, float | str | int]]:
    out: list[dict[str, float | str | int]] = []
    for ctx in contexts:
        ref = as_built_flops(at_context(ladder("L0"), ctx)).training
        for step in ladder_steps():
            cfg = ladder(step)
            c = at_context(cfg, ctx)
            c.validate()
            ab = as_built_flops(c)
            solve = (
                cfg.derive_width().achieved_flops
                if cfg.arch == "recurrent" and cfg.experts.d_ff is None and ctx == cfg.context
                else float("nan")
            )
            out.append(
                {
                    "arm": step,
                    "context": ctx,
                    "d_ff": c.expert_width(),
                    "solve_gflop": solve / 1e9,
                    "as_built_gflop": ab.training / 1e9,
                    "executed_gflop": ab.executed / 1e9,
                    "vs_l0": ab.training / ref - 1.0,
                    "outside_gflop": ab.outside / 1e9,
                }
            )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--contexts", type=int, nargs="+", default=[2048, 8192])
    a = ap.parse_args()
    table = rows(tuple(a.contexts))
    if a.json:
        print(json.dumps(table, indent=2))
        return
    print(
        f"{'arm':<18} {'ctx':>5} {'d_ff':>5} {'solve':>7} {'as built':>9} {'executed':>9} "
        f"{'vs L0':>7} {'outside':>8}"
    )
    for r in table:
        solve, outside = float(r["solve_gflop"]), float(r["outside_gflop"])
        solve_s = "" if solve != solve else f"{solve:.4f}"
        outside_s = f"{outside:.3f}" if outside else ""
        print(
            f"{r['arm']:<18} {r['context']:>5} {r['d_ff']:>5} {solve_s:>7} "
            f"{r['as_built_gflop']:>9.4f} {r['executed_gflop']:>9.4f} {r['vs_l0']:>+7.1%} "
            f"{outside_s:>8}"
        )


if __name__ == "__main__":
    main()
