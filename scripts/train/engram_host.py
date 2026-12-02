"""L8e's host-resident table and its lazy sparse Adam (ADR-071 §3, updater per ADR-087).

One copy for all DDP ranks, in shared memory (`/dev/shm`): bf16 values (what the forward reads),
fp32 master weights, Adam moments m, v. Per optimiser step:

1. every rank sums its training forwards' row gradients by row (GPU), divided by the world size
   so the update matches DDP's mean, sorts them by owner (row mod world) and copies (rows, grads)
   into its own shared-memory exchange buffer, with the owners' offsets in a small header;
2. barrier; every rank is the owner of the rows with `row % world == rank`: it merges the ranks'
   slices for its rows (in rank order), applies Adam to them (moments of untouched rows are not
   decayed: lazy Adam; bias correction by the global step) and rewrites their bf16 values. The
   owners' row sets are disjoint, so the `world` updates run at once and touch no common row;
3. barrier. No rank gathers again before the update has landed, so there is no staleness.

The update rule and the order of every sum are those of the one-process updater of ADR-071
(`197`); only who applies which rows changed (ADR-087). The table's gradients are not in the
trainer's global-norm clip (they never reach a parameter). The trained values are saved beside
the checkpoint (`engram_values.bf16`) for evaluation.
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch import Tensor

from model.config import EngramCfg
from model.engram import Engram

SHM = Path("/dev/shm")
VALUES_FILE = "engram_values.bf16"
BLOCK_ROWS = 1024  # rows per update block: the block's arithmetic stays in cache


def _barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def _shared(path: Path, numel: int, dtype: torch.dtype) -> Tensor:
    return torch.from_file(str(path), shared=True, size=numel, dtype=dtype)


def load_values(ckpt_dir: Path, cfg: EngramCfg, d: int) -> Tensor:
    """The trained table for evaluation: memory-mapped, read-only use."""
    return _shared(ckpt_dir / VALUES_FILE, cfg.rows * d, torch.bfloat16).view(cfg.rows, d)


class HostEngram:
    def __init__(
        self, cfg: EngramCfg, d: int, run_id: str, rank: int, world: int, seed: int
    ) -> None:
        self.cfg, self.d, self.rank, self.world = cfg, d, rank, world
        tag = re.sub(r"[^A-Za-z0-9_.-]", "_", run_id)
        self.dir = SHM / f"bigmoe-engram-{tag}"
        n = cfg.rows * d
        if rank == 0:
            self.dir.mkdir(exist_ok=True)
            for f in self.dir.iterdir():  # a crashed run's leftovers
                f.unlink()
        _barrier()
        self.values = _shared(self.dir / "values", n, torch.bfloat16).view(cfg.rows, d)
        self.master = _shared(self.dir / "master", n, torch.float32).view(cfg.rows, d)
        self.m = _shared(self.dir / "m", n, torch.float32).view(cfg.rows, d)
        self.v = _shared(self.dir / "v", n, torch.float32).view(cfg.rows, d)
        # exchange: per rank a header [capacity, offset_0 .. offset_world] and, from its first
        # step, a rows buffer and a gradient buffer of `capacity` rows sorted by owner
        self.hdr = [_shared(self.dir / f"hdr.{r}", world + 2, torch.int64) for r in range(world)]
        self.touched = _shared(self.dir / "touched", world, torch.int64)
        self._bufs: dict[int, tuple[int, Tensor, Tensor]] = {}
        if rank == 0:
            g = torch.Generator().manual_seed(seed + 0xE6)
            for i in range(0, cfg.rows, 1 << 16):  # chunked init: no 6 GB temporary
                blk = torch.randn(min(1 << 16, cfg.rows - i), d, generator=g) * cfg.init_std
                self.master[i : i + blk.shape[0]] = blk
                self.values[i : i + blk.shape[0]] = blk.to(torch.bfloat16)
            self.m.zero_()
            self.v.zero_()
        _barrier()
        self.t = 0
        self.last: dict[str, float] = {}

    def _buf(self, r: int) -> tuple[Tensor, Tensor]:
        """Rank r's exchange buffers at the capacity its header states (re-mapped if it grew)."""
        cap = int(self.hdr[r][0])
        got = self._bufs.get(r)
        if got is None or got[0] != cap:
            rows = _shared(self.dir / f"rows.{r}", cap, torch.int64)
            grad = _shared(self.dir / f"grad.{r}", cap * self.d, torch.float32).view(cap, self.d)
            got = (cap, rows, grad)
            self._bufs[r] = got
        return got[1], got[2]

    @torch.no_grad()
    def scatter(self, module: Engram) -> None:
        """Phase 1, every rank: this rank's row gradients, by row, into its exchange buffer."""
        pending, module.pending = module.pending, []
        n_ord = len(self.cfg.ngrams)
        hdr = self.hdr[self.rank]
        if not pending:
            hdr[1:] = 0
            return
        ids = torch.cat([i.reshape(-1, n_ord) for i, _ in pending])
        grads = torch.cat(
            [
                (r.grad if r.grad is not None else torch.zeros_like(r)).reshape(-1, self.d)
                for _, r in pending
            ]
        )
        flat = ids.reshape(-1)
        uid, inv = torch.unique(flat, return_inverse=True)
        acc = torch.zeros(uid.numel(), self.d, device=grads.device)
        acc.index_add_(0, inv, grads.float().repeat_interleave(n_ord, dim=0))
        acc /= self.world
        owner = uid % self.world
        order = torch.argsort(owner, stable=True)  # by owner; ascending row within an owner
        n = uid.numel()
        if n > int(hdr[0]):
            hdr[0] = max(n, flat.numel())  # a step never has more distinct rows than lookups
        rows_buf, grad_buf = self._buf(self.rank)
        rows_buf[:n].copy_(uid[order])
        grad_buf[:n].copy_(acc[order])
        hdr[1] = 0
        hdr[2:] = torch.bincount(owner, minlength=self.world).cumsum(0).cpu()

    @torch.no_grad()
    def apply(self, lr: float, betas: tuple[float, float], eps: float) -> None:
        """Phase 2, every rank: lazy sparse Adam on the touched rows this rank owns."""
        own = self.rank
        rows_parts, grad_parts = [], []
        for r in range(self.world):
            lo, hi = int(self.hdr[r][1 + own]), int(self.hdr[r][2 + own])
            if hi > lo:
                rows_buf, grad_buf = self._buf(r)
                rows_parts.append(rows_buf[lo:hi])
                grad_parts.append(grad_buf[lo:hi])
        self.t += 1
        if not rows_parts:
            self.touched[own] = 0
            return
        u, inv = torch.unique(torch.cat(rows_parts), return_inverse=True)
        g = torch.zeros(u.numel(), self.d)
        at = 0
        for part in grad_parts:  # rank order: the one-process updater's order of summation
            g.index_add_(0, inv[at : at + part.shape[0]], part)
            at += part.shape[0]
        b1, b2 = betas
        c1, c2 = 1 - b1**self.t, 1 - b2**self.t
        threads = torch.get_num_threads()
        torch.set_num_threads(max(1, (os.cpu_count() or 1) // self.world))
        try:
            for i in range(0, u.numel(), BLOCK_ROWS):
                ub, gb = u[i : i + BLOCK_ROWS], g[i : i + BLOCK_ROWS]
                m = self.m.index_select(0, ub).mul_(b1).add_(gb, alpha=1 - b1)
                v = self.v.index_select(0, ub).mul_(b2).addcmul_(gb, gb, value=1 - b2)
                self.m.index_copy_(0, ub, m)
                self.v.index_copy_(0, ub, v)
                m.div_(c1).mul_(lr)  # lr * mhat
                v.div_(c2).sqrt_().add_(eps)  # sqrt(vhat) + eps
                w = self.master.index_select(0, ub).sub_(m.div_(v))
                self.master.index_copy_(0, ub, w)
                self.values.index_copy_(0, ub, w.to(torch.bfloat16))
        finally:
            torch.set_num_threads(threads)
        self.touched[own] = u.numel()

    def step(self, module: Engram, lr: float, betas: tuple[float, float], eps: float) -> None:
        t0 = time.time()
        self.scatter(module)
        t1 = time.time()
        _barrier()
        self.apply(lr, betas, eps)
        _barrier()
        self.last = {
            "engram_rows": float(self.touched.sum()),
            "engram_scatter_s": t1 - t0,
            "engram_update_s": time.time() - t1,
        }

    def save(self, ckpt_dir: Path) -> None:
        """rank 0: the bf16 values beside the checkpoint (evaluation reads them)."""
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        tmp = ckpt_dir / (VALUES_FILE + ".tmp")
        _write(self.values, tmp)
        tmp.replace(ckpt_dir / VALUES_FILE)

    def close(self) -> None:
        _barrier()
        if self.rank == 0:
            for f in self.dir.iterdir():
                f.unlink()
            self.dir.rmdir()


def _write(t: Tensor, path: Path) -> None:
    out = _shared(path, t.numel(), t.dtype).view_as(t)
    out.copy_(t)
