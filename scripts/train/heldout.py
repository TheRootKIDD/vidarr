"""Held-out de-duplication (ADR-095): which `val.bin` targets are copies of training text.

Rig `059` found 811 of the 10 000 held-out documents to be exact copies of training documents
(`experiments/059-audit-rescore/dup_docs.json`, key `exact_full_doc_in_train`; documents are
`val.bin` split at EOS, in order, each span including its EOS). The full held-out loss stays
the record (`val_loss`); `val_loss_clean` scores the same windows with those documents'
targets masked out, as the audit's rescore did (`059`'s `scripts/mask.py` and `score.py`).

A window w of `context` tokens starts at w × context and predicts `val[w·T + 1 : w·T + T + 1]`
(`MemmapCorpus.val_windows`), so its clean mask is the complement of the duplicate-token mask
over exactly that slice.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

EOS = 2
DUP_DOCS = Path(__file__).resolve().parents[2] / "experiments/059-audit-rescore/dup_docs.json"
DUP_KEY = "exact_full_doc_in_train"


def doc_bounds(val: np.ndarray, eos: int = EOS) -> tuple[np.ndarray, np.ndarray]:
    """(starts, ends) of every EOS-terminated document; `ends` index the EOS itself."""
    ends = np.flatnonzero(np.asarray(val) == eos)
    starts = np.r_[0, ends[:-1] + 1]
    return starts, ends


def load_dup_docs(path: Path = DUP_DOCS) -> tuple[list[int], int]:
    """The duplicate documents' indices and the document count they were indexed against."""
    doc = json.loads(Path(path).read_text())
    return [int(i) for i in doc[DUP_KEY]], int(doc["n_docs"])


def dup_token_mask(val: np.ndarray, docs: list[int], n_docs: int | None = None) -> np.ndarray:
    """[len(val)] bool, True on every token (EOS included) of a listed document. `n_docs`, if
    given, must equal the number of documents in `val`, or the indices mean something else."""
    starts, ends = doc_bounds(val)
    if n_docs is not None and len(starts) != n_docs:
        raise ValueError(
            f"val.bin has {len(starts)} documents, the duplicate list was built on {n_docs}"
        )
    mask = np.zeros(len(val), dtype=bool)
    for i in docs:
        mask[starts[i] : ends[i] + 1] = True
    return mask


def window_starts(n_val: int, context: int, max_tokens: int | None = None) -> range:
    """Start offsets of the held-out windows, as `MemmapCorpus.val_windows` cuts them."""
    total = n_val if max_tokens is None else min(n_val, max_tokens)
    return range(0, total - (context + 1), context)


def clean_target_masks(
    dup: np.ndarray, context: int, max_tokens: int | None = None
) -> list[torch.Tensor]:
    """Per held-out window, [1, context] bool: True where the target is not in a duplicate."""
    return [
        torch.from_numpy(~dup[s + 1 : s + context + 1].copy())[None]
        for s in window_starts(len(dup), context, max_tokens)
    ]


class CleanMasks:
    """The trainer's and the evals' view: the duplicate mask of one corpus's `val.bin`."""

    def __init__(self, val: np.ndarray, path: Path = DUP_DOCS) -> None:
        docs, n_docs = load_dup_docs(path)
        self.dup = dup_token_mask(val, docs, n_docs)
        self.n_docs = n_docs

    def windows(self, context: int, max_tokens: int | None = None) -> list[torch.Tensor]:
        return clean_target_masks(self.dup, context, max_tokens)
