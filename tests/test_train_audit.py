"""The trainer's audit fixes: eval depth (ADR-096 §2), subset evals logged as such (§7), the
clean held-out figure (ADR-095), and the learning rate as a flag that scales the whole
schedule (ADR-094 §2)."""

from __future__ import annotations

import dataclasses as dc
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from model.config import HaltingCfg
from model.model import BigMoE
from scripts.train.data import MemmapCorpus
from scripts.train.heldout import (
    CleanMasks,
    clean_target_masks,
    doc_bounds,
    dup_token_mask,
    window_starts,
)
from scripts.train.train import TrainArgs, eval_depth, evaluate, lr_at, parse_args
from tests.test_model_semantics import tiny

CORPUS = Path("/mnt/nvme/corpus/fineweb-edu/tok-mistral32k")


# ---- ADR-096 §2 ---------------------------------------------------------------------------
def test_eval_depth_is_r_max_or_the_configured_one_never_the_sampled_one() -> None:
    cfg = tiny("L5")
    a = TrainArgs(rung="L5", id="t", tokens=1e6, r_schedule="uniform")
    assert eval_depth(cfg, a) == cfg.middle.r_max
    assert eval_depth(cfg, dc.replace(a, eval_r=2)) == 2
    act = dc.replace(cfg, halting=HaltingCfg(mode="act"))
    assert eval_depth(act, a) is None


# ---- ADR-095: the duplicate mask -------------------------------------------------------------
def test_dup_mask_covers_whole_documents_and_aligns_with_window_targets() -> None:
    # docs: [5 6 2] [7 8 9 2] [4 2] [3 3 3 3 2], then a tail without EOS
    val = np.array([5, 6, 2, 7, 8, 9, 2, 4, 2, 3, 3, 3, 3, 2, 9, 9], dtype=np.uint16)
    starts, ends = doc_bounds(val)
    assert starts.tolist() == [0, 3, 7, 9] and ends.tolist() == [2, 6, 8, 13]
    dup = dup_token_mask(val, [1, 3], n_docs=4)
    assert dup.nonzero()[0].tolist() == [3, 4, 5, 6, 9, 10, 11, 12, 13]
    with pytest.raises(ValueError, match="documents"):
        dup_token_mask(val, [1], n_docs=5)
    ctx = 4  # windows start at 0, 4, 8 (val_windows' range); targets are val[s+1 : s+5]
    assert list(window_starts(len(val), ctx)) == [0, 4, 8]
    masks = clean_target_masks(dup, ctx)
    for s, m in zip(window_starts(len(val), ctx), masks, strict=True):
        assert m.shape == (1, ctx)
        assert m[0].tolist() == (~dup[s + 1 : s + ctx + 1]).tolist()


@pytest.mark.skipif(not (CORPUS / "val.bin").exists(), reason="needs the ADR-014 corpus")
def test_dup_mask_reproduces_rig_059_on_the_real_held_out_set() -> None:
    corpus = MemmapCorpus(CORPUS)
    cm = CleanMasks(np.asarray(corpus.val))
    assert cm.n_docs == 10_000 and len(corpus.val) == 11_481_324
    assert int(cm.dup.sum()) == 971_161  # dup_docs.json's tokens_exact
    masks = cm.windows(2048)
    assert len(masks) == len(corpus.val_windows(2048))
    # targets of full windows: the tail past the last window is not scored
    assert sum(int((~m).sum()) for m in masks) <= 971_161


# ---- ADR-095 / ADR-096 §7: the trainer's eval -----------------------------------------------
def test_masked_loss_leaves_main_unchanged() -> None:
    torch.manual_seed(0)
    cfg = tiny("L5")
    m = BigMoE(cfg).eval()
    toks = torch.randint(3, cfg.vocab, (2, cfg.context + 1))
    mask = torch.rand(2, cfg.context) > 0.3
    with torch.no_grad():
        plain = m.loss(toks, r=3)
        got = m.loss(toks, r=3, loss_mask=mask)
        h, _ = m.forward_hidden(toks[:, :-1], r=3)
        per = torch.nn.functional.cross_entropy(
            m.head(h).float().reshape(-1, cfg.vocab), toks[:, 1:].reshape(-1), reduction="none"
        )
    assert plain.masked is None and got.masked is not None
    assert torch.equal(plain.main, got.main)  # the record is bit-identical
    s, n = got.masked
    assert int(n) == int(mask.sum())
    assert float(s) == pytest.approx(float(per[mask.reshape(-1)].double().sum()), rel=1e-5)


def _toy_corpus(tmp: Path, vocab: int, n: int) -> tuple[MemmapCorpus, np.ndarray]:
    g = np.random.default_rng(0)
    val = g.integers(3, vocab, n).astype(np.uint16)
    val[g.choice(n, n // 20, replace=False)] = 2  # documents
    val[-1] = 2
    val.tofile(tmp / "val.bin")
    (tmp / "manifest.json").write_text(json.dumps({"train_shards": [], "vocab_size": vocab}))
    return MemmapCorpus(tmp), val


def test_evaluate_logs_subset_and_clean_loss(tmp_path: Path) -> None:
    torch.manual_seed(0)
    cfg = tiny("L5")
    corpus, val = _toy_corpus(tmp_path, cfg.vocab, 40 * cfg.context)
    n_docs = len(doc_bounds(val)[0])
    dup_docs = list(range(0, n_docs, 3))
    path = tmp_path / "dup.json"
    path.write_text(json.dumps({"n_docs": n_docs, "exact_full_doc_in_train": dup_docs}))
    clean = CleanMasks(val, path)
    m = BigMoE(cfg)
    dev = torch.device("cpu")
    full = evaluate(m, corpus, cfg, 0, 1, None, dev, 3, clean)
    sub = evaluate(m, corpus, cfg, 0, 1, 10 * cfg.context, dev, 3, clean)
    n_win = len(corpus.val_windows(cfg.context))
    assert full["val_subset"] == 0.0 and full["val_windows"] == full["val_windows_total"] == n_win
    assert sub["val_subset"] == 1.0 and sub["val_windows"] < sub["val_windows_total"] == n_win
    # the clean figure by hand: per-token losses over the non-duplicate targets
    m.eval()
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for w, mk in zip(corpus.val_windows(cfg.context), clean.windows(cfg.context), strict=True):
            h, _ = m.forward_hidden(w[:, :-1], r=3)
            per = torch.nn.functional.cross_entropy(
                m.head(h).float().reshape(-1, cfg.vocab), w[:, 1:].reshape(-1), reduction="none"
            )
            tot += float(per[mk.reshape(-1)].double().sum())
            cnt += int(mk.sum())
    assert full["val_clean_targets"] == cnt
    assert full["val_loss_clean"] == pytest.approx(tot / cnt, rel=1e-5)
    assert full["val_loss_clean"] != pytest.approx(full["val_loss"], rel=1e-6)


# ---- ADR-094 §2: the learning rate ----------------------------------------------------------
def test_lr_flag_is_honoured_and_scales_warmup_cosine_and_floor() -> None:
    a, sets = parse_args(["--rung", "L0", "--id", "x", "--tokens", "1e9", "--lr", "3e-4"])
    assert a.lr == 3e-4 and sets == []
    b, _ = parse_args(["--rung", "L0", "--id", "x", "--tokens", "1e9"])
    assert b.lr == 6e-4  # every run 100-219
    total = 1907  # a `screen` run: 1e9 // 524,288
    for lr in (3e-4, 1.2e-3):
        c = dc.replace(b, lr=lr)
        for step in (0, 10, 37, 38, 500, 1000, 1906, 5000):
            assert lr_at(step, total, c) == pytest.approx(lr / 6e-4 * lr_at(step, total, b))
    assert lr_at(total, total, b) == pytest.approx(6e-4 * b.min_lr_frac)  # the floor


# ---- ADR-096 §5: L8b's query encoder --------------------------------------------------------
BGE = Path("/mnt/nvme/memory/encoder/bge-base-en-v1.5")


def _queries() -> list[list[int]]:
    g = torch.Generator().manual_seed(0)
    return [torch.randint(5, 90, (n,), generator=g).tolist() for n in (9, 21, 3, 16, 6, 21)]


def test_query_encoding_does_not_depend_on_the_other_queries() -> None:
    """A tiny stand-in BERT: each query's vector is the same alone and inside a batch of
    queries of other lengths, and the output keeps the input order."""
    from transformers import BertConfig, BertModel

    from scripts.train.teacher import encode_by_length

    torch.manual_seed(0)
    enc = BertModel(
        BertConfig(vocab_size=100, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                   intermediate_size=64, max_position_embeddings=64)
    ).eval()
    ids = _queries()
    batch = encode_by_length(enc, ids)
    alone = torch.cat([encode_by_length(enc, [x]) for x in ids])
    assert batch.shape == (6, 32)
    torch.testing.assert_close(batch, alone, atol=1e-6, rtol=1e-6)
    assert torch.allclose(batch.norm(dim=-1), torch.ones(6))


@pytest.mark.skipif(
    not (torch.cuda.is_available() and (BGE / "model.safetensors").exists()),
    reason="needs a GPU and the table's encoder",
)
def test_bge_query_encoding_under_fp16_is_batch_independent() -> None:
    """The real encoder under fp16 autocast: a query's vector is bit-identical alone, among
    queries of other lengths, and among 40 other queries of its own length (three calls of
    16 rows); padding made them differ (rig `059`)."""
    from transformers import AutoModel

    from scripts.train.teacher import encode_by_length

    enc = AutoModel.from_pretrained(BGE).to("cuda").eval()
    ids = [[101, *x, 102] for x in _queries()]
    alone = torch.cat([encode_by_length(enc, [x]) for x in ids])
    assert torch.equal(encode_by_length(enc, ids), alone)
    g = torch.Generator().manual_seed(5)
    same = [[101, *torch.randint(1000, 20000, (14,), generator=g).tolist(), 102] for _ in range(40)]
    mixed = same[:17] + [ids[3]] + same[17:]  # ids[3] has 16 tokens too
    assert torch.equal(encode_by_length(enc, mixed)[17], alone[3])


# ---- ADR-091 §4: the fake-quant group size --------------------------------------------------
@pytest.mark.parametrize("group", [16, 32, 64])
def test_fake_quant_scales_per_group_of_the_given_size(group: int) -> None:
    from model.quant import fake_quant, set_qat, swap_linears

    w = torch.full((2, 64), 3.0)  # a group of 3s has scale 0.5: exact
    w[:, 0] = 48.0  # an outlier in the first group only: scale 8, so 3 -> 0.375 -> 0.5 -> 4
    q = fake_quant(w, "fp4_e2m1", group)
    assert torch.equal(q[:, 1:group], torch.full((2, group - 1), 4.0))
    assert torch.equal(q[:, group:], torch.full((2, 64 - group), 3.0))
    if group > 32:
        return  # the toy model's narrowest input (expert width 32) takes groups up to 32
    torch.manual_seed(0)
    m = BigMoE(tiny("L5"))
    swapped = swap_linears(m, "fp4_e2m1", group)
    assert swapped and all(lin.qat_group == group for lin in swapped)
    assert set_qat(m, True) == len(swapped)
    out = m.loss(torch.randint(3, 97, (1, 65)), r=3)
    assert torch.isfinite(out.loss)
