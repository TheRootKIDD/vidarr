"""Rig 060 (I61): re-score a finished run's final checkpoint on ONE GPU with the trainer's own
`evaluate()`, two ways: world=1 (all windows, batches of 8 in order) and an emulated world=4
(rank r's windows[r::4], scored serially and summed), which is the trainer's DDP final eval
without the all-reduce. Usage: python experiments/060-i61-rescore/scripts/rescore.py <device> <run>"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/rootkidd/Projects/vidarr")
from scripts.analysis.probe_routing import RESULTS_DIR, load_run
from scripts.train.data import MemmapCorpus
from scripts.train.heldout import CleanMasks
import scripts.train.train as T
from scripts.train.train import evaluate

T.dist.all_reduce = lambda *a, **k: None  # emulated ranks are summed here, not all-reduced

dev = torch.device(sys.argv[1])
rid = sys.argv[2]
model, cfg, step = load_run(RESULTS_DIR / rid, dev)
doc = json.load(open(RESULTS_DIR / rid / "summary.json"))
corpus = MemmapCorpus(Path("/mnt/nvme/corpus/fineweb-edu/tok-mistral32k"))
clean = CleanMasks(np.asarray(corpus.val))
out = {"id": rid, "step": step, "recorded": doc.get("val_loss", doc.get("final", {}).get("val_loss")), "recorded_clean": doc.get("val_loss_clean")}
ev = evaluate(model, corpus, cfg, 0, 1, None, dev, cfg.middle.r_max, clean)
out["w1"], out["w1_clean"] = ev["val_loss"], ev["val_loss_clean"]
print(json.dumps(out), flush=True)
s = c = sc = tc = 0.0
for r in range(4):
    ev = evaluate(model, corpus, cfg, r, 4, None, dev, cfg.middle.r_max, clean)
    s += ev["val_loss"] * ev["val_windows"]; c += ev["val_windows"]
    sc += ev["val_loss_clean"] * ev["val_clean_targets"]; tc += ev["val_clean_targets"]
out["w4"], out["w4_clean"], out["windows"] = s / c, sc / tc, c
print(json.dumps(out), flush=True)
