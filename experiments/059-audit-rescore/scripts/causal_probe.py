"""Empirical causality / batch-independence probe on trained checkpoints (read-only)."""
import sys, json, torch
from pathlib import Path
sys.path.insert(0, "/home/rootkidd/Projects/vidarr")
from scripts.analysis.probe_routing import RESULTS_DIR, load_run
from scripts.analysis.eval_context import CORPUS
from scripts.train.data import MemmapCorpus

run_id, dev = sys.argv[1], torch.device(sys.argv[2] if len(sys.argv) > 2 else "cuda")
torch.manual_seed(0)
model, cfg, step = load_run(RESULTS_DIR / run_id, dev)
T = cfg.context
wins = MemmapCorpus(Path(CORPUS)).val_windows(T, None)
a = wins[0][:, :T].to(dev); b = wins[1][:, :T].to(dev)
V = cfg.vocab if hasattr(cfg, "vocab") else 32000

@torch.no_grad()
def hid(x):
    h, _ = model.forward_hidden(x)
    return h.float()

out = {"id": run_id, "step": step, "T": T}
base = hid(a)
# 1) future perturbation at several cut points p: positions < p must not change
for p in [T // 4 + 7, T // 2, T // 2 + 9, 3 * T // 4 + 3]:
    x = a.clone(); x[:, p:] = torch.randint(0, V, x[:, p:].shape, device=dev)
    h = hid(x)
    d = (h[:, :p] - base[:, :p]).abs()
    out[f"future_cut_{p}"] = {"max_abs_diff_before_p": float(d.max()),
                              "first_pos_diff>1e-3": int((d.amax(-1)[0] > 1e-3).nonzero()[0]) if (d > 1e-3).any() else None,
                              "base_scale": float(base[:, :p].abs().mean())}
# 2) determinism: same input twice
out["repeat_max_abs_diff"] = float((hid(a) - base).abs().max())
# 3) batch independence: a alone vs a batched with b
hb = hid(torch.cat([a, b]))
out["batch_dep_max_abs_diff"] = float((hb[:1] - base).abs().max())
print(json.dumps(out))
