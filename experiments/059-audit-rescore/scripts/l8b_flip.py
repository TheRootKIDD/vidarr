import sys, json, torch
from pathlib import Path
sys.path.insert(0, "/home/rootkidd/Projects/vidarr")
from scripts.analysis.probe_routing import RESULTS_DIR, load_run
from scripts.analysis.eval_context import CORPUS, token_losses
from scripts.train.data import MemmapCorpus
dev = torch.device(sys.argv[2]); model, cfg, _ = load_run(RESULTS_DIR / sys.argv[1], dev)
wins = MemmapCorpus(Path(CORPUS)).val_windows(cfg.context, None)[:64]
mem = model.middle.mem
flips = tot = 0
with torch.no_grad():
    for i in range(0, 64, 8):
        x = torch.cat(wins[i:i+8]).to(dev)
        nb_batch = mem.neighbours(x[:, :-1])
        nb_single = torch.cat([mem.neighbours(x[j:j+1, :-1]) for j in range(8)])
        flips += int((nb_batch != nb_single).any(-1).sum()); tot += nb_batch.shape[0]*nb_batch.shape[1]
    l1 = torch.cat([token_losses(model, w.to(dev)) for w in wins]).double().mean()
    l8 = torch.cat([token_losses(model, torch.cat(wins[i:i+8]).to(dev)) for i in range(0, 64, 8)]).double().mean()
print(json.dumps({"boundaries": tot, "boundaries_with_changed_neighbours": flips, "loss_batch1": float(l1), "loss_batch8": float(l8), "diff": float(l8-l1)}))
