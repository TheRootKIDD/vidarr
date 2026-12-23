import sys, json, numpy as np, torch
from pathlib import Path
sys.path.insert(0, "/home/rootkidd/Projects/vidarr")
from scripts.analysis.probe_routing import RESULTS_DIR, load_run
from scripts.analysis.eval_context import CORPUS, token_losses
from scripts.train.data import MemmapCorpus
dev = torch.device(sys.argv[1])
mf = np.load('dup_exact.npy'); mp = np.load('dup_prefix.npy')
for rid in sys.argv[2:]:
    model, cfg, step = load_run(RESULTS_DIR / rid, dev)
    T = cfg.context
    wins = MemmapCorpus(Path(CORPUS)).val_windows(T, None)
    sums = np.zeros(3); cnt = np.zeros(3)  # all, clean(exact), clean(prefix)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(wins), 4):
            x = torch.cat(wins[i:i+4]).to(dev)
            l = token_losses(model, x).double().cpu().numpy()
            for j in range(l.shape[0]):
                w = i + j; tgt = slice(w*T+1, w*T+T+1)
                ef, ep = mf[tgt], mp[tgt]; lj = l[j]
                sums += [lj.sum(), lj[~ef].sum(), lj[~ep].sum()]
                cnt += [lj.size, (~ef).sum(), (~ep).sum()]
    s = json.load(open(RESULTS_DIR / rid / "summary.json"))
    r = sums / cnt
    print(json.dumps({"id": rid, "reported": s.get("final", {}).get("val_loss"), "all": r[0], "clean_exact": r[1], "clean_prefix": r[2], "dup_exact": (sums[0]-sums[1])/(cnt[0]-cnt[1])}), flush=True)
    del model; torch.cuda.empty_cache()
