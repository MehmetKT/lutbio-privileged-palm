"""Train one CosFace head per modality on frozen-encoder views and save projected embeddings.

For each split seed and modality: head trained on the train subjects (all views), epoch chosen on the
modality's own validation EER; clean views of val and test subjects are projected and saved to
.cache/proj/seed<k>/<modality>.npz together with degraded versions when they exist.
The contactless palm head is trained with contact images pooled in (deployment still sees contactless only).
Usage: python scripts/train_unimodal.py --seeds 10 11 ... --modalities face periocular ear opisthenar plam_touchless voice
"""
import argparse, copy, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.heads import Head, CosFace
from src.metrics import eer_tar, pair_scores

ap = argparse.ArgumentParser()
ap.add_argument("--views", default=".cache/views"); ap.add_argument("--out", default=".cache/proj")
ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10, 20)))
ap.add_argument("--modalities", nargs="+", default=["face", "periocular", "ear", "opisthenar", "plam_touchless"])
ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=1e-4)
ap.add_argument("--results", default="results/unimodal.json")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"

def load(m):
    z = np.load(os.path.join(a.views, f"{m}.npz"), allow_pickle=True)
    return z["emb"], z["subject"].astype(str)
D = {m: load(m) for m in a.modalities}
if "plam_touchless" in a.modalities:
    D["palm_touch"] = load("palm_touch")
deg = {}
p = os.path.join(a.views, "plam_touchless_degraded.npz")
if os.path.exists(p):
    z = np.load(p, allow_pickle=True); deg["plam_touchless"] = {k: z[k] for k in ["blur", "lowres", "dark"]}
p = os.path.join(a.views, "voice_degraded.npz")
if os.path.exists(p):
    z = np.load(p, allow_pickle=True); deg["voice"] = {k: z[k] for k in z.files if k not in ("subject", "relpath")}
subs = np.array(sorted(set.union(*[set(S) for _, S in D.values()])))

def flat(E, S, keep, lab):
    i = np.where(np.isin(S, list(keep)))[0]
    return (torch.tensor(E[i].reshape(-1, E.shape[-1]), device=dev),
            torch.tensor(np.repeat([lab[s] for s in S[i]], E.shape[1]), device=dev))

@torch.no_grad()
def proj(h, X):
    return h.eval()(torch.tensor(X, device=dev)).cpu().numpy()

def eer(E, S):
    gen, imp, *_ = pair_scores(E, S, E, S, True); return eer_tar(gen, imp)

def train(seed, X, y, n_cls, d_in, val_fn):
    torch.manual_seed(seed)
    head, loss_fn = Head(d_in=d_in).to(dev), CosFace(256, n_cls).to(dev)
    opt = torch.optim.AdamW(list(head.parameters()) + list(loss_fn.parameters()), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    best, state, g = 1e9, None, torch.Generator(device="cpu").manual_seed(seed)
    for ep in range(a.epochs):
        head.train(); loss_fn.train()
        perm = torch.randperm(len(X), generator=g).to(dev)
        for b in range(0, len(X), a.bs):
            j = perm[b:b + a.bs]
            if len(j) < 2: continue
            loss = loss_fn(head(X[j]), y[j]); opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        if (ep + 1) % 5 == 0:
            v = val_fn(head)
            if v < best: best, state = v, copy.deepcopy(head.state_dict())
    head.load_state_dict(state)
    return head.eval()

res = json.load(open(a.results)) if os.path.exists(a.results) else {}
t0 = time.time()
for seed in a.seeds:
    perm = np.random.default_rng(seed).permutation(subs)
    tr, va, te = set(perm[:200]), set(perm[200:250]), set(perm[250:])
    lab = {s: k for k, s in enumerate(sorted(tr))}
    od = os.path.join(a.out, f"seed{seed}"); os.makedirs(od, exist_ok=True)
    for m in a.modalities:
        E, S = D[m]
        X, y = flat(E, S, tr, lab)
        if m == "plam_touchless":
            Xc, yc = flat(*D["palm_touch"], tr, lab); X, y = torch.cat([X, Xc]), torch.cat([y, yc])
        iv, it = [np.where(np.isin(S, list(s)))[0] for s in (va, te)]
        h = train(seed, X, y, len(lab), E.shape[-1], lambda h: eer(proj(h, E[iv, 0]), S[iv])["EER"])
        save = dict(val=proj(h, E[iv, 0]), val_subject=S[iv], test=proj(h, E[it, 0]), test_subject=S[it], test_idx=it, val_idx=iv)
        for k, Edg in deg.get(m, {}).items():
            save["test_" + k] = proj(h, Edg[it]); save["val_" + k] = proj(h, Edg[iv])
        np.savez(os.path.join(od, f"{m}.npz"), **save)
        r = eer(save["test"], S[it]); res.setdefault(str(seed), {})[m] = r
        print(f"seed {seed} {m:15s} test EER {100*r['EER']:.2f}% ({time.time()-t0:.0f}s)", flush=True)
    json.dump(res, open(a.results, "w"), indent=1)
