"""Paired cross-sensor alignment for contact-enrolled / contactless-verified palmprint.

align(lambda): one shared head trained with CosFace on contact and contactless images (paired sampling:
each contactless training view is batched with a random contact view of the same subject) plus a
cross-sensor supervised contrastive term weighted by lambda. lambda = 0 is the pooled baseline with the
same sampling, so the comparison isolates the alignment loss.
Model selection (epoch, and lambda for align) uses validation cross-sensor EER only.
Usage: python scripts/train_align.py --seeds 0 1 2 3 4 5 6 7 8 9 --out results/align_explore.json
"""
import argparse, copy, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.heads import Head, CosFace, cross_supcon
from src.metrics import eer_tar, pair_scores

ap = argparse.ArgumentParser()
ap.add_argument("--views", default=".cache/views"); ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
ap.add_argument("--n_train", type=int, default=200)
ap.add_argument("--lams", type=float, nargs="+", default=[0.1, 0.3, 1.0]); ap.add_argument("--tau", type=float, default=0.1)
ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--align_epochs", type=int, default=120); ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=1e-4)
ap.add_argument("--out", default="results/align_explore.json")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"

def load(m):
    z = np.load(os.path.join(a.views, f"{m}.npz"), allow_pickle=True)
    return z["emb"], z["subject"].astype(str), z["relpath"]
Ec, Sc, _ = load("palm_touch"); El, Sl, Rl = load("plam_touchless")
zd = np.load(os.path.join(a.views, "plam_touchless_degraded.npz"), allow_pickle=True)
assert (zd["relpath"] == Rl).all()
Ed = {k: zd[k] for k in ["blur", "lowres", "dark"]}
subs = np.array(sorted(set(Sc) | set(Sl)))

def flat_train(E, S, keep, lab):
    i = np.where(np.isin(S, list(keep)))[0]
    i = i[np.argsort([lab[s] for s in S[i]], kind="stable")]
    X = E[i].reshape(-1, E.shape[-1]); y = np.repeat([lab[s] for s in S[i]], E.shape[1])
    return torch.tensor(X, device=dev), torch.tensor(y, device=dev)

@torch.no_grad()
def proj(h, X):
    return h.eval()(torch.tensor(X, device=dev)).cpu().numpy()

def verify(Eg, sg, Ep, sp, same):
    gen, imp, *_ = pair_scores(Eg, sg, Ep, sp, same)
    return eer_tar(gen, imp)

def train(seed, Xl, yl, Xc, yc, n_cls, lam, val_fn, epochs=None):
    epochs = epochs or a.align_epochs
    torch.manual_seed(seed)
    head, loss_fn = Head().to(dev), CosFace(256, n_cls).to(dev)
    opt = torch.optim.AdamW(list(head.parameters()) + list(loss_fn.parameters()), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    cnt = torch.bincount(yc, minlength=n_cls); start = torch.cumsum(cnt, 0) - cnt
    best, best_state, g = 1e9, None, torch.Generator(device="cpu").manual_seed(seed)
    for ep in range(epochs):
        head.train(); loss_fn.train()
        perm = torch.randperm(len(Xl), generator=g).to(dev)
        for b in range(0, len(Xl), a.bs):
            j = perm[b:b + a.bs]
            if len(j) < 2: continue
            yb = yl[j]; jc = start[yb] + (torch.rand(len(j), device=dev) * cnt[yb]).long()
            zl, zc = head(Xl[j]), head(Xc[jc])
            loss = 0.5 * (loss_fn(zl, yb) + loss_fn(zc, yb))
            if lam > 0: loss = loss + lam * cross_supcon(zl, yb, zc, yb, a.tau)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        if (ep + 1) % 5 == 0:
            v = val_fn(head)
            if v < best: best, best_state = v, copy.deepcopy(head.state_dict())
    head.load_state_dict(best_state)
    return head.eval(), best


def train_pooled_random(seed, X, y, n_cls, val_fn):
    torch.manual_seed(seed)
    head, loss_fn = Head().to(dev), CosFace(256, n_cls).to(dev)
    opt = torch.optim.AdamW(list(head.parameters()) + list(loss_fn.parameters()), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    best, best_state, g = 1e9, None, torch.Generator(device="cpu").manual_seed(seed)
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
            if v < best: best, best_state = v, copy.deepcopy(head.state_dict())
    head.load_state_dict(best_state)
    return head.eval(), best

out = {"args": vars(a), "results": []}
t0 = time.time()
for seed in a.seeds:
    perm = np.random.default_rng(seed).permutation(subs)
    tr, va, te = set(perm[:a.n_train]), set(perm[200:250]), set(perm[250:])
    lab = {s: k for k, s in enumerate(sorted(tr))}
    Xl, yl = flat_train(El, Sl, tr, lab); Xc, yc = flat_train(Ec, Sc, tr, lab)
    iv_l, it_l = [np.where(np.isin(Sl, list(s)))[0] for s in (va, te)]
    iv_c, it_c = [np.where(np.isin(Sc, list(s)))[0] for s in (va, te)]
    val_cross = lambda h: verify(proj(h, Ec[iv_c, 0]), Sc[iv_c], proj(h, El[iv_l, 0]), Sl[iv_l], False)["EER"]

    def evaluate(name, h, extra):
        r = dict(seed=seed, n_train=a.n_train, method=name, **extra)
        r["cross"] = verify(proj(h, Ec[it_c, 0]), Sc[it_c], proj(h, El[it_l, 0]), Sl[it_l], False)
        r["clean"] = verify(proj(h, El[it_l, 0]), Sl[it_l], proj(h, El[it_l, 0]), Sl[it_l], True)
        r["contact"] = verify(proj(h, Ec[it_c, 0]), Sc[it_c], proj(h, Ec[it_c, 0]), Sc[it_c], True)
        for k, E in Ed.items():
            r[k] = verify(proj(h, E[it_l]), Sl[it_l], proj(h, E[it_l]), Sl[it_l], True)
            r["cross_" + k] = verify(proj(h, Ec[it_c, 0]), Sc[it_c], proj(h, E[it_l]), Sl[it_l], False)
        out["results"].append(r)

    hr, vr = train_pooled_random(seed, torch.cat([Xl, Xc]), torch.cat([yl, yc]), len(lab), val_cross); evaluate("pooled", hr, {"val_cross": vr})
    h0, v0 = train(seed, Xl, yl, Xc, yc, len(lab), 0.0, val_cross); evaluate("pooled_paired", h0, {"val_cross": v0})
    cands = [(lam,) + train(seed, Xl, yl, Xc, yc, len(lab), lam, val_cross) for lam in a.lams]
    lam, h, v = min(cands, key=lambda c: c[2]); evaluate("align", h, {"lambda": lam, "val_cross": v})
    r0, r1 = out["results"][-3], out["results"][-1]
    print(f"seed {seed} ({time.time()-t0:.0f}s) cross EER pooled {100*r0['cross']['EER']:.2f} align {100*r1['cross']['EER']:.2f} "
          f"(lam {lam}) | contactless pooled {100*r0['clean']['EER']:.2f} align {100*r1['clean']['EER']:.2f}", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
