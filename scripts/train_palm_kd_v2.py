"""Pre-registered experiment: privileged contact-palm distillation vs contactless-only training.

Fixed before running (see README, "Statistical protocol"):
  primary   : KD vs B0, contactless EER, per condition; paired Wilcoxon signed-rank over split seeds;
              Holm correction over all conditions (4 training sizes x 4 test conditions)
  secondary : KD vs pooled, same test
  KD        : feature + relational distillation, one weight lambda chosen on validation EER (clean)
              from {0.1, 0.3, 1.0}; validation and test subjects are fixed per seed and never trained on
  conditions: n_train in {25, 50, 100, 200} train subjects (nested subsets of the same 200-subject pool);
              test images clean, blurred, low-resolution, dark+noisy (degradations never seen in training)
Usage: python scripts/train_palm_kd_v2.py --seeds 0 1 2 3 4 5 6 7 8 9
"""
import argparse, copy, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.heads import Head, CosFace, feat_kd, rel_kd
from src.metrics import eer_tar, pair_scores

ap = argparse.ArgumentParser()
ap.add_argument("--views", default=".cache/views"); ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
ap.add_argument("--train_sizes", type=int, nargs="+", default=[25, 50, 100, 200])
ap.add_argument("--lams", type=float, nargs="+", default=[0.1, 0.3, 1.0])
ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=1e-4)
ap.add_argument("--out", default="results/palm_kd_v2.json")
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
    i = i[np.argsort([lab[s] for s in S[i]], kind="stable")]  # rows grouped by class
    X = E[i].reshape(-1, E.shape[-1]); y = np.repeat([lab[s] for s in S[i]], E.shape[1])
    return torch.tensor(X, device=dev), torch.tensor(y, device=dev)

@torch.no_grad()
def proj(head, X):
    x = torch.tensor(X, device=dev)
    return x.cpu().numpy() if head is None else head.eval()(x).cpu().numpy()

def verify(Eg, sg, Ep, sp, same):
    gen, imp, *_ = pair_scores(Eg, sg, Ep, sp, same)
    return eer_tar(gen, imp)

def train(seed, X, y, n_cls, val_fn, teacher_targets=None, lam=0.0):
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
            z = head(X[j]); loss = loss_fn(z, y[j])
            if teacher_targets is not None:
                zt = teacher_targets(y[j]); loss = loss + lam * (feat_kd(z, zt) + rel_kd(z, zt))
            opt.zero_grad(); loss.backward(); opt.step()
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
    pool, va, te = list(perm[:200]), set(perm[200:250]), set(perm[250:])
    iv_l, it_l = [np.where(np.isin(Sl, list(s)))[0] for s in (va, te)]
    iv_c, it_c = [np.where(np.isin(Sc, list(s)))[0] for s in (va, te)]
    val_l = lambda h: verify(proj(h, El[iv_l, 0]), Sl[iv_l], proj(h, El[iv_l, 0]), Sl[iv_l], True)["EER"]
    val_c = lambda h: verify(proj(h, Ec[iv_c, 0]), Sc[iv_c], proj(h, Ec[iv_c, 0]), Sc[iv_c], True)["EER"]
    for n in a.train_sizes:
        tr = set(pool[:n]); lab = {s: k for k, s in enumerate(sorted(tr))}
        Xl, yl = flat_train(El, Sl, tr, lab); Xc, yc = flat_train(Ec, Sc, tr, lab)
        teacher, _ = train(seed, Xc, yc, len(lab), val_c)
        with torch.no_grad():
            Tz = teacher(Xc)
        cnt = torch.bincount(yc, minlength=len(lab)); start = torch.cumsum(cnt, 0) - cnt
        def teacher_targets(yb):  # one random contact view of the same subject per contactless sample
            return Tz[start[yb] + (torch.rand(len(yb), device=dev) * cnt[yb]).long()]

        def evaluate(name, h, h_gal, extra=None):
            r = dict(seed=seed, n_train=n, method=name)
            r["clean"] = verify(proj(h, El[it_l, 0]), Sl[it_l], proj(h, El[it_l, 0]), Sl[it_l], True)
            for k, E in Ed.items():
                r[k] = verify(proj(h, E[it_l]), Sl[it_l], proj(h, E[it_l]), Sl[it_l], True)
            r["cross"] = verify(proj(h_gal, Ec[it_c, 0]), Sc[it_c], proj(h, El[it_l, 0]), Sl[it_l], False)
            if extra: r.update(extra)
            out["results"].append(r)

        b0, _ = train(seed, Xl, yl, len(lab), val_l); evaluate("B0", b0, b0)
        pl, _ = train(seed, torch.cat([Xl, Xc]), torch.cat([yl, yc]), len(lab), val_l); evaluate("pooled", pl, pl)
        cands = [(lam,) + train(seed, Xl, yl, len(lab), val_l, teacher_targets, lam) for lam in a.lams]
        lam, kd, vbest = min(cands, key=lambda c: c[2])
        evaluate("KD", kd, teacher, {"lambda": lam, "val_EER": vbest})
        print(f"seed {seed} n={n} ({time.time()-t0:.0f}s) clean EER B0 {100*out['results'][-3]['clean']['EER']:.2f} "
              f"pooled {100*out['results'][-2]['clean']['EER']:.2f} KD {100*out['results'][-1]['clean']['EER']:.2f} (lam {lam})", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
