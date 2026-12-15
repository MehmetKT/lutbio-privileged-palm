"""Contactless palmprint heads with and without privileged contact-palm distillation.

Methods (all deploy on contactless images only):
  frozen   : DINOv2 embedding, no training
  B0       : head trained on contactless images (CosFace)
  pooled   : one head trained on contact + contactless images (contact used as extra data)
  KD_feat  : B0 + feature distillation from a frozen contact teacher
  KD_rel   : B0 + relational distillation from the teacher
  KD_both  : B0 + both distillation terms
The teacher is a head trained on contact images only (same recipe), then frozen.
Usage: python scripts/train_palm_kd.py --views .cache/views --seeds 0 1 2 3 4
"""
import argparse, copy, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.heads import Head, CosFace, feat_kd, rel_kd
from src.metrics import eer_tar, pair_scores

ap = argparse.ArgumentParser()
ap.add_argument("--views", default=".cache/views"); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
ap.add_argument("--n_train", type=int, default=200); ap.add_argument("--n_val", type=int, default=50)
ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=1e-4)
ap.add_argument("--lam_feat", type=float, default=1.0); ap.add_argument("--lam_rel", type=float, default=1.0)
ap.add_argument("--methods", nargs="+", default=["frozen", "B0", "pooled", "KD_feat", "KD_rel", "KD_both"])
ap.add_argument("--out", default="results/palm_kd.json")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"

def load(m):
    z = np.load(os.path.join(a.views, f"{m}.npz"), allow_pickle=True)
    return z["emb"], z["subject"].astype(str)
Ec, Sc = load("palm_touch"); El, Sl = load("plam_touchless")
subs = np.array(sorted(set(Sc) | set(Sl)))

def split_for(seed):
    perm = np.random.default_rng(seed).permutation(subs)
    return set(perm[:a.n_train]), set(perm[a.n_train:a.n_train + a.n_val]), set(perm[a.n_train + a.n_val:])

def flat_train(E, S, keep, lab):
    i = np.where(np.isin(S, list(keep)))[0]
    X = E[i].reshape(-1, E.shape[-1]); y = np.repeat([lab[s] for s in S[i]], E.shape[1])
    return torch.tensor(X, device=dev), torch.tensor(y, device=dev)

@torch.no_grad()
def embed(head, E, idx):
    x = torch.tensor(E[idx, 0], device=dev)  # clean view only at evaluation
    return x.cpu().numpy() if head is None else head.eval()(x).cpu().numpy()

def verify(Eg, sg, Ep, sp, same):
    gen, imp, *_ = pair_scores(Eg, sg, Ep, sp, same)
    return eer_tar(gen, imp)

def train(seed, X, y, n_cls, val_fn, kd=None):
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
            if kd is not None:
                zt = kd["teacher_targets"](y[j])
                if kd["feat"]: loss = loss + a.lam_feat * feat_kd(z, zt)
                if kd["rel"]: loss = loss + a.lam_rel * rel_kd(z, zt)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        if (ep + 1) % 5 == 0:
            v = val_fn(head)
            if v < best: best, best_state = v, copy.deepcopy(head.state_dict())
    head.load_state_dict(best_state)
    return head.eval(), best

all_res = {}
t0 = time.time()
for seed in a.seeds:
    tr, va, te = split_for(seed)
    lab = {s: k for k, s in enumerate(sorted(tr))}
    Xl, yl = flat_train(El, Sl, tr, lab); Xc, yc = flat_train(Ec, Sc, tr, lab)
    iv_l, it_l = [np.where(np.isin(Sl, list(s)))[0] for s in (va, te)]
    iv_c, it_c = [np.where(np.isin(Sc, list(s)))[0] for s in (va, te)]
    val_l = lambda h: verify(embed(h, El, iv_l), Sl[iv_l], embed(h, El, iv_l), Sl[iv_l], True)["EER"]
    val_c = lambda h: verify(embed(h, Ec, iv_c), Sc[iv_c], embed(h, Ec, iv_c), Sc[iv_c], True)["EER"]
    res = {}

    def report(name, h_probe, h_gallery_contact):
        r = {"contactless": verify(embed(h_probe, El, it_l), Sl[it_l], embed(h_probe, El, it_l), Sl[it_l], True)}
        r["cross_contact_gallery"] = verify(embed(h_gallery_contact, Ec, it_c), Sc[it_c], embed(h_probe, El, it_l), Sl[it_l], False)
        res[name] = r

    teacher, _ = train(seed, Xc, yc, len(lab), val_c)
    res["teacher_contact"] = {"contact": verify(embed(teacher, Ec, it_c), Sc[it_c], embed(teacher, Ec, it_c), Sc[it_c], True)}
    with torch.no_grad():
        Tz = teacher(Xc)  # teacher embeddings of every contact training view
    by_cls = [torch.where(yc == k)[0] for k in range(len(lab))]
    def teacher_targets(yb):
        # one random contact view of the same subject per contactless sample
        pick = torch.stack([by_cls[k][torch.randint(len(by_cls[k]), (1,))].squeeze() for k in yb.tolist()])
        return Tz[pick]

    for mth in a.methods:
        if mth == "frozen":
            report("frozen", None, None)
        elif mth == "B0":
            h, _ = train(seed, Xl, yl, len(lab), val_l); report("B0", h, h)
        elif mth == "pooled":
            h, _ = train(seed, torch.cat([Xl, Xc]), torch.cat([yl, yc]), len(lab), val_l); report("pooled", h, h)
        else:
            kd = {"teacher_targets": teacher_targets, "feat": mth in ("KD_feat", "KD_both"), "rel": mth in ("KD_rel", "KD_both")}
            h, _ = train(seed, Xl, yl, len(lab), val_l, kd); report(mth, h, teacher)
    all_res[seed] = res
    print(f"seed {seed} done ({time.time()-t0:.0f}s): " + ", ".join(f"{k} {100*v['contactless']['EER']:.1f}" for k, v in res.items() if "contactless" in v), flush=True)

os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump({"args": vars(a), "results": all_res}, open(a.out, "w"), indent=2)
