"""Extra fusion analyses on the confirmatory seeds (exploratory, not pre-registered):
missing-rate sweep, leave-one-modality-out, fusion without face, voice degradation, and per-age failure rates.
Usage: python scripts/fusion_extra.py --seeds 10 ... 19"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import eer_tar

ap = argparse.ArgumentParser()
ap.add_argument("--proj", default=".cache/proj"); ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10, 20)))
ap.add_argument("--index", default="data_index/file_index.csv"); ap.add_argument("--out", default="results/fusion_extra.json")
a = ap.parse_args()
MODS = ["face", "periocular", "ear", "opisthenar", "plam_touchless", "voice"]
K = 3

def attempts(E, S):
    return {s: [r if k < len(r) else None for k, r in [(k, E[S == s]) for k in range(K)] for r in [r[k] if k < len(r) else None]] for s in np.unique(S)}

def att(E, S):
    out = {}
    for s in np.unique(S):
        rows = E[S == s]; out[s] = [rows[k] if k < len(rows) else None for k in range(K)]
    return out

def table(A, subs):
    items = [(s, k) for s in subs for k in range(K)]
    iu = np.triu_indices(len(items), k=1)
    lab = np.array([items[i][0] == items[j][0] for i, j in zip(*iu)])
    owner = np.array([items[i][0] for i in iu[0]])
    sc = np.full((len(lab), len(A)), np.nan, dtype=np.float32)
    for m, Am in enumerate(A):
        dim = next(v for vs in Am.values() for v in vs if v is not None).shape
        X = np.stack([Am[s][k] if s in Am and Am[s][k] is not None else np.full(dim, np.nan) for s, k in items])
        sc[:, m] = (X @ X.T)[iu]
    return sc, lab, owner

def fuse(z, w, mode):
    av = ~np.isnan(z); zz = np.where(av, z, 0.0)
    if mode == "mean": return np.where(av.any(1), zz.sum(1) / np.maximum(av.sum(1), 1), np.nan)
    if mode == "lr": return np.where(av.any(1), (zz * w).sum(1) / np.maximum((av * w).sum(1), 1e-9), np.nan)
    return (zz * w).sum(1)

def eer(score, lab):
    ok = ~np.isnan(score); return eer_tar(score[ok & lab], score[ok & ~lab])["EER"]

def drop(A, p, rng):
    return {s: [v if (v is not None and rng.random() >= p) else None for v in vs] for s, vs in A.items()}

idx = pd.read_csv(a.index, dtype={"subject": str})
age = idx.drop_duplicates("subject").set_index("subject").relpath.str.split("/").str[-1].str.split("_").str[2].astype(int)
res = {"missing_curve": [], "loo": [], "noface": [], "voice_deg": [], "age_frr": []}
for seed in a.seeds:
    d = os.path.join(a.proj, f"seed{seed}")
    Z = {m: np.load(os.path.join(d, f"{m}.npz"), allow_pickle=True) for m in MODS}
    vs = sorted(set.intersection(*[set(Z[m]["val_subject"].astype(str)) for m in MODS]))
    ts = sorted(set.union(*[set(Z[m]["test_subject"].astype(str)) for m in MODS]))
    Av = {m: att(Z[m]["val"], Z[m]["val_subject"].astype(str)) for m in MODS}
    At = {m: att(Z[m]["test"], Z[m]["test_subject"].astype(str)) for m in MODS}
    def fit(mods):
        sv, lv, _ = table([Av[m] for m in mods], vs)
        imp = np.where(lv[:, None], np.nan, sv); mu, sd = np.nanmean(imp, 0), np.nanstd(imp, 0)
        zv = (sv - mu) / sd; ok = ~np.isnan(zv).any(1)
        w = np.clip(LogisticRegression(class_weight="balanced", max_iter=1000).fit(zv[ok], lv[ok]).coef_[0], 0, None)
        return mu, sd, w
    def test(mods, A, mu, sd, w):
        st, lt, own = table([A[m] for m in mods], ts); zt = (st - mu) / sd
        return zt, lt, own
    mu, sd, w = fit(MODS)
    # missing-rate sweep
    for p in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        rng = np.random.default_rng(2000 + seed)
        A = {m: drop(At[m], p, rng) for m in MODS}
        zt, lt, _ = test(MODS, A, mu, sd, w)
        for mode in ["mean", "lr", "lr_zero"]:
            res["missing_curve"].append(dict(seed=seed, p=p, method=mode, EER=100 * eer(fuse(zt, w, mode), lt)))
    # leave one modality out (clean and 30% missing), lr fusion
    for left in [None] + MODS:
        mods = [m for m in MODS if m != left]; mu2, sd2, w2 = fit(mods)
        zt, lt, _ = test(mods, At, mu2, sd2, w2)
        rng = np.random.default_rng(1000 + seed); A = {m: drop(At[m], 0.3, rng) for m in mods}
        zm, lm, _ = test(mods, A, mu2, sd2, w2)
        res["loo"].append(dict(seed=seed, left_out=left or "none", clean=100 * eer(fuse(zt, w2, "lr"), lt), missing=100 * eer(fuse(zm, w2, "lr"), lm)))
    # fusion without face: best single modality vs fused
    nf = [m for m in MODS if m != "face"]; mu3, sd3, w3 = fit(nf)
    zt, lt, own = test(nf, At, mu3, sd3, w3)
    single = {m: 100 * eer(zt[:, i], lt) for i, m in enumerate(nf)}
    res["noface"].append(dict(seed=seed, fused=100 * eer(fuse(zt, w3, "lr"), lt), **single))
    # per-age false rejections of the no-face fusion at its EER threshold
    s = fuse(zt, w3, "lr"); gen, imp = s[lt], s[~lt]
    thr = np.quantile(imp, 1 - eer(s, lt) / 100)
    for sub, g in zip(own[lt], gen):
        res["age_frr"].append(dict(seed=seed, subject_age=int(age[sub]), rejected=bool(g < thr)))
    # voice degraded in every attempt
    for k in ["noise5", "telephone"]:
        A = dict(At); A["voice"] = att(Z["voice"]["test_" + k], Z["voice"]["test_subject"].astype(str))
        zt, lt, _ = test(MODS, A, mu, sd, w)
        res["voice_deg"].append(dict(seed=seed, cond=k, voice=100 * eer(zt[:, MODS.index("voice")], lt), fused=100 * eer(fuse(zt, w, "lr"), lt)))
json.dump(res, open(a.out, "w"), indent=1)
mc = pd.DataFrame(res["missing_curve"]).groupby(["p", "method"]).EER.mean().unstack().round(2); print(mc)
lo = pd.DataFrame(res["loo"]).groupby("left_out")[["clean", "missing"]].mean().round(2); print(lo)
print(pd.DataFrame(res["noface"]).mean().round(2))
af = pd.DataFrame(res["age_frr"]); af["band"] = pd.cut(af.subject_age, [0, 39, 59, 120], labels=["<40", "40-59", "60+"])
print(af.groupby("band").rejected.agg(["mean", "size"]).round(3))
print(pd.DataFrame(res["voice_deg"]).groupby("cond")[["voice", "fused"]].mean().round(2))
