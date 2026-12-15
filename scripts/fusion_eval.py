"""Score-level fusion of contactless modalities with missing-modality handling.

Attempt: one sample of every modality from one subject (attempt k uses each modality's k-th sample).
Every pair of attempts among the test subjects is scored: genuine = same subject, impostor = different.
Per-modality scores are cosine similarities of the projected embeddings, z-normalised with the mean and
sd of that modality's validation impostor scores.
Methods (fixed in the README before the run on seeds 10-19):
  best_single : the modality with the lowest validation EER
  mean        : mean z-score over the modalities present in both attempts
  lr          : logistic-regression weights fitted on validation attempt pairs (weights clipped at 0);
                score = weighted mean over present modalities (renormalised)
  lr_zero     : same weights, missing modality scored as z = 0 (impostor mean), no renormalisation
Scenarios: clean; random missing (each modality of each attempt absent with prob. 0.3);
           degraded contactless palm (blur / lowres / dark) in every attempt.
Usage: python scripts/fusion_eval.py --seeds 10 ... --modalities face periocular ear opisthenar plam_touchless voice
"""
import argparse, json, os, sys, time
import numpy as np
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import eer_tar

ap = argparse.ArgumentParser()
ap.add_argument("--proj", default=".cache/proj"); ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10, 20)))
ap.add_argument("--modalities", nargs="+", default=["face", "periocular", "ear", "opisthenar", "plam_touchless", "voice"])
ap.add_argument("--attempts", type=int, default=3); ap.add_argument("--p_missing", type=float, default=0.3)
ap.add_argument("--out", default="results/fusion.json")
a = ap.parse_args()

def attempts(E, S, K):
    """dict subject -> list of K embeddings (None where the subject has no k-th sample)"""
    out = {}
    for s in np.unique(S):
        rows = E[S == s]
        out[s] = [rows[k] if k < len(rows) else None for k in range(K)]
    return out

def pair_table(A, subs, K):
    """scores[n_pairs, M] (nan = missing), labels[n_pairs]; attempts of all subjects, all unordered pairs"""
    items = [(s, k) for s in subs for k in range(K)]
    M = len(A); n = len(items)
    iu = np.triu_indices(n, k=1)
    lab = np.array([items[i][0] == items[j][0] for i, j in zip(*iu)])
    sc = np.full((len(lab), M), np.nan, dtype=np.float32)
    for m, Am in enumerate(A):
        X = np.stack([Am[s][k] if Am.get(s) and Am[s][k] is not None else np.full(next(v for v in Am.values() for v in v if v is not None).shape, np.nan) for s, k in items])
        S = X @ X.T
        sc[:, m] = S[iu]
    return sc, lab

def present_mask(n_items, M, p, rng):
    return rng.random((n_items, M)) >= p

def fuse(z, w, mode):
    avail = ~np.isnan(z)
    if mode == "mean":
        return np.nanmean(z, 1)
    zz = np.where(avail, z, 0.0)
    if mode == "lr":
        return (zz * w).sum(1) / np.maximum((avail * w).sum(1), 1e-9)
    if mode == "lr_zero":
        return (zz * w).sum(1)

def metrics(score, lab):
    ok = ~np.isnan(score)
    return eer_tar(score[ok & lab], score[ok & ~lab])

res = {}
t0 = time.time()
for seed in a.seeds:
    d = os.path.join(a.proj, f"seed{seed}")
    Z = {m: np.load(os.path.join(d, f"{m}.npz"), allow_pickle=True) for m in a.modalities}
    val_subs = sorted(set.intersection(*[set(Z[m]["val_subject"].astype(str)) for m in a.modalities]))
    te_subs = sorted(set.union(*[set(Z[m]["test_subject"].astype(str)) for m in a.modalities]))
    K = a.attempts
    Av = [attempts(Z[m]["val"], Z[m]["val_subject"].astype(str), K) for m in a.modalities]
    sv, lv = pair_table(Av, val_subs, K)
    mu = np.nanmean(np.where(lv[:, None], np.nan, sv), 0); sd = np.nanstd(np.where(lv[:, None], np.nan, sv), 0)
    zv = (sv - mu) / sd
    val_eer = [metrics(zv[:, m], lv)["EER"] for m in range(len(a.modalities))]
    best = int(np.argmin(val_eer))
    ok = ~np.isnan(zv).any(1)
    clf = LogisticRegression(class_weight="balanced", max_iter=1000).fit(zv[ok], lv[ok])
    w = np.clip(clf.coef_[0], 0, None)
    r = {"val_EER": dict(zip(a.modalities, val_eer)), "best_single": a.modalities[best], "weights": dict(zip(a.modalities, w.tolist()))}

    def run_scenario(A):
        st, lt = pair_table(A, te_subs, K)
        zt = (st - mu) / sd
        out = {m: metrics(zt[:, i], lt) for i, m in enumerate(a.modalities)}
        out["best_single"] = out[a.modalities[best]]
        for mode in ["mean", "lr", "lr_zero"]:
            out[mode] = metrics(fuse(zt, w, mode), lt)
        return out

    At = [attempts(Z[m]["test"], Z[m]["test_subject"].astype(str), K) for m in a.modalities]
    r["clean"] = run_scenario(At)
    # random missing modalities per attempt (fixed RNG per seed)
    rng = np.random.default_rng(1000 + seed)
    Am = []
    for m, A in zip(a.modalities, At):
        Am.append({s: [v if (v is not None and rng.random() >= a.p_missing) else None for v in vs] for s, vs in A.items()})
    r["missing"] = run_scenario(Am)
    # degraded contactless palm in every attempt
    if "plam_touchless" in a.modalities:
        i = a.modalities.index("plam_touchless")
        for k in ["blur", "lowres", "dark"]:
            Ad = list(At); Ad[i] = attempts(Z["plam_touchless"]["test_" + k], Z["plam_touchless"]["test_subject"].astype(str), K)
            r["palm_" + k] = run_scenario(Ad)
    res[str(seed)] = r
    c = r["clean"]
    print(f"seed {seed} ({time.time()-t0:.0f}s) best single {r['best_single']} {100*c['best_single']['EER']:.2f}% | "
          f"mean {100*c['mean']['EER']:.2f}% lr {100*c['lr']['EER']:.2f}% | missing: lr {100*r['missing']['lr']['EER']:.2f}% "
          f"lr_zero {100*r['missing']['lr_zero']['EER']:.2f}%", flush=True)
json.dump({"args": vars(a), "results": res}, open(a.out, "w"), indent=1)
