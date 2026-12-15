"""Verification metrics: EER, TAR@FAR, subject-level bootstrap."""
import numpy as np
from sklearn.metrics import roc_curve


def eer_tar(genuine, impostor, fars=(1e-2, 1e-3)):
    y = np.r_[np.ones(len(genuine)), np.zeros(len(impostor))]
    s = np.r_[genuine, impostor]
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    out = {"EER": float((fpr[i] + fnr[i]) / 2)}
    for f in fars:
        out[f"TAR@FAR={f:g}"] = float(np.interp(f, fpr, tpr))
    return out


def pair_scores(Eg, sg, Ep, sp, same_set):
    """Cosine scores between gallery (Eg, subjects sg) and probe (Ep, sp).
    same_set=True: Eg is Ep, use each unordered pair once, skip self-pairs."""
    S = Eg @ Ep.T
    G = sg[:, None] == sp[None, :]
    if same_set:
        iu = np.triu_indices(len(sg), k=1)
        return S[iu][G[iu]], S[iu][~G[iu]], sg[iu[0]], sp[iu[1]], G[iu]
    gi, pj = np.meshgrid(np.arange(len(sg)), np.arange(len(sp)), indexing="ij")
    return S[G], S[~G], sg[gi.ravel()], sp[pj.ravel()], G.ravel()


def bootstrap_eer(Eg, sg, Ep, sp, same_set, n_boot=1000, seed=0):
    """95% CI of EER by resampling subjects with replacement.
    A subject drawn twice gives two copies; pairs between different copies of the same subject are
    neither genuine nor impostor and are left out (genuine = same copy, impostor = different subjects)."""
    rng = np.random.default_rng(seed)
    subs = np.unique(sg)
    S = Eg @ Ep.T
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(subs, len(subs), replace=True)
        gi, gc, gs, pi, pc, ps = [], [], [], [], [], []
        for k, s in enumerate(pick):
            a = np.where(sg == s)[0]; b = np.where(sp == s)[0]
            gi += list(a); gc += [k] * len(a); gs += [s] * len(a)
            pi += list(b); pc += [k] * len(b); ps += [s] * len(b)
        gi, gc, gs, pi, pc, ps = map(np.array, (gi, gc, gs, pi, pc, ps))
        Sb = S[np.ix_(gi, pi)]
        same_copy = gc[:, None] == pc[None, :]
        diff_subj = gs[:, None] != ps[None, :]
        keep = same_copy | diff_subj
        if same_set:
            iu = np.triu_indices(len(gi), k=1)
            keep_u = keep[iu] & (gi[iu[0]] != pi[iu[1]])
            sc, g = Sb[iu][keep_u], same_copy[iu][keep_u]
        else:
            sc, g = Sb[keep], same_copy[keep]
        vals.append(eer_tar(sc[g], sc[~g], fars=())["EER"])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
