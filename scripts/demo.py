"""Text-only demo of the deployed system: no images or audio are shown.

    python scripts/demo.py [--seed 10] [--person 0]

Needs the cached test embeddings from scripts/train_unimodal.py (.cache/proj/seed<k>/,
made locally from LUTBIO; never shared). Person labels are anonymous (A = the claimed
identity, B = an impostor); no subject IDs or file names are printed.

Case 1, typical: all six contactless modalities, clean.
Case 2, degraded: dark contactless-palm photo, face and voice missing.
For each case it prints the per-modality z-normalised score and the fused decision
for a genuine attempt (A vs A) and an impostor attempt (B claims to be A).
Fusion here is the simple mean of z-scores over present modalities, thresholded at the
validation EER point.
"""
import argparse, pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODS = ["face", "periocular", "ear", "opisthenar", "plam_touchless", "voice"]
NAME = dict(face="face", periocular="periocular", ear="ear", opisthenar="back of hand",
            plam_touchless="contactless palm", voice="voice")
ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=10)
ap.add_argument("--person", type=int, default=0); a = ap.parse_args()
D = {m: np.load(ROOT / f".cache/proj/seed{a.seed}/{m}.npz") for m in MODS}

def attempts(subj):            # k-th sample of each subject = attempt k
    seen, k = {}, np.zeros(len(subj), int)
    for i, s in enumerate(subj): k[i] = seen.get(s, 0); seen[s] = k[i] + 1
    return k

def znorm(m, split):           # impostor mean / sd on the validation set
    E, s = D[m][split], D[m][split + "_subject"]; S = E @ E.T
    imp = S[np.triu_indices(len(s), 1)][(s[:, None] != s[None, :])[np.triu_indices(len(s), 1)]]
    return imp.mean(), imp.std()
Z = {m: znorm(m, "val") for m in MODS}

# validation threshold for the fused mean score (attempt 0 vs attempt 1, all modalities)
def fused_scores(split, key=lambda m: None):
    subj = D["face"][split + "_subject"]; k = attempts(subj); people = sorted(set(subj))
    G, I = [], []
    for p in people:
        for q in people:
            z = []
            for m in MODS:
                E = D[m][split if key(m) is None else key(m)]
                s_m, k_m = D[m][split + "_subject"], attempts(D[m][split + "_subject"])
                e0, e1 = E[(s_m == p) & (k_m == 0)], E[(s_m == q) & (k_m == 1)]
                if len(e0) and len(e1): z.append((float(e0[0] @ e1[0]) - Z[m][0]) / Z[m][1])
            (G if p == q else I).append(np.mean(z))
    return np.array(G), np.array(I)
g, i = fused_scores("val")
ts = np.sort(np.concatenate([g, i])); far = [(i >= t).mean() for t in ts]; frr = [(g < t).mean() for t in ts]
thr = ts[int(np.argmin(np.abs(np.array(far) - np.array(frr))))]

subj = D["face"]["test_subject"]; people = sorted(set(subj))
A, B = people[a.person % len(people)], people[(a.person + 1) % len(people)]
def score(m, enrol, probe, view="test"):
    s_m = D[m]["test_subject"]; k_m = attempts(s_m)
    e0 = D[m]["test"][(s_m == enrol) & (k_m == 0)][0]
    e1 = D[m][view][(s_m == probe) & (k_m == 1)][0]
    return (float(e0 @ e1) - Z[m][0]) / Z[m][1]

cases = [("Case 1: typical (all six modalities, clean)", {}, []),
         ("Case 2: degraded (dark palm photo; face and voice missing)", {"plam_touchless": "test_dark"}, ["face", "voice"])]
print(f"fusion threshold (validation EER point): z = {thr:.2f}\n")
for title, views, missing in cases:
    print(title)
    for label, probe in [("genuine  A vs A", A), ("impostor B as A", B)]:
        z = {m: score(m, A, probe, views.get(m, "test")) for m in MODS if m not in missing}
        f = np.mean(list(z.values()))
        parts = "  ".join(f"{NAME[m]} {v:+.1f}" for m, v in z.items())
        print(f"  {label}: fused z = {f:+.2f} -> {'ACCEPT' if f >= thr else 'REJECT'}   [{parts}]")
    print()
