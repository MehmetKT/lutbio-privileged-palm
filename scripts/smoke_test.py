"""Small runnable example: needs no LUTBIO data, no GPU and no downloads (< 1 min on CPU).

    python scripts/smoke_test.py

Makes synthetic 768-d "embeddings" for 40 people x 6 samples with a sensor shift
between two domains, trains the same Head + CosFace used in the project on
(a) domain B only (like B0) and (b) domains A and B pooled, and prints cross-domain
EER for both, then a two-modality score fusion. Exercises src/heads.py and src/metrics.py.
"""
import pathlib, sys
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.heads import Head, CosFace
from src.metrics import pair_scores, eer_tar

rng = np.random.default_rng(0); torch.manual_seed(0)
n_id, n_s, d = 40, 6, 768
centres = rng.normal(size=(n_id, d))
shift = rng.normal(size=d) * 4.0
def domain(off):
    X = np.repeat(centres, n_s, 0) + rng.normal(scale=1.5, size=(n_id * n_s, d)) + off
    return X.astype("float32"), np.repeat(np.arange(n_id), n_s)
XA, y = domain(shift); XB, _ = domain(0)
tr, te = y < 30, y >= 30

def train(X, Y, epochs=150):
    h, cf = Head(d_in=d), CosFace(256, int(Y.max()) + 1)
    opt = torch.optim.Adam(list(h.parameters()) + list(cf.parameters()), 1e-3)
    X, Y = torch.tensor(X), torch.tensor(Y)
    for _ in range(epochs):
        h.train(); opt.zero_grad()
        out = cf(h(X), Y)
        loss = out if out.dim() == 0 else F.cross_entropy(out, Y)
        loss.backward(); opt.step()
    h.eval(); return h

def emb(h, X):
    with torch.no_grad():
        return h(torch.tensor(X)).numpy()

h_b0 = train(XB[tr], y[tr])
h_pool = train(np.concatenate([XA[tr], XB[tr]]), np.concatenate([y[tr], y[tr]]))
for name, h in [("B0 (domain B only)", h_b0), ("pooled (A + B)", h_pool)]:
    g, i, *_ = pair_scores(emb(h, XA[te]), y[te], emb(h, XB[te]), y[te], same_set=False)
    print(f"{name:20s} cross-domain EER = {100 * eer_tar(g, i)['EER']:.1f}%")

# score-level fusion of two synthetic modalities (mean of z-normalised scores)
g1, i1, *_ = pair_scores(emb(h_pool, XB[te]), y[te], emb(h_pool, XB[te]), y[te], same_set=True)
XB2, _ = domain(0)  # a second "modality": same people, independent samples
g2, i2, *_ = pair_scores(emb(h_pool, XB2[te]), y[te], emb(h_pool, XB2[te]), y[te], same_set=True)
z = lambda s, ref: (s - ref.mean()) / ref.std()
print(f"single modality EER = {100 * eer_tar(g1, i1)['EER']:.2f}%,",
      f"fused EER = {100 * eer_tar((z(g1, i1) + z(g2, i2)) / 2, (z(i1, i1) + z(i2, i2)) / 2)['EER']:.2f}%")
print("smoke test passed")
