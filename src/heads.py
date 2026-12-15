"""Projection heads, CosFace loss and distillation losses (all on frozen-encoder embeddings)."""
import torch, torch.nn as nn, torch.nn.functional as F


class Head(nn.Module):
    def __init__(self, d_in=768, d_hid=512, d_out=256, p=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_hid), nn.BatchNorm1d(d_hid), nn.ReLU(),
                                 nn.Dropout(p), nn.Linear(d_hid, d_out))

    def forward(self, x):
        return F.normalize(self.net(x), dim=1)


class CosFace(nn.Module):
    """Large-margin cosine loss (Wang et al., 2018) over the training identities."""
    def __init__(self, d, n_cls, s=30.0, m=0.35):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_cls, d) * 0.01); self.s, self.m = s, m

    def forward(self, z, y):
        cos = z @ F.normalize(self.W, dim=1).T
        return F.cross_entropy(self.s * (cos - self.m * F.one_hot(y, cos.shape[1])), y)


def feat_kd(zs, zt):
    """Pull each contactless student embedding to the teacher embedding of a contact image of the same subject."""
    return (1 - (zs * zt).sum(1)).mean()


def rel_kd(zs, zt):
    """Match the batch's pairwise cosine-similarity structure of student and teacher (off-diagonal)."""
    Ss, St = zs @ zs.T, zt @ zt.T
    mask = ~torch.eye(len(zs), dtype=torch.bool, device=zs.device)
    return F.mse_loss(Ss[mask], St[mask])



def cross_supcon(zq, yq, zk, yk, tau=0.1):
    """Cross-sensor supervised contrastive loss: each contactless anchor (zq) is pulled to every contact
    embedding (zk) of the same subject in the batch and pushed from the others; symmetric."""
    def one_way(a, ya, b, yb):
        logits = a @ b.T / tau
        pos = (ya[:, None] == yb[None, :]).float()
        logp = logits - torch.logsumexp(logits, dim=1, keepdim=True)
        return -(logp * pos).sum(1).div(pos.sum(1).clamp(min=1)).mean()
    return 0.5 * (one_way(zq, yq, zk, yk) + one_way(zk, yk, zq, yq))
