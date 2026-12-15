"""Embed contactless palm images under test-time degradations (one clean-geometry view each).
blur: Gaussian blur sigma 3; lowres: downscale to 56 px and back; dark: brightness x0.4 + Gaussian noise sd 0.05.
Usage: python scripts/extract_degraded.py --data /path/to/LUTBIO/data --index data_index/file_index.csv"""
import argparse, os, sys
import numpy as np, pandas as pd, torch
from PIL import Image, ImageFilter
from torchvision import transforms as T
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.embed import build_encoder, MEAN, STD

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--index", default="data_index/file_index.csv")
ap.add_argument("--size", type=int, default=224); ap.add_argument("--encoder", default="vit_base_patch14_dinov2.lvd142m")
ap.add_argument("--out", default=".cache/views"); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
torch.manual_seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
idx = pd.read_csv(a.index, dtype={"subject": str})
d = idx[idx.modality == "plam_touchless"].reset_index(drop=True)
enc = build_encoder(a.encoder, dev, a.size)
base = T.Resize((a.size, a.size), interpolation=T.InterpolationMode.BICUBIC)
norm = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])

def degrade(img, kind):
    img = base(img)
    if kind == "blur":
        return norm(img.filter(ImageFilter.GaussianBlur(3)))
    if kind == "lowres":
        return norm(img.resize((56, 56), Image.BICUBIC).resize((a.size, a.size), Image.BICUBIC))
    if kind == "dark":
        x = T.functional.to_tensor(T.functional.adjust_brightness(img, 0.4))
        x = (x + 0.05 * torch.randn_like(x)).clamp(0, 1)
        return T.functional.normalize(x, MEAN, STD)

out = {}
with torch.no_grad():
    for kind in ["blur", "lowres", "dark"]:
        E = []
        for i in range(0, len(d), 64):
            x = torch.stack([degrade(Image.open(os.path.join(a.data, p)).convert("RGB"), kind) for p in d.relpath[i:i + 64]]).to(dev)
            E.append(torch.nn.functional.normalize(enc(x), dim=1).cpu().numpy())
        out[kind] = np.concatenate(E).astype(np.float32)
        print(kind, out[kind].shape, flush=True)
np.savez(os.path.join(a.out, "plam_touchless_degraded.npz"), subject=d.subject.values, relpath=d.relpath.values, **out)
