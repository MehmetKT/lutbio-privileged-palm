"""Embed every palm image as 1 clean + N augmented views with the frozen encoder.
Usage: python scripts/extract_views.py --data /path/to/LUTBIO/data --index data_index/file_index.csv --views 10
Writes .cache/views/<modality>.npz with emb[n_images, views, dim]; view 0 is the clean image."""
import argparse, os, sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.embed import build_encoder, default_transform, augment_transform, embed_paths

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--index", default="data_index/file_index.csv")
ap.add_argument("--views", type=int, default=10); ap.add_argument("--size", type=int, default=224)
ap.add_argument("--encoder", default="vit_base_patch14_dinov2.lvd142m"); ap.add_argument("--out", default=".cache/views")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--modalities", nargs="+", default=["palm_touch", "plam_touchless"])
a = ap.parse_args()
torch.manual_seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
idx = pd.read_csv(a.index, dtype={"subject": str})
enc = build_encoder(a.encoder, dev, a.size)
os.makedirs(a.out, exist_ok=True)
for m in a.modalities:
    d = idx[idx.modality == m].reset_index(drop=True)
    paths = [os.path.join(a.data, p) for p in d.relpath]
    t0 = time.time()
    V = [embed_paths(enc, paths, default_transform(a.size), dev)]
    for v in range(1, a.views):
        V.append(embed_paths(enc, paths, augment_transform(a.size), dev))
    emb = np.stack(V, 1)
    np.savez(os.path.join(a.out, f"{m}.npz"), emb=emb, subject=d.subject.values, relpath=d.relpath.values)
    print(f"{m}: {emb.shape} in {time.time()-t0:.0f}s")
