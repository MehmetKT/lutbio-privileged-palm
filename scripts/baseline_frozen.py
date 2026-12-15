"""Frozen-encoder verification baseline for contact and contactless palmprint.
Usage: python scripts/baseline_frozen.py --data /path/to/LUTBIO/data --index data_index/file_index.csv"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.embed import build_encoder, default_transform, embed_paths
from src.metrics import eer_tar, pair_scores, bootstrap_eer

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--index", default="data_index/file_index.csv")
ap.add_argument("--encoder", default="vit_base_patch14_dinov2.lvd142m"); ap.add_argument("--size", type=int, default=224)
ap.add_argument("--cache", default=".cache/emb"); ap.add_argument("--out", default="results/baseline_frozen.json")
a = ap.parse_args()
torch.manual_seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
idx = pd.read_csv(a.index, dtype={"subject": str})
mods = {"contact": "palm_touch", "contactless": "plam_touchless"}
enc, tf = build_encoder(a.encoder, dev, a.size), default_transform(a.size)
os.makedirs(a.cache, exist_ok=True)
E = {}
for k, m in mods.items():
    d = idx[idx.modality == m].reset_index(drop=True)
    f = os.path.join(a.cache, f"{a.encoder}_{a.size}_{m}.npz")
    if os.path.exists(f):
        z = np.load(f, allow_pickle=True); emb = z["emb"]
    else:
        t0 = time.time()
        emb = embed_paths(enc, [os.path.join(a.data, p) for p in d.relpath], tf, dev)
        np.savez(f, emb=emb)
        print(f"{m}: {len(d)} images embedded in {time.time()-t0:.1f}s")
    E[k] = (emb, d.subject.values, d.split.values)

res = {}
for scope in ["test", "all"]:
    for name, (g, p) in {"contact-contact": ("contact", "contact"),
                         "contactless-contactless": ("contactless", "contactless"),
                         "contact(gallery)-contactless(probe)": ("contact", "contactless")}.items():
        Eg, sg, spg = E[g]; Ep, sp, spp = E[p]
        mg = (spg == "test") if scope == "test" else np.ones(len(sg), bool)
        mp = (spp == "test") if scope == "test" else np.ones(len(sp), bool)
        same = g == p
        gen, imp, *_ = pair_scores(Eg[mg], sg[mg], Ep[mp], sp[mp], same)
        r = eer_tar(gen, imp)
        r["EER_95CI"] = bootstrap_eer(Eg[mg], sg[mg], Ep[mp], sp[mp], same, n_boot=500)
        r["n_subjects"] = int(len(np.unique(sg[mg]))); r["n_genuine"] = int(len(gen)); r["n_impostor"] = int(len(imp))
        res[f"{scope}/{name}"] = r
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump({"encoder": a.encoder, "size": a.size, "results": res}, open(a.out, "w"), indent=2)
print(pd.DataFrame(res).T.to_string())
