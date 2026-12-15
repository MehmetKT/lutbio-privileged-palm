"""Index the LUTBIO folder and make a subject-disjoint split.
Usage: python scripts/make_split.py --data /path/to/LUTBIO/data --out data_index --seed 0
Outputs stay local (file names hold age and sex): data_index/ is git-ignored."""
import argparse, os, numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--out", default="data_index")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--n_train", type=int, default=200); ap.add_argument("--n_val", type=int, default=50)
a = ap.parse_args()
rows = []
for s in sorted(os.listdir(a.data)):
    sp = os.path.join(a.data, s)
    if not os.path.isdir(sp): continue
    for m in sorted(os.listdir(sp)):
        for root, _, fs in os.walk(os.path.join(sp, m)):
            for f in sorted(fs):
                rows.append(dict(subject=s, modality=m, relpath=os.path.relpath(os.path.join(root, f), a.data)))
idx = pd.DataFrame(rows)
subs = np.array(sorted(idx.subject.unique()))
perm = np.random.default_rng(a.seed).permutation(subs)
split = {s: "train" for s in perm[:a.n_train]}
split |= {s: "val" for s in perm[a.n_train:a.n_train + a.n_val]}
split |= {s: "test" for s in perm[a.n_train + a.n_val:]}
idx["split"] = idx.subject.map(split)
os.makedirs(a.out, exist_ok=True)
idx.to_csv(os.path.join(a.out, "file_index.csv"), index=False)
print(idx.groupby("split").subject.nunique().to_dict())
