"""Failure analysis (exploratory): per-modality false rejections by age band and how concentrated errors are
across subjects, from the confirmatory seeds' saved test embeddings (all within-modality pairs).
Usage: python scripts/failure_analysis.py"""
import json, os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import eer_tar, pair_scores
MODS = ["face", "periocular", "ear", "opisthenar", "plam_touchless", "voice"]
idx = pd.read_csv("data_index/file_index.csv", dtype={"subject": str})
age = idx.drop_duplicates("subject").set_index("subject").relpath.str.split("/").str[-1].str.split("_").str[2].astype(int)
rows = []
for seed in range(10, 20):
    for m in MODS:
        z = np.load(f".cache/proj/seed{seed}/{m}.npz", allow_pickle=True)
        E, S = z["test"], z["test_subject"].astype(str)
        gen, imp, a, b, g = pair_scores(E, S, E, S, True)
        e = eer_tar(gen, imp, fars=())["EER"]; thr = np.quantile(imp, 1 - e)
        owners = a[g]
        for sub, sc in zip(owners, gen):
            rows.append(dict(seed=seed, modality=m, subject=sub, age=int(age[sub]), rejected=bool(sc < thr)))
df = pd.DataFrame(rows)
df["band"] = pd.cut(df.age, [0, 39, 59, 120], labels=["<40", "40-59", "60+"])
byage = df.groupby(["modality", "band"], observed=False).rejected.mean().unstack().mul(100).round(2)
print("false-rejection rate (%) at each modality's EER threshold, by age band:"); print(byage)
conc = {}
for m in MODS:
    d = df[df.modality == m]; per = d.groupby(["seed", "subject"]).rejected.sum()
    tot = per.groupby("seed").sum(); top = per.groupby("seed").apply(lambda s: s.sort_values(ascending=False).head(6).sum())
    conc[m] = float((top / tot.replace(0, np.nan)).mean() * 100)
print("share of a modality's false rejections that come from the 6 worst of 56 test subjects (%):", {k: round(v, 1) for k, v in conc.items()})
n_band = df.drop_duplicates(["seed", "subject"]).groupby("band", observed=False).size() / 10
print("mean test subjects per split by band:", n_band.round(1).to_dict())
json.dump({"far_frr_by_age": byage.reset_index().to_dict("records"), "top6_share": conc}, open("results/failure_analysis.json", "w"), indent=1, default=str)
