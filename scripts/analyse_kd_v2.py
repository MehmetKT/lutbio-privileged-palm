"""Statistical analysis of results/palm_kd_v2.json (protocol fixed before the run).
Primary: KD vs B0; secondary: KD vs pooled. For each (n_train, test condition): paired two-sided
Wilcoxon signed-rank test over split seeds on contactless EER; Holm correction across the 16 primary
tests (and separately across the 16 secondary tests). Effect: median and mean paired EER difference.
Usage: python scripts/analyse_kd_v2.py"""
import json, numpy as np, pandas as pd
from scipy.stats import wilcoxon

d = json.load(open("results/palm_kd_v2.json"))["results"]
rows = []
for r in d:
    for c in ["clean", "blur", "lowres", "dark", "cross"]:
        rows.append(dict(seed=r["seed"], n_train=r["n_train"], method=r["method"], cond=c,
                         EER=100 * r[c]["EER"], TAR01=100 * r[c]["TAR@FAR=0.001"]))
df = pd.DataFrame(rows)
df.to_csv("results/palm_kd_v2_long.csv", index=False)

def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m)
    run = 0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(1, run)
    return adj

def compare(ref, conds=("clean", "blur", "lowres", "dark")):
    out = []
    for n in sorted(df.n_train.unique()):
        for c in conds:
            w = df[(df.n_train == n) & (df.cond == c)].pivot(index="seed", columns="method", values="EER")
            diff = (w["KD"] - w[ref]).values
            p = wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue if np.any(diff != 0) else 1.0
            out.append(dict(n_train=n, cond=c, ref=ref, n_seeds=len(diff), EER_ref=w[ref].mean(), EER_KD=w["KD"].mean(),
                            mean_diff=diff.mean(), median_diff=np.median(diff), KD_better=int((diff < 0).sum()), p=p))
    t = pd.DataFrame(out); t["p_holm"] = holm(t.p)
    return t

res = pd.concat([compare("B0"), compare("pooled")])
res.to_csv("results/palm_kd_v2_stats.csv", index=False)
pd.set_option("display.width", 200)
print(res.round(4).to_string(index=False))
summ = df.groupby(["n_train", "cond", "method"]).EER.agg(["mean", "std"]).unstack("method").round(2)
print(summ.to_string())
