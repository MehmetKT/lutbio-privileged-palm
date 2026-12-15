"""Recompute every number shown in the report's Figures 1-8 from saved results
and draw them as PNG files.

    python scripts/make_figures.py            # writes results/figure_data.json and figures/*.png

Only aggregate metrics from results/ are read; no data, embeddings or file lists.
"""
import json, pathlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
GREY, C1, C2 = "#8c8c8c", "#c2410c", "#2563eb"
NAME = {"face": "Face", "periocular": "Periocular", "ear": "Ear", "opisthenar": "Back of hand",
        "plam_touchless": "Contactless palm", "voice": "Voice"}
out = {}

# Figure 1: confirmatory interoperability (seeds 10-19)
d = json.load(open(RES / "confirm_interop.json"))["results"]
f1 = pd.DataFrame([{"seed": r["seed"], "method": r["method"], "cross": 100 * r["cross"]["EER"],
                    "clean": 100 * r["clean"]["EER"]} for r in d])
out["fig1"] = f1.round(3).to_dict("records")
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
for a, col, meths in [(ax[0], "cross", ["B0", "KD", "pooled"]), (ax[1], "clean", ["B0", "pooled"])]:
    for i, m in enumerate(meths):
        v = f1[f1.method == m][col]
        a.bar(i, v.mean(), color=C1 if m == "pooled" else GREY, alpha=0.35)
        a.scatter(i + np.linspace(-0.15, 0.15, len(v)), v, s=10, color=C1 if m == "pooled" else GREY)
        a.text(i, v.max() * 1.03, f"{v.mean():.1f}" if col == "cross" else f"{v.mean():.2f}", ha="center")
    a.set_xticks(range(len(meths)), meths)
ax[0].set_title("a  Scanner to phone", loc="left"); ax[1].set_title("b  Phone to phone", loc="left")
ax[0].set_ylabel("Equal error rate (%)")
fig.savefig(FIG / "fig1_interoperability.png"); plt.close(fig)

# Figures 2 and 8: KD v2 exploration (seeds 0-9)
L = pd.read_csv(RES / "palm_kd_v2_long.csv")
agg = L.groupby(["n_train", "method", "cond"])["EER"].agg(["mean", "std"]).reset_index()
out["fig2_fig8"] = agg.round(2).to_dict("records")
for fname, cond, ylab in [("fig2_cross_vs_size.png", "cross", "Scanner-to-phone EER (%)"),
                          ("fig8_kd_null.png", "clean", "Phone-to-phone EER (%)")]:
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for m, c in [("B0", GREY), ("KD", C2), ("pooled", C1)]:
        s = agg[(agg.method == m) & (agg.cond == cond)].sort_values("n_train")
        x = np.arange(len(s))
        ax.errorbar(x, s["mean"], yerr=s["std"], color=c, marker="o", capsize=2, label=m)
    ax.set_xticks(x, s["n_train"]); ax.set_xlabel("People in the training set"); ax.set_ylabel(ylab)
    ax.legend(frameon=False); fig.savefig(FIG / fname); plt.close(fig)

# Figures 3 and 5: fusion (seeds 10-19)
F = json.load(open(RES / "fusion.json"))["results"]
keys = list(NAME) + ["best_single", "mean", "lr", "lr_zero"]
f3 = {sc: {k: float(np.mean([100 * F[s][sc][k]["EER"] for s in F])) for k in keys}
      for sc in ["clean", "missing", "palm_blur", "palm_lowres", "palm_dark"]}
out["fig3_fig5_fusion"] = {sc: {k: round(v, 3) for k, v in d.items()} for sc, d in f3.items()}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
a = sorted(NAME, key=lambda k: -f3["clean"][k])
ax[0].barh([NAME[k] for k in a] + ["Fused (LR)"], [f3["clean"][k] for k in a] + [f3["clean"]["lr"]],
           color=[GREY] * len(a) + [C1])
b = [("Fill gaps (LR, zero)", "lr_zero"), ("Adapt (LR)", "lr"), ("Simple mean", "mean"), ("Best single", "best_single")]
ax[1].barh([n for n, _ in b], [f3["missing"][k] for _, k in b], color=[GREY, C1, GREY, GREY])
ax[0].set_title("a  All inputs present", loc="left"); ax[1].set_title("b  30% missing", loc="left")
for x in ax: x.invert_yaxis(); x.set_xlabel("EER (%)")
fig.savefig(FIG / "fig3_fusion.png"); plt.close(fig)

X = json.load(open(RES / "fusion_extra.json"))
vd = pd.DataFrame(X["voice_deg"]).groupby("cond")[["voice", "fused"]].mean()
f5 = [("Palm clean", f3["clean"]["plam_touchless"], f3["clean"]["lr"]),
      ("Palm blur", f3["palm_blur"]["plam_touchless"], f3["palm_blur"]["lr"]),
      ("Palm low-res", f3["palm_lowres"]["plam_touchless"], f3["palm_lowres"]["lr"]),
      ("Palm dark", f3["palm_dark"]["plam_touchless"], f3["palm_dark"]["lr"]),
      ("Voice clean", f3["clean"]["voice"], f3["clean"]["lr"])] + \
     [(f"Voice {c}", float(vd.loc[c, "voice"]), float(vd.loc[c, "fused"])) for c in vd.index]
out["fig5"] = [[n, round(a_, 3), round(b_, 3)] for n, a_, b_ in f5]
fig, ax = plt.subplots(figsize=(7.2, 2.6)); x = np.arange(len(f5))
ax.bar(x - 0.2, [r[1] for r in f5], 0.4, color=GREY, label="Modality alone")
ax.bar(x + 0.2, [max(r[2], 0.05) for r in f5], 0.4, color=C1, label="Fused system")
ax.set_xticks(x, [r[0] for r in f5], rotation=20); ax.set_ylabel("EER (%)"); ax.legend(frameon=False)
fig.savefig(FIG / "fig5_degradation.png"); plt.close(fig)

# Figure 4: missing-rate sweep
mc = pd.DataFrame(X["missing_curve"]).groupby(["p", "method"])["EER"].mean().unstack()
out["fig4"] = mc.round(3).reset_index().to_dict("records")
fig, ax = plt.subplots(figsize=(3.5, 2.6))
for m, c, n in [("lr_zero", GREY, "Fill gaps"), ("lr", C1, "Adapt (LR)"), ("mean", C2, "Mean")]:
    ax.plot(mc.index * 100, mc[m], marker="o", color=c, label=n)
ax.set_xlabel("Inputs missing (%)"); ax.set_ylabel("EER (%)"); ax.legend(frameon=False)
fig.savefig(FIG / "fig4_missing_curve.png"); plt.close(fig)

# Figure 6: leave one out
lo = pd.DataFrame(X["loo"]).groupby("left_out")["missing"].mean().sort_values()
out["fig6"] = lo.round(3).to_dict()
fig, ax = plt.subplots(figsize=(3.5, 2.6))
ax.barh(["All six" if k == "none" else "No " + NAME[k].lower() for k in lo.index], lo.values,
        color=[C1 if k == "none" else GREY for k in lo.index])
ax.invert_yaxis(); ax.set_xlabel("Fused EER (%), 30% missing")
fig.savefig(FIG / "fig6_leave_one_out.png"); plt.close(fig)

# Figure 7: FRR by age band
fa = pd.DataFrame(json.load(open(RES / "failure_analysis.json"))["far_frr_by_age"]).set_index("modality")
out["fig7"] = fa.round(2).reset_index().to_dict("records")
fig, ax = plt.subplots(figsize=(3.5, 2.6))
im = ax.imshow(fa.values, cmap="Oranges", vmin=0)
for i in range(fa.shape[0]):
    for j in range(fa.shape[1]):
        ax.text(j, i, f"{fa.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
ax.set_xticks(range(fa.shape[1]), fa.columns); ax.set_yticks(range(fa.shape[0]), [NAME[k] for k in fa.index])
ax.set_title("False rejection rate (%) by age band", loc="left")
fig.savefig(FIG / "fig7_failure_age.png"); plt.close(fig)

json.dump(out, open(RES / "figure_data.json", "w"), indent=1)
print("wrote results/figure_data.json and", len(list(FIG.glob("*.png"))), "figures in figures/")
