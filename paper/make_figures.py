"""Figures for the manuscript, from experiments/results/zero_day.json (no hand-typed numbers)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in ["/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-regular.otf"]:  # Times-like, if installed
    try:
        font_manager.fontManager.addfont(f)
    except OSError:
        pass

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "experiments" / "results" / "zero_day.json"
OUT = str(HERE / "figs") + "/"
BLUE, ORANGE, INK, GRID = "#257de0", "#f47230", "#222222", "#d9d9d9"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["TeX Gyre Termes", "Liberation Serif", "DejaVu Serif"],
    "font.size": 8, "axes.edgecolor": "#888888", "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
})
s = json.load(open(SRC))["summary"]

def save(fig, name):
    fig.savefig(OUT + name + ".pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT + name + ".png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

# ---- Fig. 2: effect of the two leaks (dot plot, mean ± std over seeds) -------------
p = s["protocol"]
rows = [
    ("Paper protocol\n(SMOTE before split, artifact present)", p["artifact_present"]["paper_protocol"]),
    ("Split first only\n(artifact present)", p["artifact_present"]["fair_protocol"]),
    ("Artifact fixed only\n(SMOTE before split)", p["artifact_fixed"]["paper_protocol"]),
    ("Leak-free protocol\n(split first, artifact fixed)", p["artifact_fixed"]["fair_protocol"]),
]
fig, ax = plt.subplots(figsize=(3.45, 1.95))
ys = list(range(len(rows)))[::-1]
for y, (lab, m) in zip(ys, rows):
    a, f = m["accuracy"], m["macro_f1"]
    ax.plot([a["mean"] * 100, f["mean"] * 100], [y, y], color=GRID, lw=1.2, zorder=1)
    ax.errorbar(a["mean"] * 100, y + 0.0, xerr=a["std"] * 100, fmt="o", ms=5, color=BLUE, mec="white",
                mew=0.8, ecolor=BLUE, elinewidth=0.8, capsize=2, zorder=3, label="Accuracy" if y == ys[0] else None)
    ax.errorbar(f["mean"] * 100, y, xerr=f["std"] * 100, fmt="s", ms=4.6, color=ORANGE, mec="white",
                mew=0.8, ecolor=ORANGE, elinewidth=0.8, capsize=2, zorder=3, label="Macro-F1" if y == ys[0] else None)
    ax.annotate(f"{a['mean']*100:.2f}", (a["mean"] * 100, y), xytext=(0, 5), textcoords="offset points",
                ha="center", fontsize=6.5, color=INK)
ax.set_yticks(ys, [r[0] for r in rows], fontsize=6.8)
ax.set_xlim(91.5, 95.2)
ax.set_ylim(-0.6, len(rows) - 0.3)
ax.set_xlabel("Score on the test set (%)")
ax.grid(axis="x", color=GRID, lw=0.5)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(loc="lower right", fontsize=7, handletextpad=0.3, borderaxespad=0.1)
save(fig, "fig2_leaks")

# ---- Fig. 3: unseen attacks flagged as "Unknown", confidence vs. nearest neighbours ---
att = sorted(s["per_attack"], key=lambda a: a["detectors"]["msp"]["flagged_unknown"]["mean"])
names = [a["held_out"].replace("Vulnerability_scanner", "Vuln._scanner").replace("_", " ") for a in att]
msp = [a["detectors"]["msp"]["flagged_unknown"]["mean"] * 100 for a in att]
knn = [a["detectors"]["knn"]["flagged_unknown"]["mean"] * 100 for a in att]
fig, ax = plt.subplots(figsize=(3.45, 2.6))
h = 0.38
y = list(range(len(att)))
ax.barh([v + h / 2 for v in y], msp, height=h, color=BLUE, label="Confidence (MSP)", edgecolor="white", lw=0.5)
ax.barh([v - h / 2 for v in y], knn, height=h, color=ORANGE, label="Nearest neighbours (5-NN)",
        edgecolor="white", lw=0.5, hatch="////")
ax.set_yticks(y, names, fontsize=7)
ax.set_xlim(0, 100)
ax.set_xlabel("Unseen-attack records flagged as “Unknown attack” (%)")
ax.grid(axis="x", color=GRID, lw=0.5)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=2, fontsize=6.8, handlelength=1.4,
          columnspacing=1.0, borderaxespad=0.2)
save(fig, "fig3_per_attack")
print("ok")

# ---- Fig. 4 and 5: from artifacts/results.json (paper protocol, seed 42) -----------------
R = json.load(open(HERE.parent / "artifacts" / "results.json"))

# Fig. 4: confusion matrix of the calibrated hybrid, row-normalised (recall per class)
import numpy as np
cm = R["confusion_matrix"]
labs = [l.replace("Vulnerability_scanner", "Vuln._scan.").replace("SQL_injection", "SQL_inj.")
         .replace("Port_Scanning", "Port_Scan.").replace("_", " ") for l in cm["labels"]]
M = np.array(cm["matrix"], dtype=float)
P = M / M.sum(axis=1, keepdims=True) * 100
fig, ax = plt.subplots(figsize=(3.45, 3.2))
im = ax.imshow(P, cmap="Blues", vmin=0, vmax=100)
for i in range(len(labs)):
    for j in range(len(labs)):
        v = P[i, j]
        if v >= 0.5:
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=5.2,
                    color="white" if v > 55 else INK)
ax.set_xticks(range(len(labs)), labs, rotation=60, ha="right", fontsize=5.8)
ax.set_yticks(range(len(labs)), labs, fontsize=5.8)
ax.set_xlabel("Predicted class")
ax.set_ylabel("True class")
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
cb.ax.tick_params(labelsize=6, length=2)
cb.set_label("Share of true class (%)", fontsize=6.5)
cb.outline.set_visible(False)
save(fig, "fig4_confusion")

# Fig. 5: top-10 mean |SHAP| for XGBoost and LightGBM; artifact-carrying features marked
ART = {"http.request.method", "http.request.version", "mqtt.protoname", "mqtt.conack.flags", "dns.qry.name.len"}
fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.35), sharex=False)
for ax, key, title in zip(axes, ["XGBoost", "LGBM"], ["XGBoost", "LightGBM"]):
    top = R["shap_top_features"][key][:10][::-1]
    names = [t["feature"] for t in top]
    vals = [t["mean_abs_shap"] for t in top]
    cols = [ORANGE if n in ART else BLUE for n in names]
    hat = ["////" if n in ART else "" for n in names]
    bars = ax.barh(range(len(names)), vals, color=cols, edgecolor="white", lw=0.5, height=0.7)
    for b, h_ in zip(bars, hat):
        b.set_hatch(h_)
    ax.set_yticks(range(len(names)), names, fontsize=5.8)
    ax.set_title(title, fontsize=7.5, pad=3)
    ax.set_xlabel("Mean |SHAP|", fontsize=6.5)
    ax.tick_params(axis="x", labelsize=6)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(facecolor=ORANGE, hatch="////", edgecolor="white", label="Carries the “0”/“0.0” artifact"),
                    Patch(facecolor=BLUE, label="Other feature")],
           loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=2, fontsize=6.3, handlelength=1.3)
fig.tight_layout(w_pad=0.6, rect=(0, 0.06, 1, 1))
save(fig, "fig5_shap")
