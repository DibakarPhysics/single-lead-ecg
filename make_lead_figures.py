#!/usr/bin/env python3
"""
make_lead_figures.py  -  figures for the 12 single leads, from agg_leads_long.csv

  python make_lead_figures.py

fig3_lead_map.png            change in AUROC vs 12-lead, every label x every single lead
                             (pooled test set); the best lead of each label is outlined
fig4_lead_generalisation.png macro AUROC per input, seen vs unseen hospital
table3_lead_map.csv          the numbers behind fig 3 (AUROC and change, with 95% CI)
table4_lead_generalisation.csv  the numbers behind fig 4
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle

BLUE, RED, NEUTRAL = "#2a78d6", "#d03b3b", "#f0efec"
BLUE_LIGHT = "#a7c6ee"                          # BLUE at about 40% on the light surface, solid
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
GROUPS = [("Rhythm", ["AF", "AFX", "AFL", "SB", "STACH", "SA", "SR", "NORM"]),
          ("Ectopy / AV block", ["PAC", "PVC", "IAVB"]),
          ("Conduction", ["RBBB", "LBBB", "IRBBB"]),
          ("Hypertrophy / ischaemia", ["LVH", "STD", "STE", "MI"])]
NAMES = {"AF": "Atrial fibrillation", "AFX": "AF or flutter", "AFL": "Atrial flutter",
         "SB": "Sinus bradycardia", "STACH": "Sinus tachycardia", "SA": "Sinus arrhythmia",
         "SR": "Sinus rhythm", "NORM": "Normal ECG", "PAC": "Premature atrial", "PVC": "Premature ventricular",
         "IAVB": "1st-degree AV block", "RBBB": "Right bundle branch block", "LBBB": "Left bundle branch block",
         "IRBBB": "Incomplete RBBB", "LVH": "LV hypertrophy", "STD": "ST depression",
         "STE": "ST elevation", "MI": "Myocardial infarction"}
DS = [("ptbxl", "PTB-XL"), ("chapman", "Chapman"), ("cpsc", "CPSC")]


def fig3(r):
    p = r[(r.split == "pooled") & (r.test_set == "all")]
    leads = [l for l in LEADS if l in set(p.lead)]
    d = p[p.lead != "12-lead"].pivot(index="label", columns="lead", values="d_vs12")[leads]
    a12 = p[p.lead == "12-lead"].set_index("label").AUROC
    rows, heads = [], []
    for g, labs in GROUPS:
        labs = [l for l in labs if l in d.index]
        heads.append((len(rows), g))
        rows += labs
    M = d.loc[rows].to_numpy()
    lim = 0.10
    cmap = LinearSegmentedColormap.from_list("div", [RED, NEUTRAL, BLUE])
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)

    gap = 0.55                                      # vertical gap before each group header
    ypos, y = [], 0.0
    for k, lab in enumerate(rows):
        if any(h == k for h, _ in heads):
            y += gap + 0.45
        ypos.append(y); y += 1
    fig, ax = plt.subplots(figsize=(9.2, 0.36 * y + 1.6))
    for k, lab in enumerate(rows):
        yy = ypos[k]
        best = int(np.nanargmax(M[k]))
        for c, lead in enumerate(leads):
            v = M[k, c]
            ax.add_patch(Rectangle((c, yy), 0.96, 0.92, color=cmap(norm(np.clip(v, -lim, lim)))))
            txt = f"{v:+.3f}".replace("0.", ".")
            dark = abs(v) > 0.06
            ax.text(c + 0.48, yy + 0.47, txt, ha="center", va="center", fontsize=6.6,
                    color="#ffffff" if dark else INK, fontweight="bold" if c == best else "normal")
        ax.add_patch(Rectangle((best - 0.02, yy - 0.04), 1.0, 1.0, fill=False, ec=INK, lw=1.4))
        ax.text(len(leads) + 0.25, yy + 0.47, f"{a12[lab]:.3f}", va="center", fontsize=7.2, color=INK2)
    for h, g in heads:
        ax.text(-0.1, ypos[h] - 0.5, g, ha="right", va="center", fontsize=8, color=INK, fontweight="bold")
    ax.set_yticks([yy + 0.47 for yy in ypos])
    ax.set_yticklabels([f"{NAMES[l]} ({l})" for l in rows], fontsize=7.6)
    ax.set_xticks([c + 0.48 for c in range(len(leads))])
    ax.set_xticklabels(leads, fontsize=8.5)
    ax.xaxis.tick_top()
    ax.text(len(leads) + 0.25, -0.75, "12-lead\nAUROC", fontsize=7, color=MUTED, va="bottom")
    ax.text(2.98, -1.45, "Limb leads", ha="center", fontsize=8, color=INK2)
    ax.text(8.98, -1.45, "Chest leads", ha="center", fontsize=8, color=INK2)
    ax.plot([5.98, 5.98], [-0.3, y], color=SURF, lw=4)
    ax.set_xlim(-0.1, len(leads) + 1.3)
    ax.set_ylim(y + 0.1, -1.9)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    cax = fig.add_axes([0.40, 0.035, 0.30, 0.014])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal",
                      ticks=[-0.10, -0.05, 0, 0.05, 0.10])
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=7, colors=INK2, length=0)
    cb.set_label("Change in AUROC vs 12-lead (pooled test set, mean of 5 seeds); outlined = best single lead",
                 fontsize=7.5, color=INK2)
    fig.subplots_adjust(left=0.27, right=0.97, top=0.90, bottom=0.10)
    fig.savefig("fig3_lead_map.png", dpi=300, bbox_inches="tight")

    t = p.copy()
    t["lead"] = pd.Categorical(t["lead"], ["12-lead"] + leads, ordered=True)
    t["label"] = pd.Categorical(t["label"], rows, ordered=True)
    cols = ["label", "lead", "n_pos", "AUROC", "AUROC_sd", "d_vs12", "d_vs12_lo", "d_vs12_hi",
            "d_vsI", "d_vsI_lo", "d_vsI_hi"]
    t.sort_values(["label", "lead"])[cols].round(4).to_csv("table3_lead_map.csv", index=False)


def fig4(r):
    inputs = ["12-lead"] + [l for l in LEADS if l in set(r.lead)]
    rows = []
    for d, nice in DS:
        a = r[(r.split == "pooled") & (r.test_set == d)]
        b = r[(r.split == f"holdout_{d}") & (r.test_set == d)]
        common = sorted(set(a.label) & set(b.label))
        for i in inputs:
            rows.append(dict(database=nice, input=i, n_labels=len(common),
                             seen=a[(a.lead == i) & a.label.isin(common)].AUROC.mean(),
                             unseen=b[(b.lead == i) & b.label.isin(common)].AUROC.mean()))
    t = pd.DataFrame(rows); t["change"] = t.unseen - t.seen
    t.round(4).to_csv("table4_lead_generalisation.csv", index=False)
    m = t.groupby("input", sort=False)[["seen", "unseen"]].mean().loc[inputs]

    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    x = np.arange(len(inputs)) + np.where(np.arange(len(inputs)) > 0, 0.6, 0)
    x = x + np.where(np.arange(len(inputs)) > 6, 0.4, 0)
    for k, i in enumerate(inputs):
        s, u = m.loc[i, "seen"], m.loc[i, "unseen"]
        ax.plot([x[k], x[k]], [u, s], color=MUTED, lw=1.5, zorder=1)
        ax.plot(x[k], s, "o", ms=7, color=BLUE, mec=SURF, mew=1.5, zorder=3)
        ax.plot(x[k], u, "o", ms=7, color=BLUE_LIGHT, mec=SURF, mew=1.5, zorder=3)
        ax.text(x[k], u - 0.006, f"{u:.3f}", ha="center", va="top", fontsize=6.8, color=INK2)
        ax.text(x[k], s + 0.005, f"{s:.3f}", ha="center", va="bottom", fontsize=6.8, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels(inputs, fontsize=8.5)
    tr = ax.get_xaxis_transform()
    ax.text((x[1] + x[6]) / 2, -0.13, "Limb leads", ha="center", va="top", fontsize=8, color=INK2, transform=tr)
    ax.text((x[7] + x[-1]) / 2, -0.13, "Chest leads", ha="center", va="top", fontsize=8, color=INK2, transform=tr)
    lo = np.floor((m.unseen.min() - 0.02) * 50) / 50
    ax.set_ylim(lo, 1.0)
    ax.set_ylabel("Macro AUROC, mean of 3 databases")
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.plot([], [], "o", color=BLUE, label="hospital seen in training")
    ax.plot([], [], "o", color=BLUE_LIGHT, label="unseen hospital")
    ax.legend(frameon=False, loc="lower right", fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig("fig4_lead_generalisation.png", dpi=300, bbox_inches="tight")
    return t, m


if __name__ == "__main__":
    r = pd.read_csv("agg_leads_long.csv")
    fig3(r)
    t, m = fig4(r)
    print(m.round(3).to_string())
    print("saved fig3_lead_map.png, fig4_lead_generalisation.png, table3_lead_map.csv, "
          "table4_lead_generalisation.csv")
