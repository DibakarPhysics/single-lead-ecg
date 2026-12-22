#!/usr/bin/env python3
"""
make_figures.py  -  paper figures from agg_per_label.csv (aggregate_multilabel.py)

  python make_figures.py                  # reads agg_per_label.csv in this folder

fig1_single_lead_loss.png  AUROC change vs 12-lead for Lead I (and Lead II if run), per label
fig2_unseen_hospital.png   macro AUROC on each database: seen vs unseen in training
table1_pooled.csv          the numbers behind fig 1
table2_generalisation.csv  the numbers behind fig 2
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": INK,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})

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


SERIES = [("AUROC_12", "12-lead", BLUE), ("AUROC_I", "Lead I", ORANGE), ("AUROC_II", "Lead II", AQUA)]
DIFFS = [("d_lead", "d", "Lead I", ORANGE), ("d_leadII", "dII", "Lead II", AQUA)]


def spread(vals, gap):
    """nudge label positions apart so they don't overlap"""
    order = np.argsort(vals); out = np.array(vals, float)
    for k in range(1, len(order)):
        a, b = order[k - 1], order[k]
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return out


def fig1(r):
    p = r[(r.split == "pooled") & (r.test_set == "all")].set_index("label")
    diffs = [d for d in DIFFS if d[0] in p]
    have_II = "AUROC_II" in p
    rows, ypos, heads, y = [], [], [], 0
    for g, labs in GROUPS:
        labs = sorted([l for l in labs if l in p.index], key=lambda l: -p.loc[l, "d_lead"])
        heads.append((y, g)); y += 1
        for l in labs:
            rows.append((g, l)); ypos.append(y); y += 1
        y += 0.4
    fig, ax = plt.subplots(figsize=(7.6 if have_II else 7.2, 0.24 * y + 1.0))
    off = {0: [0.0], 1: [0.0], 2: [-0.17, 0.17]}[len(diffs)]
    for (g, l), yy in zip(rows, ypos):
        for (col, ci, name, c), dy in zip(diffs, off):
            d, lo, hi = p.loc[l, [col, f"{ci}_lo", f"{ci}_hi"]]
            ax.plot([lo, hi], [yy + dy, yy + dy], color=c, lw=2, solid_capstyle="round", zorder=2)
            ax.plot(d, yy + dy, "o", ms=5.5, color=c, mec=SURF, mew=1, zorder=3)
        vals = [f"{p.loc[l, k]:.3f}" for k, _, _ in SERIES if k in p]
        ax.text(0.015, yy, "   ".join(vals), va="center", ha="left", fontsize=7.5, color=INK2)
    for yy, g in heads:
        ax.text(-0.36, yy, g, va="center", ha="left", fontsize=8, color=INK, fontweight="bold",
                transform=ax.get_yaxis_transform(), clip_on=False)
    hdr = "   ".join(f"{n:>5s}" for k, n, _ in SERIES if k in p).replace("12-lead", "  12")
    ax.text(0.015, heads[0][0], "AUROC: " + " / ".join(n for k, n, _ in SERIES if k in p),
            va="center", ha="left", fontsize=7, color=MUTED)
    ax.axvline(0, color=AXIS, lw=1, zorder=1)
    ax.set_yticks(ypos)
    ax.set_yticklabels([f"{NAMES[l]} ({l}), n={int(p.loc[l, 'n_pos'])}" for _, l in rows], fontsize=7.5)
    ax.set_ylim(y - 0.4, -0.8)
    lo_ci = min(p.loc[[l for _, l in rows], f"{ci}_lo"].min() for _, ci, _, _ in diffs)
    xmin = min(-0.15, np.floor((lo_ci - 0.005) * 100) / 100)
    ax.set_xlim(xmin, 0.115 if have_II else 0.085)
    ax.set_xticks([t for t in (-0.20, -0.15, -0.10, -0.05, 0) if t >= xmin])
    who = " and ".join(n for _, _, n, _ in diffs)
    ax.set_xlabel(f"Change in AUROC, {who} minus 12-lead\n(pooled test set, mean over seeds, 95% bootstrap CI)")
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    if len(diffs) > 1:
        for _, _, name, c in diffs:
            ax.plot([], [], "o-", color=c, lw=2, ms=5.5, label=name)
        ax.legend(frameon=False, loc="lower left", fontsize=8, bbox_to_anchor=(0.0, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig("fig1_single_lead_loss.png", dpi=300, bbox_inches="tight")
    cols = ["n_pos"] + [c for k, _, _ in SERIES if k in p for c in (k, f"{k}_sd")]
    cols += [c for col, ci, _, _ in diffs for c in (col, f"{ci}_lo", f"{ci}_hi")]
    if "d_II_I" in p:
        cols += ["d_II_I", "dIII_lo", "dIII_hi"]
    out = p.loc[[l for _, l in rows], cols]
    out.insert(0, "group", [g for g, _ in rows])
    out.round(4).to_csv("table1_pooled.csv")


def fig2(r):
    series = [x for x in SERIES if x[0] in r]
    rows = []
    for d, nice in DS:
        a = r[(r.split == "pooled") & (r.test_set == d)].set_index("label")
        b = r[(r.split == f"holdout_{d}") & (r.test_set == d)].set_index("label")
        c = a.index.intersection(b.index)
        for inp, name, _ in series:
            rows.append(dict(database=nice, input=name, n_labels=len(c),
                             seen=a.loc[c, inp].mean(), unseen=b.loc[c, inp].mean()))
    t = pd.DataFrame(rows); t["change"] = t.unseen - t.seen
    t.round(4).to_csv("table2_generalisation.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    dxs = np.linspace(-0.08, 0.08, len(series))
    for i, (d, nice) in enumerate(DS):
        sub = [t[(t.database == nice) & (t.input == n)].iloc[0] for _, n, _ in series]
        yl = spread([s.seen for s in sub], 0.011)
        yr = spread([s.unseen for s in sub], 0.011)
        for k, ((_, n, col), s, dx) in enumerate(zip(series, sub, dxs)):
            x0, x1 = i * 2.7 + dx, i * 2.7 + 1 + dx
            ax.plot([x0, x1], [s.seen, s.unseen], color=col, lw=2)
            ax.plot([x0, x1], [s.seen, s.unseen], "o", ms=6.5, color=col, mec=SURF, mew=1.5, zorder=3)
            ax.text(i * 2.7 + 1 + 0.2, yr[k], f"{s.unseen:.3f}", va="center", fontsize=7, color=INK2)
            ax.text(i * 2.7 - 0.2, yl[k], f"{s.seen:.3f}", va="center", ha="right", fontsize=7, color=INK2)
        ax.text(i * 2.7 + 0.5, 1.003, f"{nice}\n({int(sub[0].n_labels)} labels)", ha="center",
                va="bottom", fontsize=8.5, color=INK, fontweight="bold")
    ax.set_xticks([i * 2.7 + k for i in range(3) for k in (0, 1)])
    ax.set_xticklabels(["seen", "unseen"] * 3, fontsize=8)
    ax.set_xlim(-0.85, 2 * 2.7 + 1.85)
    lo = np.floor((t[["seen", "unseen"]].values.min() - 0.01) * 40) / 40
    ax.set_ylim(min(0.80, lo), 1.0)
    ax.set_ylabel("Macro AUROC on that database")
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for _, n, col in series:
        ax.plot([], [], "o-", color=col, lw=2, label=n)
    ax.legend(frameon=False, loc="lower left", fontsize=8, ncol=len(series))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig("fig2_unseen_hospital.png", dpi=300, bbox_inches="tight")
    return t


if __name__ == "__main__":
    r = pd.read_csv("agg_per_label.csv")
    fig1(r)
    print(fig2(r).round(3).to_string(index=False))
    print("saved fig1_single_lead_loss.png, fig2_unseen_hospital.png, table1_pooled.csv, table2_generalisation.csv")
