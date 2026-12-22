#!/usr/bin/env python3
"""
compare_arch.py  -  do the single-lead findings hold for other architectures?

Run after aggregate_leads.py has been run for each architecture:
  python aggregate_leads.py                                         # ResNet (main)
  python aggregate_leads.py --pattern "ml_cnnlstm_seed*"   --prefix cnnlstm_
  python aggregate_leads.py --pattern "ml_inception_seed*" --prefix inception_
  python compare_arch.py

Uses the pooled test set and the leads trained for every architecture.
Writes
  table5_arch_comparison.csv  per label x lead x architecture: AUROC, change vs 12-lead (95% CI)
  table6_arch_claims.csv      each main claim of the paper, checked per architecture
  fig5_arch_robustness.png    change vs 12-lead, one panel per architecture
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle
from scipy.stats import spearmanr

ARCHS = [("resnet", "", "1D ResNet"), ("cnnlstm", "cnnlstm_", "CNN-LSTM"),
         ("inception", "inception_", "Inception1D")]
LEAD_ORDER = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
GROUPS = [("Rhythm", ["AF", "AFX", "AFL", "SB", "STACH", "SA", "SR", "NORM"]),
          ("Ectopy / AV block", ["PAC", "PVC", "IAVB"]),
          ("Conduction", ["RBBB", "LBBB", "IRBBB"]),
          ("Hypertrophy / ischaemia", ["LVH", "STD", "STE", "MI"])]
RED, NEUTRAL, BLUE = "#d03b3b", "#f0efec", "#2a78d6"
INK, INK2, MUTED, SURF = "#0b0b0b", "#52514e", "#898781", "#fcfcfb"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "savefig.facecolor": SURF, "xtick.color": INK2,
                     "ytick.color": INK})


def load():
    tabs = {}
    for key, pre, name in ARCHS:
        f = f"{pre}agg_leads_long.csv"
        if not os.path.exists(f):
            print(f"missing {f} -- {name} left out")
            continue
        r = pd.read_csv(f)
        tabs[key] = r[(r.split == "pooled") & (r.test_set == "all")].copy()
    if len(tabs) < 2:
        raise SystemExit("need at least two architectures")
    leads = [l for l in LEAD_ORDER if all(l in set(t.lead) for t in tabs.values())]
    return tabs, leads


def claims(tabs, leads):
    """Each main claim, checked separately for every architecture."""
    def best(t, lab):
        s = t[(t.label == lab) & t.lead.isin(leads)].set_index("lead").AUROC
        return s.idxmax()

    def d12(t, lab, lead):
        x = t[(t.label == lab) & (t.lead == lead)].iloc[0]
        return x.d_vs12, x.d_vs12_lo, x.d_vs12_hi

    rows = []
    for key, _, name in ARCHS:
        if key not in tabs:
            continue
        t = tabs[key]
        def add(claim, ok, detail):
            rows.append(dict(architecture=name, claim=claim, holds=bool(ok), detail=detail))
        # rhythm preserved by every single lead
        rh = t[t.label.isin(["AF", "AFX", "SB", "STACH"]) & t.lead.isin(leads)]
        add("Rhythm (AF, AFX, SB, STACH): every lead within 0.005 of 12-lead",
            rh.d_vs12.min() >= -0.005, f"worst change {rh.d_vs12.min():+.3f}")
        for lab, lead in (("RBBB", "V1"), ("IRBBB", "V1"), ("LVH", "V5"), ("STD", "V5"),
                          ("STE", "V2"), ("MI", "V2")):
            if lead not in leads:
                continue
            b = best(t, lab)
            d, lo, hi = d12(t, lab, lead)
            add(f"{lab}: {lead} is the best of the tested single leads", b == lead,
                f"best = {b}; {lead} vs 12-lead {d:+.3f} ({lo:+.3f}, {hi:+.3f})")
        if "V1" in leads:
            d, lo, hi = d12(t, "IRBBB", "V1")
            add("IRBBB: V1 not significantly worse than 12-lead", hi >= 0, f"{d:+.3f} ({lo:+.3f}, {hi:+.3f})")
        if "V5" in leads:
            d, lo, hi = d12(t, "LVH", "V5")
            add("LVH: V5 not significantly worse than 12-lead", hi >= 0, f"{d:+.3f} ({lo:+.3f}, {hi:+.3f})")
        mi = t[(t.label == "MI") & t.lead.isin(leads)]
        add("MI: every single lead significantly worse than 12-lead", (mi.d_vs12_hi < 0).all(),
            f"smallest loss {mi.d_vs12.max():+.3f}")
        if "I" in leads:
            nb = [lab for lab in t.label.unique() if best(t, lab) == "I"]
            add("Lead I is not the best lead for any label (among tested leads)", len(nb) == 0,
                "best for: " + (", ".join(nb) if nb else "none"))
    return pd.DataFrame(rows)


def figure(tabs, leads):
    labs = [l for _, ls in GROUPS for l in ls if all(l in set(t.label) for t in tabs.values())]
    keys = [k for k, _, _ in ARCHS if k in tabs]
    names = {k: n for k, _, n in ARCHS}
    lim = 0.10
    cmap = LinearSegmentedColormap.from_list("div", [RED, NEUTRAL, BLUE])
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    fig, axes = plt.subplots(1, len(keys), figsize=(3.0 + 2.4 * len(keys), 0.30 * len(labs) + 1.6),
                             sharey=True)
    for ax, k in zip(np.atleast_1d(axes), keys):
        t = tabs[k]
        M = t[t.lead.isin(leads)].pivot(index="label", columns="lead", values="d_vs12").loc[labs, leads].to_numpy()
        for r_, lab in enumerate(labs):
            b = int(np.nanargmax(M[r_]))
            for c in range(len(leads)):
                v = M[r_, c]
                ax.add_patch(Rectangle((c, r_), 0.95, 0.9, color=cmap(norm(np.clip(v, -lim, lim)))))
                ax.text(c + 0.47, r_ + 0.46, f"{v:+.3f}".replace("0.", "."), ha="center", va="center",
                        fontsize=5.6, color="#ffffff" if abs(v) > 0.06 else INK,
                        fontweight="bold" if c == b else "normal")
            ax.add_patch(Rectangle((b - 0.02, r_ - 0.03), 0.99, 0.96, fill=False, ec=INK, lw=1.2))
        ax.set_xlim(-0.1, len(leads)); ax.set_ylim(len(labs), -0.1)
        ax.set_xticks([c + 0.47 for c in range(len(leads))]); ax.set_xticklabels(leads, fontsize=7.5)
        ax.xaxis.tick_top()
        ax.set_title(names[k], fontsize=9, color=INK, pad=18)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_yticks([r_ + 0.46 for r_ in range(len(labs))]); ax0.set_yticklabels(labs, fontsize=7.5)
    fig.text(0.5, 0.01, "Change in AUROC vs 12-lead, pooled test set (mean of 5 seeds); outlined = best of the tested leads",
             ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig("fig5_arch_robustness.png", dpi=300, bbox_inches="tight")


def main():
    tabs, leads = load()
    print("architectures:", ", ".join(n for k, _, n in ARCHS if k in tabs), "| leads:", ", ".join(leads))
    rows = []
    for k, _, n in ARCHS:
        if k in tabs:
            t = tabs[k][tabs[k].lead.isin(["12-lead"] + leads)].copy()
            t.insert(0, "architecture", n)
            rows.append(t)
    allt = pd.concat(rows)
    cols = ["architecture", "label", "lead", "n_pos", "AUROC", "AUROC_sd", "d_vs12", "d_vs12_lo", "d_vs12_hi"]
    allt[cols].round(4).to_csv("table5_arch_comparison.csv", index=False)

    print("\nMacro AUROC, pooled test set:")
    print(allt.pivot_table(index="lead", columns="architecture", values="AUROC", aggfunc="mean")
              .loc[["12-lead"] + leads].round(3).to_string())

    # agreement of the lead pattern between architectures
    keys = [k for k, _, _ in ARCHS if k in tabs]
    names = {k: n for k, _, n in ARCHS}
    piv = {k: tabs[k][tabs[k].lead.isin(leads)].pivot(index="label", columns="lead", values="d_vs12")
           for k in keys}
    labs = sorted(set.intersection(*[set(p.index) for p in piv.values()]))
    print("\nAgreement between architectures (change vs 12-lead, all label x lead cells):")
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a = piv[keys[i]].loc[labs, leads].to_numpy().ravel()
            b = piv[keys[j]].loc[labs, leads].to_numpy().ravel()
            rho = spearmanr(a, b).correlation
            same = sum(piv[keys[i]].loc[l, leads].idxmax() == piv[keys[j]].loc[l, leads].idxmax() for l in labs)
            print(f"  {names[keys[i]]} vs {names[keys[j]]}: Spearman rho = {rho:.2f}; "
                  f"same best lead for {same} of {len(labs)} labels")

    c = claims(tabs, leads)
    c.to_csv("table6_arch_claims.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 80)
    print("\nMain claims, checked per architecture:")
    print(c.to_string(index=False))
    figure(tabs, leads)
    print("\nsaved table5_arch_comparison.csv, table6_arch_claims.csv, fig5_arch_robustness.png")


if __name__ == "__main__":
    main()
