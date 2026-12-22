#!/usr/bin/env python3
"""
aggregate_multilabel.py
Combine train_multilabel.py results over seeds (ml_seed1, ml_seed2, ...).

  python aggregate_multilabel.py                 # all ml_seed* folders here
  python aggregate_multilabel.py --root . --boot 1000

For every split (pooled, holdout_*), test set and label, from the saved
test predictions:
  AUROC_12 / AUROC_I / AUROC_II : mean and SD over seeds
  d_lead   (d_lo, d_hi)     : Lead I  minus 12-lead
  d_leadII (dII_lo, dII_hi) : Lead II minus 12-lead     (if Lead II runs exist)
  d_II_I   (dIII_lo, dIII_hi): Lead II minus Lead I     (if Lead II runs exist)
  Differences are means over seeds; 95% CIs come from a patient-level
  bootstrap of the seed-averaged difference (same resamples for every model).
Only (split, input) pairs present in every seed are used; a seed missing a
model is dropped for that split and reported.

Writes  agg_per_label.csv, agg_summary.csv
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata

INPUTS = ("clin12", "clinI")          # required
OPTIONAL = ("clinII",)                # used when present in every seed of a split
SHORT = {"clin12": "12", "clinI": "I", "clinII": "II"}
PAIRS = [("clinI", "clin12", "d_lead", "d"), ("clinII", "clin12", "d_leadII", "dII"),
         ("clinII", "clinI", "d_II_I", "dIII")]
NICE = {"ptbxl": "PTB-XL", "chapman": "Chapman", "cpsc": "CPSC"}


def auroc(y, p):
    keep = y >= 0
    y, p = y[keep], p[keep]
    n1 = int((y == 1).sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def wauroc(y, p, W):
    """AUROC for each row of record weights W (bootstrap counts); y = -1 ignored."""
    keep = y >= 0
    y, p, W = y[keep], p[keep], W[:, keep]
    o = np.argsort(p, kind="mergesort")
    pos = (y[o] == 1).astype(np.float32)
    Wo = W[:, o]
    wn = Wo * (1 - pos)
    below = np.cumsum(wn, axis=1) - wn          # negative weight strictly below
    num = (Wo * pos * below).sum(1)
    den = (Wo * pos).sum(1) * wn.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def load(path):
    d = np.load(path, allow_pickle=True)
    return dict(keys=d["keys"], ds=d["dataset"], pt=d["patient"], y=d["y"], p=d["p"],
                labels=list(d["labels"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--min-pos", type=int, default=20)
    a = ap.parse_args()

    seeds = sorted(glob.glob(os.path.join(a.root, "ml_seed*")))
    splits = sorted({os.path.basename(p) for s in seeds for p in glob.glob(os.path.join(s, "*"))
                     if os.path.isdir(p)})
    rng = np.random.default_rng(0)
    rows = []
    for sp in splits:
        use = [s for s in seeds if all(os.path.exists(os.path.join(s, sp, i, "test_preds.npz"))
                                       for i in INPUTS)]
        skipped = sorted(set(seeds) - set(use))
        if not use:
            continue
        inputs = list(INPUTS) + [o for o in OPTIONAL
                                 if all(os.path.exists(os.path.join(s, sp, o, "test_preds.npz")) for s in use)]
        print(f"{sp}: seeds {[os.path.basename(s) for s in use]}"
              + (f"  (incomplete, left out: {[os.path.basename(s) for s in skipped]})" if skipped else ""))
        runs = {(s, i): load(os.path.join(s, sp, i, "test_preds.npz")) for s in use for i in inputs}
        ref = runs[(use[0], INPUTS[0])]
        keys = ref["keys"]
        labels = [l for l in ref["labels"] if all(l in r["labels"] for r in runs.values())]
        # align all runs to the same record order and label order
        P = {}
        for (s, i), r in runs.items():
            pos = {k: j for j, k in enumerate(r["keys"])}
            idx = np.array([pos[k] for k in keys])
            P[(s, i)] = r["p"][idx][:, [r["labels"].index(l) for l in labels]]
        Y = ref["y"][:, [ref["labels"].index(l) for l in labels]]
        DS, PT = ref["ds"], ref["pt"]

        for grp in ["all"] + sorted(np.unique(DS)):
            m = np.ones(len(DS), bool) if grp == "all" else DS == grp
            yg, ptg = Y[m], PT[m]
            uniq, inv = np.unique(ptg, return_inverse=True)
            # patient-level bootstrap as record weights (same resamples for all models)
            Wb = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)),
                                 size=a.boot).astype(np.float32)[:, inv]
            for j, L in enumerate(labels):
                y = yg[:, j]
                npos, nneg = int((y == 1).sum()), int((y == 0).sum())
                if npos < a.min_pos or nneg < a.min_pos:
                    continue
                row = dict(split=sp, test_set=grp, label=L, n_pos=npos, n_seeds=len(use))
                A = {}
                for i in inputs:
                    A[i] = np.array([auroc(y, P[(s, i)][m][:, j]) for s in use])
                    row[f"AUROC_{SHORT[i]}"] = A[i].mean()
                    row[f"AUROC_{SHORT[i]}_sd"] = A[i].std(ddof=1) if len(use) > 1 else np.nan
                for x, b, name, ci in PAIRS:
                    if x not in inputs or b not in inputs:
                        continue
                    d = np.zeros(a.boot)
                    for s in use:
                        d += wauroc(y, P[(s, x)][m][:, j], Wb) - wauroc(y, P[(s, b)][m][:, j], Wb)
                    d /= len(use)
                    row[name] = (A[x] - A[b]).mean()
                    row[f"{ci}_lo"] = np.nanpercentile(d, 2.5)
                    row[f"{ci}_hi"] = np.nanpercentile(d, 97.5)
                rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(a.root, "agg_per_label.csv"), index=False)
    agg = dict(n_labels=("label", "size"))
    for c in ("AUROC_12", "AUROC_I", "AUROC_II", "d_lead", "d_leadII", "d_II_I"):
        if c in res:
            agg[c] = (c, "mean")
    for name, ci in (("I_sig_worse", "d"), ("II_sig_worse", "dII")):
        if f"{ci}_hi" in res:
            agg[name] = (f"{ci}_hi", lambda c: int((c < 0).sum()))
    summ = res.groupby(["split", "test_set"]).agg(**agg).reset_index()
    summ.to_csv(os.path.join(a.root, "agg_summary.csv"), index=False)
    pd.set_option("display.width", 200)
    print("\nMacro AUROC (mean over labels; each label averaged over seeds)")
    print(summ.round(3).to_string(index=False))
    print("\nsaved agg_per_label.csv, agg_summary.csv")


if __name__ == "__main__":
    main()
