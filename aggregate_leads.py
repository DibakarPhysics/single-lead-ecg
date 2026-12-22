#!/usr/bin/env python3
"""
aggregate_leads.py
Combine every single-lead model with the 12-lead model over seeds
(ml_seed1 ... ml_seed5), for every split, test set and label.

  python aggregate_leads.py                 # all ml_seed* folders here
  python aggregate_leads.py --boot 1000
  python aggregate_leads.py --pattern "ml_cnnlstm_seed*" --prefix cnnlstm_   # another architecture

Inputs used (when present in every seed of a split):
  clin12 (12-lead), and the 12 single leads
  I = clinI, II = clinII, III, aVR, aVL, aVF, V1 ... V6 = lead_<name>

For each (split, test set, label, lead):
  AUROC, AUROC_sd   mean and SD over seeds
  d_vs12  [lo, hi]  lead minus 12-lead
  d_vsI   [lo, hi]  lead minus Lead I (the wrist-device lead)
Differences are means over seeds; 95% CIs come from a patient-level bootstrap
of the seed-averaged AUROC, with the same resamples for every model, so any
two leads are compared on identical resamples.

Writes
  agg_leads_long.csv     one row per split x test set x label x lead
  agg_leads_summary.csv  macro AUROC per split x test set x lead
  best_lead_per_label.csv  pooled test set: best single lead per label
"""
import argparse
import glob
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

LEAD_ORDER = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FOLDER = {"12-lead": "clin12", "I": "clinI", "II": "clinII"}
FOLDER.update({l: f"lead_{l}" for l in LEAD_ORDER if l not in ("I", "II")})
INPUTS = ["12-lead"] + LEAD_ORDER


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
    below = np.cumsum(wn, axis=1) - wn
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
    ap.add_argument("--pattern", default="ml_seed*", help="seed folders to read (default: the ResNet runs)")
    ap.add_argument("--prefix", default="", help="prefix for the output file names")
    a = ap.parse_args()

    seeds = sorted(glob.glob(os.path.join(a.root, a.pattern)))
    splits = sorted({os.path.basename(p) for s in seeds for p in glob.glob(os.path.join(s, "*"))
                     if os.path.isdir(p)})
    rng = np.random.default_rng(0)
    rows = []
    t0 = time.time()
    for sp in splits:
        have = lambda s, i: os.path.exists(os.path.join(s, sp, FOLDER[i], "test_preds.npz"))
        use = [s for s in seeds if have(s, "12-lead")]
        if not use:
            continue
        inputs = [i for i in INPUTS if all(have(s, i) for s in use)]
        if len(inputs) < 2:
            continue
        missing = [i for i in INPUTS if i not in inputs]
        print(f"{sp}: {len(use)} seeds, {len(inputs) - 1} single leads"
              + (f"  (not in every seed, left out: {missing})" if missing else ""), flush=True)
        runs = {(s, i): load(os.path.join(s, sp, FOLDER[i], "test_preds.npz")) for s in use for i in inputs}
        ref = runs[(use[0], "12-lead")]
        keys = ref["keys"]
        labels = [l for l in ref["labels"] if all(l in r["labels"] for r in runs.values())]
        P = {}
        for (s, i), r in runs.items():
            pos = {k: j for j, k in enumerate(r["keys"])}
            idx = np.array([pos[k] for k in keys])
            P[(s, i)] = r["p"][idx][:, [r["labels"].index(l) for l in labels]]
        Y = ref["y"][:, [ref["labels"].index(l) for l in labels]]
        DS, PT = ref["ds"], ref["pt"]
        del runs

        for grp in ["all"] + sorted(np.unique(DS)):
            if grp == "all" and sp.startswith("holdout"):
                continue                      # identical to the held-out database rows
            m = np.ones(len(DS), bool) if grp == "all" else DS == grp
            yg, ptg = Y[m], PT[m]
            uniq, inv = np.unique(ptg, return_inverse=True)
            Wb = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)),
                                 size=a.boot).astype(np.float32)[:, inv]
            for j, L in enumerate(labels):
                y = yg[:, j]
                npos, nneg = int((y == 1).sum()), int((y == 0).sum())
                if npos < a.min_pos or nneg < a.min_pos:
                    continue
                A, B = {}, {}
                for i in inputs:
                    A[i] = np.array([auroc(y, P[(s, i)][m][:, j]) for s in use])
                    B[i] = np.mean([wauroc(y, P[(s, i)][m][:, j], Wb) for s in use], axis=0)
                for i in inputs:
                    row = dict(split=sp, test_set=grp, label=L, n_pos=npos, n_seeds=len(use),
                               lead=i, AUROC=A[i].mean(),
                               AUROC_sd=A[i].std(ddof=1) if len(use) > 1 else np.nan)
                    if i != "12-lead":
                        d = B[i] - B["12-lead"]
                        row.update(d_vs12=(A[i] - A["12-lead"]).mean(),
                                   d_vs12_lo=np.nanpercentile(d, 2.5), d_vs12_hi=np.nanpercentile(d, 97.5))
                        if i != "I" and "I" in B:
                            d = B[i] - B["I"]
                            row.update(d_vsI=(A[i] - A["I"]).mean(),
                                       d_vsI_lo=np.nanpercentile(d, 2.5), d_vsI_hi=np.nanpercentile(d, 97.5))
                    rows.append(row)
            print(f"  {sp} / {grp}: done  ({time.time() - t0:.0f} s)", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(a.root, f"{a.prefix}agg_leads_long.csv"), index=False)

    summ = (res.groupby(["split", "test_set", "lead"], sort=False)
               .agg(n_labels=("label", "size"), macro_AUROC=("AUROC", "mean"),
                    macro_d_vs12=("d_vs12", "mean"),
                    n_sig_worse_than_12=("d_vs12_hi", lambda c: int((c < 0).sum())))
               .reset_index())
    summ.to_csv(os.path.join(a.root, f"{a.prefix}agg_leads_summary.csv"), index=False)

    p = res[(res.split == "pooled") & (res.test_set == "all") & (res.lead != "12-lead")]
    if "d_vsI" not in res:
        res["d_vsI"] = res["d_vsI_lo"] = res["d_vsI_hi"] = np.nan
        p = res[(res.split == "pooled") & (res.test_set == "all") & (res.lead != "12-lead")]
    best = (p.sort_values("AUROC", ascending=False).groupby("label", sort=False).head(1)
              .merge(res[(res.split == "pooled") & (res.test_set == "all") & (res.lead == "12-lead")]
                     [["label", "AUROC"]].rename(columns={"AUROC": "AUROC_12lead"}), on="label")
              .merge(p[p.lead == "I"][["label", "AUROC"]].rename(columns={"AUROC": "AUROC_leadI"}), on="label"))
    best = best[["label", "n_pos", "lead", "AUROC", "AUROC_12lead", "AUROC_leadI", "d_vs12", "d_vs12_lo",
                 "d_vs12_hi", "d_vsI", "d_vsI_lo", "d_vsI_hi"]].rename(columns={"lead": "best_lead"})
    best.to_csv(os.path.join(a.root, f"{a.prefix}best_lead_per_label.csv"), index=False)

    pd.set_option("display.width", 220)
    pool = summ[(summ.split == "pooled") & (summ.test_set == "all")]
    print("\nPooled test set, macro AUROC by input:")
    print(pool[["lead", "n_labels", "macro_AUROC", "macro_d_vs12", "n_sig_worse_than_12"]]
          .round(3).to_string(index=False))
    print("\nBest single lead per label (pooled test set):")
    print(best.round(3).to_string(index=False))
    print(f"\nsaved {a.prefix}agg_leads_long.csv, {a.prefix}agg_leads_summary.csv, "
          f"{a.prefix}best_lead_per_label.csv")


if __name__ == "__main__":
    main()
