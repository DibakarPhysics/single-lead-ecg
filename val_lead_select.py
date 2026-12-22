#!/usr/bin/env python3
"""
val_lead_select.py
Choose the best single lead per label on the VALIDATION set (fold 9),
then report that lead on the TEST set (fold 10). No training.

Also gives sensitivity and specificity at a threshold fixed on the
validation set (Youden J), for a few key labels and inputs.

Run from ~/ecg/ecg_data (the folder with data_12lead/, build_12lead.py,
train_multilabel.py, ml_seed1..5/ and agg_leads_long.csv):

  python val_lead_select.py
  python val_lead_select.py --seeds "ml_seed*" --threads 16

Steps
  1. For every pooled model (13 inputs x 5 seeds) load best.pt, predict
     fold 9, save ml_seedN/pooled/<input>/val_preds.npz (skipped if it
     already exists, so a stopped job can simply be restarted).
  2. Per label: mean validation AUROC over seeds for each of the 12 single
     leads; the highest is the validation-chosen lead.
  3. Join that lead's TEST results from agg_leads_long.csv (mean AUROC and
     the patient-level bootstrap CI against 12 leads, already computed),
     and compare with the test-chosen lead in best_lead_per_label.csv.
  4. Threshold per seed = Youden J on fold 9; sensitivity/specificity on
     fold 10 from test_preds.npz; mean and SD over seeds.

Outputs (in the current folder)
  val_lead_auroc.csv          validation AUROC, every lead x label
  best_lead_val_selected.csv  main table: val-chosen lead and its test result
  sens_spec_fixed_threshold.csv
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import torch
from scipy.signal import resample_poly

from build_12lead import load_unified
from train_multilabel import ResNet1D, auroc

try:
    from build_12lead import LEADS
except ImportError:
    LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
LEADS = list(LEADS)


LEAD_IDX = {str(l).lower(): i for i, l in enumerate(LEADS)}   # case-insensitive (aVR / AVR)


def folder_to_lead(f):
    """Model folder name -> (lead name used in agg_leads_long.csv, channel index or None)."""
    if f == "clin12":
        return "12-lead", None
    if f == "clinI":
        return "I", LEAD_IDX["i"]
    if f == "clinII":
        return "II", LEAD_IDX["ii"]
    if f.startswith("lead_") and f[5:].lower() in LEAD_IDX:
        return f[5:], LEAD_IDX[f[5:].lower()]
    return None, None


def prep(x, fs_in, fs_out):
    """Same preprocessing as train_multilabel.ECGSet: resample, median, std."""
    x = np.asarray(x, dtype=np.float64)
    if fs_in != fs_out:
        g = np.gcd(fs_in, fs_out)
        x = resample_poly(x, fs_out // g, fs_in // g, axis=-1)
    x = x - np.median(x, axis=-1, keepdims=True)
    return (x / (x.std(axis=-1, keepdims=True) + 0.01)).astype(np.float32)


@torch.no_grad()
def predict(model, X, batch=256):
    out = []
    for i in range(0, len(X), batch):
        out.append(torch.sigmoid(model(torch.from_numpy(X[i:i + batch]))).numpy())
    return np.concatenate(out)


def youden(y, p):
    keep = y >= 0
    y, p = y[keep], p[keep]
    if (y == 1).sum() == 0 or (y == 0).sum() == 0:
        return np.nan
    t = np.unique(p)
    if len(t) > 2000:
        t = np.quantile(p, np.linspace(0, 1, 2001))
    pos, neg = p[y == 1], p[y == 0]
    sens = (pos[None, :] >= t[:, None]).mean(1)
    spec = (neg[None, :] < t[:, None]).mean(1)
    return float(t[np.argmax(sens + spec - 1)])


def sens_spec(y, p, t):
    keep = y >= 0
    y, p = y[keep], p[keep]
    return float((p[y == 1] >= t).mean()), float((p[y == 0] < t).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data_12lead")
    ap.add_argument("--seeds", default="ml_seed*", help="glob for the seed folders")
    ap.add_argument("--agg", default="agg_leads_long.csv")
    ap.add_argument("--test-best", default="best_lead_per_label.csv")
    ap.add_argument("--min-pos", type=int, default=20)
    ap.add_argument("--key-labels", nargs="+", default=["AF", "RBBB", "IRBBB", "LVH", "STE", "MI"])
    ap.add_argument("--threads", type=int, default=int(os.environ.get("NCPUS", 8)))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    # ---------------------------------------------------------- models
    runs = []                                  # (seed_dir, folder, lead, chan, run_dir)
    for sd in sorted(glob.glob(a.seeds)):
        for d in sorted(glob.glob(os.path.join(sd, "pooled", "*"))):
            f = os.path.basename(d)
            lead, chan = folder_to_lead(f)
            if lead is None or not os.path.exists(os.path.join(d, "best.pt")):
                continue
            arch = json.load(open(os.path.join(d, "run.json"))).get("arch", "resnet")
            if arch != "resnet":
                continue
            runs.append((sd, f, lead, chan, d))
    if not runs:
        raise SystemExit(f"no pooled ResNet models found under {a.seeds}/pooled/")
    n_seed = len({r[0] for r in runs})
    print(f"found {len(runs)} pooled models ({n_seed} seeds)", flush=True)

    # ---------------------------------------------- step 1: val predictions
    todo = [r for r in runs if not os.path.exists(os.path.join(r[4], "val_preds.npz"))]
    if todo:
        meta, arrays = load_unified(a.data, datasets=None, only_ok=True, drop_flat=True)
        va = meta[meta.fold == 9].reset_index(drop=True)
        fs_in = int(json.load(open(os.path.join(a.data, "labels.json")))["fs"])
        print(f"validation set: {len(va)} ECGs; loading signals ...", flush=True)
        raw = np.stack([np.asarray(arrays[d][i], dtype=np.float32)
                        for d, i in zip(va["dataset"], va["array_idx"])])
        keys = (va["dataset"] + ":" + va["record_id"]).to_numpy()
        cache = {}
        for sd, f, lead, chan, d in sorted(todo, key=lambda r: r[1]):
            run = json.load(open(os.path.join(d, "run.json")))
            labels, fs = run["labels"], int(run.get("fs", 250))
            ck = (f, fs)
            if ck not in cache:
                cache.clear()
                x = raw if chan is None else raw[:, chan:chan + 1]
                cache[ck] = prep(x, fs_in, fs)
            X = cache[ck]
            m = ResNet1D(X.shape[1], len(labels))
            m.load_state_dict(torch.load(os.path.join(d, "best.pt"), map_location="cpu"))
            m.eval()
            P = predict(m, X)
            np.savez_compressed(os.path.join(d, "val_preds.npz"), keys=keys,
                                dataset=va["dataset"].to_numpy(),
                                patient=va["patient_id"].to_numpy(),
                                y=va[labels].to_numpy(np.float32), p=P, labels=np.array(labels))
            print(f"  {d}: done", flush=True)
    else:
        print("all val_preds.npz already present", flush=True)

    # ------------------------------------------- step 2: val AUROC per lead
    rows = []
    for sd, f, lead, chan, d in runs:
        v = np.load(os.path.join(d, "val_preds.npz"), allow_pickle=True)
        for j, L in enumerate(v["labels"]):
            y = v["y"][:, j]
            if (y == 1).sum() < a.min_pos or (y == 0).sum() < a.min_pos:
                continue
            rows.append(dict(seed=sd, lead=lead, label=str(L), n_pos_val=int((y == 1).sum()),
                             val_AUROC=auroc(y, v["p"][:, j])))
    vl = pd.DataFrame(rows)
    va_m = (vl.groupby(["label", "lead"])
              .agg(val_AUROC=("val_AUROC", "mean"), val_SD=("val_AUROC", "std"),
                   n_seeds=("seed", "nunique"), n_pos_val=("n_pos_val", "first"))
              .reset_index())
    va_m.to_csv("val_lead_auroc.csv", index=False)

    single = va_m[va_m.lead != "12-lead"].sort_values("val_AUROC", ascending=False)
    pick = single.groupby("label", sort=False).head(1)
    second = single.groupby("label", sort=False).nth(1)[["label", "lead", "val_AUROC"]]
    pick = pick.merge(second.rename(columns={"lead": "val_2nd_lead", "val_AUROC": "val_2nd_AUROC"}),
                      on="label", how="left")
    pick = pick.rename(columns={"lead": "val_best_lead", "val_AUROC": "val_best_AUROC"})

    # ------------------------------------------- step 3: test results of that lead
    agg = pd.read_csv(a.agg)
    agg = agg[(agg.split == "pooled") & (agg.test_set == "all")]
    keep = ["label", "lead", "n_pos", "AUROC", "d_vs12", "d_vs12_lo", "d_vs12_hi"]
    keep = [c for c in keep if c in agg.columns]
    t = agg[keep].rename(columns={"lead": "val_best_lead", "AUROC": "test_AUROC",
                                  "n_pos": "n_pos_test"})
    out = pick.merge(t, on=["label", "val_best_lead"], how="left")
    t12 = agg[agg.lead == "12-lead"][["label", "AUROC"]].rename(columns={"AUROC": "test_AUROC_12lead"})
    out = out.merge(t12, on="label", how="left")
    if {"d_vs12_lo", "d_vs12_hi"} <= set(out.columns):
        out["indistinguishable_from_12"] = (out.d_vs12_lo <= 0) & (out.d_vs12_hi >= 0)
    if os.path.exists(a.test_best):
        tb = pd.read_csv(a.test_best)[["label", "best_lead"]].rename(columns={"best_lead": "test_best_lead"})
        out = out.merge(tb, on="label", how="left")
        out["same_choice"] = out.val_best_lead == out.test_best_lead
    order = [c for c in ["label", "n_pos_val", "n_pos_test", "val_best_lead", "val_best_AUROC",
                         "val_2nd_lead", "val_2nd_AUROC", "test_best_lead", "same_choice",
                         "test_AUROC", "test_AUROC_12lead", "d_vs12", "d_vs12_lo", "d_vs12_hi",
                         "indistinguishable_from_12"] if c in out.columns]
    out = out[order]
    out.to_csv("best_lead_val_selected.csv", index=False)

    # ------------------------------------------- step 4: sens/spec at fixed threshold
    ss = []
    for L in a.key_labels:
        r = out[out.label == L]
        inputs = ["12-lead", "I", "II"] + ([r.val_best_lead.iloc[0]] if len(r) else [])
        for lead in dict.fromkeys(inputs):
            for sd, f, ld, chan, d in runs:
                if ld != lead:
                    continue
                v = np.load(os.path.join(d, "val_preds.npz"), allow_pickle=True)
                te = np.load(os.path.join(d, "test_preds.npz"), allow_pickle=True)
                if L not in list(v["labels"]) or L not in list(te["labels"]):
                    continue
                jv, jt = list(v["labels"]).index(L), list(te["labels"]).index(L)
                thr = youden(v["y"][:, jv], v["p"][:, jv])
                if np.isnan(thr):
                    continue
                se, sp = sens_spec(te["y"][:, jt], te["p"][:, jt], thr)
                ss.append(dict(label=L, lead=lead, seed=sd, threshold=thr, sens=se, spec=sp))
    ss = pd.DataFrame(ss)
    if len(ss):
        ss = (ss.groupby(["label", "lead"])
                .agg(threshold=("threshold", "mean"), sens=("sens", "mean"), sens_SD=("sens", "std"),
                     spec=("spec", "mean"), spec_SD=("spec", "std"), n_seeds=("seed", "nunique"))
                .reset_index())
        ss.to_csv("sens_spec_fixed_threshold.csv", index=False)

    # ---------------------------------------------------------- report
    pd.set_option("display.width", 240)
    print("\nBest single lead chosen on the VALIDATION set, reported on the TEST set:")
    print(out.round(3).to_string(index=False))
    if "same_choice" in out:
        print(f"\nsame lead as the test-set choice for {int(out.same_choice.sum())} of {len(out)} labels")
    if "indistinguishable_from_12" in out:
        print(f"val-chosen lead indistinguishable from 12 leads for "
              f"{int(out.indistinguishable_from_12.sum())} of {len(out)} labels")
    if len(ss):
        print("\nSensitivity / specificity on the test set at the validation Youden threshold:")
        print(ss.round(3).to_string(index=False))
    print("\nsaved val_lead_auroc.csv, best_lead_val_selected.csv, sens_spec_fixed_threshold.csv")


if __name__ == "__main__":
    main()
