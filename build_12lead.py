#!/usr/bin/env python3
"""
build_12lead.py
Unify PTB-XL (1.0.3), Chapman-Shaoxing/Ningbo (ecg-arrhythmia 1.0.0) and
CPSC 2018 (+ CPSC-Extra, from the PhysioNet 2020 Challenge) into one format.

Output (in --out):
  <dataset>_X.npy   (N, 12, L) array in mV, leads ordered as LEADS below,
                    written as a memmap so RAM use stays small
  <dataset>_meta.csv one row per record (same order as the array)
  all_meta.csv      all datasets concatenated, with 'dataset' and 'array_idx'
  labels.json       label list, lead order, fs, window length, code maps

Every record is: reordered to the 12 standard leads, resampled to --fs,
cropped/zero-padded to --seconds. Raw signal (no filtering) in mV.
Records that fail to read are kept as all-zero rows with ok=False.
Quality columns: n_missing_leads, n_flat_leads (lead std < 0.01 mV),
max_abs_mv, valid_len (samples before zero padding).

Lead I for single-lead work:  X[:, 0, :]   Lead II: X[:, 1, :]

Usage (run from ~/Documents/ECG_ML_UPDATED):
  python build_12lead.py --limit 200          # quick test run
  python build_12lead.py                      # full build
"""
import argparse
import ast
import glob
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from math import gcd
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import resample_poly

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF",
         "V1", "V2", "V3", "V4", "V5", "V6"]

LABELS = ["NORM", "SR", "AF", "AFL", "AFX", "SB", "STACH", "SA", "IAVB",
          "RBBB", "IRBBB", "LBBB", "PAC", "PVC", "LVH", "STD", "STE", "MI"]

# SNOMED CT codes (Chapman and CPSC headers, '#Dx:' line).
# Equivalent codes are merged as in the 2020 Challenge
# (RBBB/CRBBB, PAC/SVPB, PVC/VPB). Check against dx_mapping_*.csv.
SNOMED_MAP = {
    "SR":    {"426783006"},
    "AF":    {"164889003"},
    "AFL":   {"164890007"},
    "SB":    {"426177001"},
    "STACH": {"427084000"},
    "SA":    {"427393009"},
    "IAVB":  {"270492004"},
    "RBBB":  {"59118001", "713427006"},
    "IRBBB": {"713426002"},
    "LBBB":  {"164909002", "733534002"},
    "PAC":   {"284470004", "63593006"},
    "PVC":   {"427172004", "17338001"},
    "LVH":   {"164873001"},
    "STD":   {"429622005"},
    "STE":   {"164931005"},
    "MI":    {"164865005", "57054005"},
}
NSR_CODE = "426783006"
AFL_CODE = "164890007"
NINGBO_FIRST = 10647   # JS10647 onwards = Ningbo cohort
# Ningbo coded atrial fibrillation with the flutter code (no AF code at all;
# RR-irregularity of its "flutter" records resembles Chapman AF).
# --ningbo-afl unknown (default): AF and AFL = -1 for those records (mask them)
#              af     : treat them as AF (AF=1), AFL = -1
#              keep   : use the codes as given
# AFX = AF or flutter; reliable in every dataset.
# NORM for SNOMED datasets = sinus rhythm and no other diagnosis at all.

# PTB-XL SCP-ECG statement codes (ptbxl_database.csv, scp_codes column).
# MI = every statement with diagnostic_class == 'MI' (filled at runtime).
# NORM = the 'NORM' statement.
PTBXL_MAP = {
    "SR":    {"SR"},
    "AF":    {"AFIB"},
    "AFL":   {"AFLT"},
    "SB":    {"SBRAD"},
    "STACH": {"STACH"},
    "SA":    {"SARRH"},
    "IAVB":  {"1AVB"},
    "RBBB":  {"CRBBB"},
    "IRBBB": {"IRBBB"},
    "LBBB":  {"CLBBB"},
    "PAC":   {"PAC", "SVPB"},
    "PVC":   {"PVC"},
    "LVH":   {"LVH"},
    "STD":   {"STD_"},
    "STE":   {"STE_"},
}

GAIN_RE = re.compile(r"^([-+\d.eE]+)(?:\(([-+\d]+)\))?(?:/(\S+))?$")


# ----------------------------------------------------------------- reading
def read_header(hea_path):
    """Parse a WFDB header whose signal file is a MATLAB .mat (val array)."""
    with open(hea_path, errors="replace") as f:
        lines = [l.strip() for l in f if l.strip()]
    rec = lines[0].split()
    nsig = int(rec[1])
    fs = float(rec[2].split("/")[0].split("(")[0])
    sig_lines = [l for l in lines[1:] if not l.startswith("#")][:nsig]

    gains, bases, to_mv, names = [], [], [], []
    for i, l in enumerate(sig_lines):
        p = l.split()
        adc_zero = int(p[4]) if len(p) > 4 else 0
        m = GAIN_RE.match(p[2]) if len(p) > 2 else None
        gain = float(m.group(1)) if m else 200.0
        if gain == 0:
            gain = 200.0
        base = int(m.group(2)) if (m and m.group(2)) else adc_zero
        unit = (m.group(3) if (m and m.group(3)) else "mV").lower()
        gains.append(gain)
        bases.append(base)
        to_mv.append(1e-3 if unit in ("uv", "µv", "microvolt") else 1.0)
        names.append(" ".join(p[8:]) if len(p) > 8 else f"ch{i}")

    comments = {}
    for l in lines:
        if l.startswith("#") and ":" in l:
            k, v = l[1:].split(":", 1)
            comments[k.strip().lower()] = v.strip()

    mat_file = os.path.join(os.path.dirname(hea_path), sig_lines[0].split()[0])
    return dict(fs=fs, names=names, gains=np.array(gains), bases=np.array(bases),
                to_mv=np.array(to_mv), comments=comments, mat_file=mat_file)


def load_snomed_record(hea_path):
    h = read_header(hea_path)
    val = np.asarray(loadmat(h["mat_file"])["val"], dtype=np.float64)
    if val.shape[0] != len(h["names"]) and val.shape[1] == len(h["names"]):
        val = val.T
    sig = (val - h["bases"][:, None]) / h["gains"][:, None] * h["to_mv"][:, None]
    dx = [c.strip() for c in h["comments"].get("dx", "").split(",") if c.strip()]
    return sig, h["names"], h["fs"], dx, h["comments"]


def load_ptbxl_record(path_no_ext):
    import wfdb
    rec = wfdb.rdrecord(path_no_ext)
    return rec.p_signal.T, rec.sig_name, float(rec.fs)


# ------------------------------------------------------------ processing
def reorder(sig, names):
    names = [n.strip().upper() for n in names]
    out = np.zeros((len(LEADS), sig.shape[1]), np.float64)
    missing = 0
    for i, ld in enumerate(LEADS):
        if ld in names:
            out[i] = sig[names.index(ld)]
        else:
            missing += 1
    return out, missing


def fit_length(sig, fs_in, fs_out, L, crop):
    fi, fo = int(round(fs_in)), int(round(fs_out))
    if fi != fo:
        g = gcd(fi, fo)
        sig = resample_poly(sig, fo // g, fi // g, axis=1)
    n = sig.shape[1]
    out = np.zeros((sig.shape[0], L), np.float32)
    if n >= L:
        s = 0 if crop == "first" else (n - L) // 2
        out[:] = sig[:, s:s + L]
        return out, L
    out[:, :n] = sig
    return out, n


def work(task):
    kind, path, cfg = task
    try:
        if kind == "ptbxl":
            sig, names, fs = load_ptbxl_record(path)
            dx, com = None, {}
        else:
            sig, names, fs, dx, com = load_snomed_record(path)
        n_orig = sig.shape[1]
        sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
        sig, n_missing = reorder(sig, names)
        x, valid = fit_length(sig, fs, cfg["fs"], cfg["L"], cfg["crop"])
        std = x[:, :valid].std(axis=1)
        info = dict(ok=True, error="", fs_orig=fs, n_samples_orig=n_orig,
                    valid_len=valid, n_missing_leads=n_missing,
                    n_flat_leads=int((std < 0.01).sum()),
                    max_abs_mv=round(float(np.abs(x).max()), 3))
        if dx is not None:
            info.update(dx=",".join(dx), age=com.get("age", ""), sex=com.get("sex", ""))
        return x, info
    except Exception as e:  # keep going, flag the record
        return None, dict(ok=False, error=repr(e)[:200])


def run_pool(name, tasks, cfg, out_dir, dtype, workers):
    N = len(tasks)
    path = os.path.join(out_dir, f"{name}_X.npy")
    X = np.lib.format.open_memmap(path, mode="w+", dtype=dtype,
                                  shape=(N, len(LEADS), cfg["L"]))
    infos = [None] * N
    t0 = time.time()
    with Pool(workers) as pool:
        for i, (x, info) in enumerate(pool.imap(work, tasks, chunksize=32)):
            if x is not None:
                X[i] = x.astype(dtype)
            infos[i] = info
            if (i + 1) % 2000 == 0 or i + 1 == N:
                rate = (i + 1) / (time.time() - t0)
                print(f"  {name}: {i + 1}/{N}  ({rate:.0f} rec/s)", flush=True)
    X.flush()
    del X
    return infos


# ---------------------------------------------------------------- labels
def snomed_labels(dx_str, ningbo=False, ningbo_afl="unknown"):
    s = {c for c in str(dx_str).replace(";", ",").split(",") if c and c != "nan"}
    lab = {L: int(bool(SNOMED_MAP[L] & s)) for L in SNOMED_MAP}
    lab["NORM"] = int(s == {NSR_CODE})
    lab["AFX"] = int(lab["AF"] or lab["AFL"])
    if ningbo and AFL_CODE in s and ningbo_afl != "keep":
        lab["AF"] = -1 if ningbo_afl == "unknown" else 1
        lab["AFL"] = -1
    return lab


def is_ningbo(name, rid):
    m = re.search(r"(\d+)$", rid)
    return name == "chapman" and m is not None and int(m.group(1)) >= NINGBO_FIRST


def hash_fold(pid, k=10):
    return int(hashlib.md5(str(pid).encode()).hexdigest(), 16) % k + 1


def parse_age(a):
    try:
        a = float(a)
    except (TypeError, ValueError):
        return np.nan
    if np.isnan(a) or a < 0:
        return np.nan
    return min(a, 90.0)   # PTB-XL codes >89 as ~300; CPSC uses 92


def parse_sex(s):
    s = str(s).strip().lower()
    if s in ("m", "male", "0", "0.0"):
        return "M"
    if s in ("f", "female", "1", "1.0"):
        return "F"
    return ""


# -------------------------------------------------------------- datasets
def build_ptbxl(root, cfg, limit):
    db = pd.read_csv(os.path.join(root, "ptbxl_database.csv"), index_col="ecg_id")
    scp = pd.read_csv(os.path.join(root, "scp_statements.csv"), index_col=0)
    mi_codes = set(scp.index[scp["diagnostic_class"] == "MI"])
    if limit:
        db = db.iloc[:limit]
    tasks, rows = [], []
    for ecg_id, r in db.iterrows():
        codes = set(ast.literal_eval(r["scp_codes"]).keys())
        lab = {L: int(bool(PTBXL_MAP[L] & codes)) for L in PTBXL_MAP}
        lab["MI"] = int(bool(mi_codes & codes))
        lab["NORM"] = int("NORM" in codes)
        lab["AFX"] = int(lab["AF"] or lab["AFL"])
        tasks.append(("ptbxl", os.path.join(root, r["filename_hr"]), cfg))
        rows.append(dict(record_id=f"ptbxl_{ecg_id}",
                         patient_id=f"ptbxl_{int(r['patient_id'])}",
                         subset="ptbxl", fold=int(r["strat_fold"]),
                         age=parse_age(r["age"]), sex=parse_sex(r["sex"]),
                         raw_codes=";".join(sorted(codes)), **lab))
    return tasks, rows


def list_snomed(pattern, limit):
    files = sorted(glob.glob(pattern))
    return files[:limit] if limit else files


def snomed_rows(name, files, infos, ningbo_afl="unknown"):
    rows = []
    for f, info in zip(files, infos):
        rid = os.path.splitext(os.path.basename(f))[0]
        subset = os.path.basename(os.path.dirname(os.path.dirname(f))) if name == "cpsc" else name
        dx = info.get("dx", "")
        rows.append(dict(record_id=f"{name}_{rid}",
                         patient_id=f"{name}_{rid}",   # one record per patient
                         subset=subset, fold=hash_fold(f"{name}_{rid}"),
                         age=parse_age(info.get("age")), sex=parse_sex(info.get("sex")),
                         raw_codes=dx.replace(",", ";"),
                         **snomed_labels(dx, is_ningbo(name, rid), ningbo_afl)))
    return rows


def load_dx_names(dx_dir):
    names = {}
    if not dx_dir:
        return names
    for fn in ("dx_mapping_scored.csv", "dx_mapping_unscored.csv"):
        p = os.path.join(dx_dir, fn)
        if os.path.exists(p):
            d = pd.read_csv(p)
            code_col = [c for c in d.columns if "snomed" in c.lower()][0]
            name_col = [c for c in d.columns if c.lower() in ("dx", "abbreviation")][0]
            for c, n in zip(d[code_col].astype(str), d[name_col]):
                names[c] = n
    return names


def report_unmapped(name, meta, dx_names, top=15):
    known = set().union(*SNOMED_MAP.values())
    cnt = Counter()
    for s in meta["raw_codes"].fillna(""):
        cnt.update(c for c in s.split(";") if c and c not in known)
    if cnt:
        print(f"  most common {name} codes NOT in the label set:")
        for c, n in cnt.most_common(top):
            print(f"    {c:>12s}  {n:6d}  {dx_names.get(c, '')}")


def finish(name, rows, infos, out_dir):
    meta = pd.DataFrame(rows)
    inf = pd.DataFrame(infos).drop(columns=["dx", "age", "sex"], errors="ignore")
    meta = pd.concat([meta, inf], axis=1)
    meta.insert(0, "array_idx", np.arange(len(meta)))
    meta.insert(0, "dataset", name)
    cols = (["dataset", "array_idx", "record_id", "patient_id", "subset", "fold",
             "age", "sex", "ok", "error", "fs_orig", "n_samples_orig", "valid_len",
             "n_missing_leads", "n_flat_leads", "max_abs_mv", "raw_codes"] + LABELS)
    meta = meta.reindex(columns=cols)
    meta.to_csv(os.path.join(out_dir, f"{name}_meta.csv"), index=False)
    bad = int((~meta["ok"].astype(bool)).sum())
    flagged = int(((meta["n_flat_leads"] > 0) | (meta["n_missing_leads"] > 0)).sum())
    print(f"  {name}: {len(meta)} records, {bad} failed to read, "
          f"{flagged} with flat/missing leads")
    return meta


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ptbxl", default="ptb-xl/1.0.3")
    ap.add_argument("--chapman", default="ecg-arrhythmia/1.0.0")
    ap.add_argument("--cpsc", default="training", help="folder holding cpsc_2018*/")
    ap.add_argument("--datasets", nargs="+", default=["ptbxl", "chapman", "cpsc"],
                    choices=["ptbxl", "chapman", "cpsc"])
    ap.add_argument("--out", default="data_12lead")
    ap.add_argument("--fs", type=int, default=500)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--crop", choices=["first", "center"], default="first",
                    help="which part of longer records (CPSC) to keep")
    ap.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--limit", type=int, default=0, help="records per dataset (testing)")
    ap.add_argument("--dx-mapping", default="",
                    help="folder with dx_mapping_scored/unscored.csv (optional, for names)")
    ap.add_argument("--ningbo-afl", choices=["unknown", "af", "keep"], default="unknown",
                    help="how to treat Ningbo records coded as flutter (see top of file)")
    ap.add_argument("--relabel-only", action="store_true",
                    help="recompute labels in existing *_meta.csv from raw_codes; no signal rebuild")
    a = ap.parse_args()

    if a.relabel_only:
        relabel(a.out, a.ptbxl, a.ningbo_afl)
        return

    os.makedirs(a.out, exist_ok=True)
    cfg = dict(fs=a.fs, L=int(round(a.seconds * a.fs)), crop=a.crop)
    dtype = np.float16 if a.dtype == "float16" else np.float32
    dx_names = load_dx_names(a.dx_mapping)
    metas = []

    if "ptbxl" in a.datasets:
        print("PTB-XL")
        tasks, rows = build_ptbxl(a.ptbxl, cfg, a.limit)
        infos = run_pool("ptbxl", tasks, cfg, a.out, dtype, a.workers)
        metas.append(finish("ptbxl", rows, infos, a.out))

    for name, pattern in (("chapman", os.path.join(a.chapman, "WFDBRecords", "*", "*", "*.hea")),
                          ("cpsc", os.path.join(a.cpsc, "cpsc_2018*", "*", "*.hea"))):
        if name not in a.datasets:
            continue
        print(name.upper())
        files = list_snomed(pattern, a.limit)
        if not files:
            print(f"  no headers found with {pattern} -- skipped")
            continue
        tasks = [(name, f, cfg) for f in files]
        infos = run_pool(name, tasks, cfg, a.out, dtype, a.workers)
        meta = finish(name, snomed_rows(name, files, infos, a.ningbo_afl), infos, a.out)
        report_unmapped(name, meta, dx_names)
        metas.append(meta)

    if not metas:
        sys.exit("nothing built")

    # combined metadata (merge with existing per-dataset files from earlier runs)
    built = {m["dataset"].iloc[0] for m in metas}
    for d in ("ptbxl", "chapman", "cpsc"):
        p = os.path.join(a.out, f"{d}_meta.csv")
        if d not in built and os.path.exists(p):
            metas.append(pd.read_csv(p))
    allm = pd.concat(metas, ignore_index=True)
    allm.to_csv(os.path.join(a.out, "all_meta.csv"), index=False)

    with open(os.path.join(a.out, "labels.json"), "w") as f:
        json.dump(dict(labels=LABELS, leads=LEADS, fs=a.fs, n_samples=cfg["L"],
                       crop=a.crop, dtype=a.dtype,
                       snomed_map={k: sorted(v) for k, v in SNOMED_MAP.items()},
                       ptbxl_map={k: sorted(v) for k, v in PTBXL_MAP.items()},
                       notes="NORM: PTB-XL 'NORM' statement; SNOMED sets: sinus rhythm "
                             "with no other diagnosis. MI (PTB-XL): diagnostic_class MI."),
                  f, indent=1)

    ok = allm[allm["ok"].astype(bool)]
    print("\nLabel counts (readable records):")
    print(ok.groupby("dataset")[LABELS].agg(lambda c: int((c == 1).sum())).T.to_string())
    print(f"\nsaved to {a.out}/")


def relabel(out_dir, ptbxl_root, ningbo_afl):
    scp_path = os.path.join(ptbxl_root, "scp_statements.csv")
    mi_codes = None
    if os.path.exists(scp_path):
        scp = pd.read_csv(scp_path, index_col=0)
        mi_codes = set(scp.index[scp["diagnostic_class"] == "MI"])
    metas = []
    for d in ("ptbxl", "chapman", "cpsc"):
        p = os.path.join(out_dir, f"{d}_meta.csv")
        if not os.path.exists(p):
            continue
        m = pd.read_csv(p, low_memory=False)
        labs = []
        for rid, raw, old in zip(m["record_id"], m["raw_codes"].fillna(""),
                                 m.to_dict("records")):
            if d == "ptbxl":
                codes = {c for c in raw.split(";") if c}
                lab = {L: int(bool(PTBXL_MAP[L] & codes)) for L in PTBXL_MAP}
                lab["NORM"] = int("NORM" in codes)
                lab["MI"] = int(bool(mi_codes & codes)) if mi_codes is not None else int(old["MI"])
                lab["AFX"] = int(lab["AF"] or lab["AFL"])
            else:
                lab = snomed_labels(raw, is_ningbo(d, rid), ningbo_afl)
            labs.append(lab)
        lab_df = pd.DataFrame(labs)[LABELS]
        m = m.drop(columns=[c for c in LABELS if c in m.columns]).join(lab_df)
        m.to_csv(p, index=False)
        metas.append(m)
        print(f"relabelled {d}: {len(m)} records")
    allm = pd.concat(metas, ignore_index=True)
    allm.to_csv(os.path.join(out_dir, "all_meta.csv"), index=False)
    ok = allm[allm["ok"].astype(bool)]
    pos = ok.groupby("dataset")[LABELS].agg(lambda c: int((c == 1).sum())).T
    unk = ok.groupby("dataset")[LABELS].agg(lambda c: int((c == -1).sum())).T
    print("\nPositives:")
    print(pos.to_string())
    if unk.values.sum():
        print("\nUncertain (-1, mask these when training that label):")
        print(unk[(unk.sum(axis=1) > 0)].to_string())


# ------------------------------------------------------- loading helpers
def load_unified(out_dir="data_12lead", datasets=None, only_ok=True, drop_flat=False):
    """Return (meta DataFrame, {dataset: memmapped array})."""
    meta = pd.read_csv(os.path.join(out_dir, "all_meta.csv"))
    if datasets:
        meta = meta[meta["dataset"].isin(datasets)]
    if only_ok:
        meta = meta[meta["ok"].astype(bool)]
    if drop_flat:
        meta = meta[(meta["n_flat_leads"] == 0) & (meta["n_missing_leads"] == 0)]
    arrays = {d: np.load(os.path.join(out_dir, f"{d}_X.npy"), mmap_mode="r")
              for d in meta["dataset"].unique()}
    return meta.reset_index(drop=True), arrays


class UnifiedECG:
    """Works directly with torch.utils.data.DataLoader.
    leads: list of lead indices, e.g. [0] for Lead I, None for all 12."""
    def __init__(self, meta, arrays, labels, leads=None):
        # labels can contain -1 (uncertain). For a single-label task, drop those
        # rows first: meta = meta[meta[label] != -1]
        self.ds = meta["dataset"].to_numpy()
        self.idx = meta["array_idx"].to_numpy()
        self.y = meta[labels].to_numpy(np.float32)
        self.arrays, self.leads = arrays, leads

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        x = self.arrays[self.ds[i]][self.idx[i]]
        if self.leads is not None:
            x = x[self.leads]
        return np.asarray(x, dtype=np.float32), self.y[i]


if __name__ == "__main__":
    main()
