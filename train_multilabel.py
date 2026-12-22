#!/usr/bin/env python3
"""
train_multilabel.py
Multi-label ECG classifier on the unified dataset (build_12lead.py output),
for one of three inputs:
  clin12  : 12-lead clinical
  clinI   : Lead I clinical
  clinII  : Lead II clinical
  lead_X  : any single clinical lead, X = I II III aVR aVL aVF V1 V2 V3 V4 V5 V6
            (lead_I is identical to clinI and lead_II to clinII)
  device  : Lead I passed through an AD8232 emulator

All three inputs use exactly the same records and splits, so their test
predictions can be compared pairwise (compare_multilabel.py).

Splits (default): folds 1-8 train, 9 val, 10 test, pooled over datasets.
  --holdout chapman : train/val on the other datasets (folds 1-8 / 9),
                      test on ALL records of the held-out dataset.
Labels equal to -1 (uncertain, e.g. Ningbo AF/AFL) are masked in the loss
and in the metrics.

Emulator: by default an approximate AD8232 + ESP32 chain (see default_ad8232).
To keep results comparable with your earlier device experiments, plug in
the emulator you used before:
  --emulator my_emulation.py:emulate      # function(x_mV_1d, fs, rng) -> x_mV_1d
It is applied at the stored rate (500 Hz) before resampling to --fs, with a
fixed seed per record (a record always gets the same 'device recording').

Examples:
  python train_multilabel.py --input clin12 --seed 1 --out-root ml_seed1
  python train_multilabel.py --input clinI  --seed 1 --out-root ml_seed1
  python train_multilabel.py --input device --seed 1 --out-root ml_seed1
  python compare_multilabel.py ml_seed1
"""
import argparse
import hashlib
import importlib.util
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, resample_poly, sosfilt
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

from build_12lead import LABELS, LEADS, load_unified

INPUT_NAMES = {"clin12": "12-lead clinical", "clinI": "Lead I clinical",
               "clinII": "Lead II clinical", "device": "Lead I AD8232-emulated"}
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
for _n in LEAD_NAMES:
    INPUT_NAMES[f"lead_{_n}"] = f"Lead {_n} clinical"


def lead_index(mode):
    """array row of the lead for a single-lead input (None = all 12 leads)"""
    if mode == "clin12":
        return None
    if mode in ("clinI", "device"):
        return 0
    if mode == "clinII":
        return 1
    return LEADS.index(mode[len("lead_"):].upper())


# ------------------------------------------------------------- emulator
def default_ad8232(x, fs, rng):
    """Approximate AD8232 breakout + ESP32 12-bit ADC. x: Lead I in mV.
    2-pole 0.5 Hz high-pass, 2-pole 40 Hz low-pass (causal, like analog),
    white + 50 Hz mains + baseline-wander noise, gain 1100 about mid-rail,
    0-3.3 V clipping, 12-bit quantisation with ~2 LSB ADC noise."""
    n = len(x)
    pad = int(2 * fs)                                  # settle filter transients
    xp = np.concatenate([x[pad:0:-1], x]) if n > pad else x
    t = np.arange(len(xp)) / fs
    noise = (rng.normal(0, 0.010, len(xp))
             + 0.02 * rng.uniform(0.5, 1.5) * np.sin(2 * np.pi * 50 * t + rng.uniform(0, 2 * np.pi))
             + 0.10 * rng.uniform(0, 1) * np.sin(2 * np.pi * rng.uniform(0.1, 0.4) * t
                                                 + rng.uniform(0, 2 * np.pi)))
    hp = butter(2, 0.5, "highpass", fs=fs, output="sos")
    lp = butter(2, 40.0, "lowpass", fs=fs, output="sos")
    y = sosfilt(lp, sosfilt(hp, xp + noise))[-n:]
    gain, vmid, vref = 1100.0, 1.65, 3.3
    v = np.clip(vmid + y * 1e-3 * gain, 0, vref)
    code = np.clip(np.round(v / vref * 4095 + rng.normal(0, 2, n)), 0, 4095)
    return (code / 4095 * vref - vmid) / gain * 1e3


def load_emulator(spec):
    if not spec:
        return default_ad8232
    path, fn = spec.rsplit(":", 1)
    sp = importlib.util.spec_from_file_location("user_emulator", path)
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return getattr(mod, fn)


# -------------------------------------------------------------- dataset
class ECGSet(torch.utils.data.Dataset):
    def __init__(self, meta, arrays, labels, mode, fs_in, fs_out, emulator):
        self.ds = meta["dataset"].to_numpy()
        self.idx = meta["array_idx"].to_numpy()
        self.keys = (meta["dataset"] + ":" + meta["record_id"]).to_numpy()
        self.y = meta[labels].to_numpy(np.float32)
        self.arrays, self.mode, self.emu, self.fs_in = arrays, mode, emulator, fs_in
        self.li = lead_index(mode)
        g = np.gcd(fs_in, fs_out)
        self.up, self.down = fs_out // g, fs_in // g

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        x = np.asarray(self.arrays[self.ds[i]][self.idx[i]], dtype=np.float64)
        if self.li is not None:
            x = x[self.li:self.li + 1]                  # one lead
        if self.mode == "device":
            seed = int(hashlib.md5(self.keys[i].encode()).hexdigest()[:8], 16)
            x = np.asarray(self.emu(x[0], self.fs_in, np.random.default_rng(seed)))[None]
        if self.up != self.down:
            x = resample_poly(x, self.up, self.down, axis=1)
        x = x - np.median(x, axis=1, keepdims=True)
        x = x / (x.std(axis=1, keepdims=True) + 0.01)
        return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(self.y[i])


# ---------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(self, cin, cout, stride, k=9, p=0.1):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, k, stride, k // 2, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, k, 1, k // 2, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.drop = nn.Dropout(p)
        self.skip = (nn.Identity() if stride == 1 and cin == cout else
                     nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False),
                                   nn.BatchNorm1d(cout)))

    def forward(self, x):
        h = self.drop(F.relu(self.b1(self.c1(x))))
        return F.relu(self.b2(self.c2(h)) + self.skip(x))


class ResNet1D(nn.Module):
    def __init__(self, cin, nout, widths=(32, 48, 64, 96)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(cin, widths[0], 15, 2, 7, bias=False),
                                  nn.BatchNorm1d(widths[0]), nn.ReLU())
        layers, c = [], widths[0]
        for w in widths:
            layers.append(Block(c, w, 2))
            c = w
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(2 * c, nout)

    def forward(self, x):
        h = self.body(self.stem(x))
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], 1))


class CNNLSTM(nn.Module):
    """Convolutional front end (3 blocks, length / 16) + bidirectional LSTM.
    Recurrent alternative, in the spirit of the CNN-LSTM models used for ECG."""
    def __init__(self, cin, nout, hidden=64):
        super().__init__()
        def conv(ci, co):
            return nn.Sequential(nn.Conv1d(ci, co, 7, 2, 3, bias=False), nn.BatchNorm1d(co),
                                 nn.ReLU(), nn.MaxPool1d(2))
        self.cnn = nn.Sequential(conv(cin, 32), conv(32, 64), nn.Dropout(0.1),
                                 nn.Conv1d(64, 64, 7, 1, 3, bias=False), nn.BatchNorm1d(64), nn.ReLU())
        self.lstm = nn.LSTM(64, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(4 * hidden, nout)

    def forward(self, x):
        h = self.cnn(x).transpose(1, 2)                  # (batch, time, 64)
        h, _ = self.lstm(h)
        h = self.drop(torch.cat([h.mean(1), h.amax(1)], 1))
        return self.head(h)


class InceptionModule(nn.Module):
    def __init__(self, cin, nf=32, ks=(39, 19, 9), bottleneck=32):
        super().__init__()
        self.bottleneck = nn.Conv1d(cin, bottleneck, 1, bias=False) if cin > 1 else nn.Identity()
        cb = bottleneck if cin > 1 else cin
        self.convs = nn.ModuleList([nn.Conv1d(cb, nf, k, padding=k // 2, bias=False) for k in ks])
        self.pool = nn.Sequential(nn.MaxPool1d(3, 1, 1), nn.Conv1d(cin, nf, 1, bias=False))
        self.bn = nn.BatchNorm1d(nf * (len(ks) + 1))

    def forward(self, x):
        b = self.bottleneck(x)
        return F.relu(self.bn(torch.cat([c(b) for c in self.convs] + [self.pool(x)], 1)))


class Inception1D(nn.Module):
    """InceptionTime-style network (parallel kernels 39 / 19 / 9 + max-pool branch,
    residual shortcut every 3 modules), as in the PTB-XL benchmark. To keep CPU
    training practical, a stride-4 convolution first reduces the input to a quarter
    of its length (2500 -> 625 samples) and it is pooled by 2 after module 3."""
    def __init__(self, cin, nout, nf=32, depth=6):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(cin, 32, 7, 4, 3, bias=False), nn.BatchNorm1d(32), nn.ReLU())
        c = 32
        self.mods, self.shorts = nn.ModuleList(), nn.ModuleList()
        res_in = c
        for d in range(depth):
            self.mods.append(InceptionModule(c, nf))
            c = nf * 4
            if d % 3 == 2:
                self.shorts.append(nn.Sequential(nn.Conv1d(res_in, c, 1, bias=False), nn.BatchNorm1d(c)))
                res_in = c
        self.down = nn.AvgPool1d(2)
        self.head = nn.Linear(2 * c, nout)

    def forward(self, x):
        x = self.stem(x)
        res = x
        for d, m in enumerate(self.mods):
            x = m(x)
            if d % 3 == 2:
                x = F.relu(x + self.shorts[d // 3](res))
                if d == 2:
                    x = self.down(x)
                res = x
        return self.head(torch.cat([x.mean(-1), x.amax(-1)], 1))


ARCHS = {"resnet": ResNet1D, "cnnlstm": CNNLSTM, "inception": Inception1D}


# -------------------------------------------------------------- metrics
def auroc(y, p):
    y, p = np.asarray(y), np.asarray(p)
    keep = y >= 0
    y, p = y[keep], p[keep]
    n1 = int((y == 1).sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auprc(y, p):
    keep = y >= 0
    y, p = y[keep], p[keep]
    if (y == 1).sum() == 0 or (y == 0).sum() == 0:
        return np.nan
    return average_precision_score(y, p)


def per_label(Y, P, labels, min_pos=10):
    rows = []
    for j, L in enumerate(labels):
        y = Y[:, j]
        npos, nneg = int((y == 1).sum()), int((y == 0).sum())
        ok = npos >= min_pos and nneg >= min_pos
        rows.append(dict(label=L, n_pos=npos, n_neg=nneg,
                         AUROC=auroc(y, P[:, j]) if ok else np.nan,
                         AUPRC=auprc(y, P[:, j]) if ok else np.nan))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- train
def masked_bce(logits, y, pos_weight):
    m = (y >= 0).float()
    loss = F.binary_cross_entropy_with_logits(logits, y.clamp(min=0), pos_weight=pos_weight,
                                              reduction="none")
    return (loss * m).sum() / m.sum().clamp(min=1)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    out, ys = [], []
    for x, y in loader:
        out.append(torch.sigmoid(model(x.to(device))).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, choices=list(INPUT_NAMES))
    ap.add_argument("--data", default="data_12lead")
    ap.add_argument("--labels", nargs="+", default=LABELS)
    ap.add_argument("--datasets", nargs="+", default=None, help="default: all")
    ap.add_argument("--holdout", default=None, choices=["ptbxl", "chapman", "cpsc"])
    ap.add_argument("--fs", type=int, default=250, help="model input rate")
    ap.add_argument("--emulator", default="", help="file.py:function (device input only)")
    ap.add_argument("--arch", default="resnet", choices=["resnet", "cnnlstm", "inception"],
                    help="network: resnet (default, used for all main results), cnnlstm, inception")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out-root", default="ml_runs")
    ap.add_argument("--limit", type=int, default=0, help="records (quick test)")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    info = json.load(open(os.path.join(a.data, "labels.json")))
    fs_in = int(info["fs"])

    # same record set for every input: readable, no flat/missing leads
    meta, arrays = load_unified(a.data, datasets=a.datasets, only_ok=True, drop_flat=True)
    if a.limit:
        meta = meta.sample(n=min(a.limit, len(meta)), random_state=0).reset_index(drop=True)
    if a.holdout:
        te = meta[meta.dataset == a.holdout]
        rest = meta[meta.dataset != a.holdout]
        tr, va = rest[rest.fold <= 8], rest[rest.fold == 9]
        tag = f"holdout_{a.holdout}"
    else:
        tr, va, te = meta[meta.fold <= 8], meta[meta.fold == 9], meta[meta.fold == 10]
        tag = "pooled"

    labels = [L for L in a.labels if ((tr[L] == 1).sum() >= 20)]
    dropped = sorted(set(a.labels) - set(labels))
    out_dir = os.path.join(a.out_root, tag, a.input)
    os.makedirs(out_dir, exist_ok=True)

    print(f"input {INPUT_NAMES[a.input]}, split {tag}, device {device}")
    print(f"  train {len(tr)}, val {len(va)}, test {len(te)}; labels {len(labels)}"
          + (f" (dropped, <20 train positives: {dropped})" if dropped else ""))

    emu = load_emulator(a.emulator) if a.input == "device" else None
    mk = lambda m: ECGSet(m, arrays, labels, a.input, fs_in, a.fs, emu)
    kw = dict(batch_size=a.batch, num_workers=a.workers, persistent_workers=a.workers > 0)
    dl_tr = torch.utils.data.DataLoader(mk(tr), shuffle=True, drop_last=True, **kw)
    dl_va = torch.utils.data.DataLoader(mk(va), shuffle=False, **kw)
    dl_te = torch.utils.data.DataLoader(mk(te), shuffle=False, **kw)

    Ytr = tr[labels].to_numpy()
    pos = (Ytr == 1).sum(0)
    neg = (Ytr == 0).sum(0)
    pos_weight = torch.tensor(np.sqrt(neg / np.maximum(pos, 1)), dtype=torch.float32, device=device)

    model = ARCHS[a.arch](12 if a.input == "clin12" else 1, len(labels)).to(device)
    print(f"  model parameters: {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)

    best, best_ep, wait, hist = -1.0, 0, 0, []
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        tot, nb = 0.0, 0
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            loss = masked_bce(model(x), y, pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            nb += 1
        Yv, Pv = predict(model, dl_va, device)
        val = per_label(Yv, Pv, labels)["AUROC"].mean()
        sched.step(val)
        lr = opt.param_groups[0]["lr"]
        star = ""
        if val > best:
            best, best_ep, wait, star = val, ep, 0, " *"
            torch.save(model.state_dict(), os.path.join(out_dir, "best.pt"))
        else:
            wait += 1
        hist.append(dict(epoch=ep, train_loss=tot / max(nb, 1), val_macro_auroc=val, lr=lr))
        print(f"epoch {ep:2d}  train loss {tot / max(nb, 1):.4f}  val macro AUROC {val:.4f}  "
              f"lr {lr:.1e}  {time.time() - t0:.0f}s{star}", flush=True)
        if wait >= a.patience:
            print("early stopping")
            break
    pd.DataFrame(hist).to_csv(os.path.join(out_dir, "history.csv"), index=False)

    model.load_state_dict(torch.load(os.path.join(out_dir, "best.pt"), map_location=device))
    Yt, Pt = predict(model, dl_te, device)
    np.savez_compressed(os.path.join(out_dir, "test_preds.npz"),
                        keys=(te["dataset"] + ":" + te["record_id"]).to_numpy(),
                        dataset=te["dataset"].to_numpy(), patient=te["patient_id"].to_numpy(),
                        y=Yt, p=Pt, labels=np.array(labels))

    rows = []
    for grp in ["all"] + sorted(te["dataset"].unique()):
        m = np.ones(len(te), bool) if grp == "all" else (te["dataset"] == grp).to_numpy()
        d = per_label(Yt[m], Pt[m], labels)
        d.insert(0, "test_set", grp)
        rows.append(d)
    res = pd.concat(rows, ignore_index=True)
    res.to_csv(os.path.join(out_dir, "test_metrics.csv"), index=False)
    json.dump(dict(input=a.input, arch=a.arch, split=tag, seed=a.seed, best_epoch=best_ep,
                   best_val_macro_auroc=float(best), labels=labels, fs=a.fs,
                   emulator=a.emulator or "default_ad8232"),
              open(os.path.join(out_dir, "run.json"), "w"), indent=1)

    print("\nTEST macro AUROC by test set:")
    print(res.groupby("test_set")[["AUROC", "AUPRC"]].mean().round(4).to_string())
    print(f"\nsaved in {out_dir}/")


if __name__ == "__main__":
    main()
