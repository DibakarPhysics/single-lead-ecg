# One lead or twelve? Single-lead ECG classification across three hospital databases

Code for the article by Dibakar Dutta, Rivujyoti Ghosh, Supravat Ghosh and Partha Pratim Roy
(submitted to *Physiological Measurement*).

The study trains the same 1D residual network on all 12 ECG leads and on each lead alone,
using three open PhysioNet databases (PTB-XL, Chapman-Shaoxing/Ningbo, CPSC 2018 with CPSC-Extra),
and asks which of 18 diagnoses survive the reduction to one lead.

## Data

The data are not included. Download them from PhysioNet:

- PTB-XL v1.0.3
- Chapman-Shaoxing/Ningbo 12-lead ECG database v1.0.0
- CPSC 2018 and CPSC-Extra, from the PhysioNet/CinC Challenge 2020 v1.0.2

## Requirements

Python 3.10, PyTorch 2.x (CPU is enough), NumPy, pandas, SciPy, scikit-learn, matplotlib.

```bash
pip install torch numpy pandas scipy scikit-learn matplotlib
```

## Files and order of use

| Step | Script | What it does |
|---|---|---|
| 1 | `build_12lead.py` | Reads the three databases, resamples to 500 Hz, 10 s, 12 leads, maps labels to 18 shared diagnoses (including the Ningbo AF/flutter masking) and writes `data_12lead/` |
| 2 | `train_multilabel.py` | Trains one model for one input (12 leads or one lead), one split (pooled or leave-one-database-out) and one seed; saves `best.pt`, `test_preds.npz`, `run.json` |
| 3 | `aggregate_multilabel.py`, `aggregate_leads.py` | Combine all seeds and inputs; AUROC per label with patient-level bootstrap 95% intervals |
| 4 | `val_lead_select.py` | Chooses the best single lead per label on the validation set (fold 9), reports it on the test set, and gives sensitivity and specificity at a validation-set threshold |
| 5 | `compare_arch.py` | Re-tests the main claims with CNN-LSTM and Inception1D |
| 6 | `make_figures.py`, `make_lead_figures.py` | Draw the figures in the article |
| – | `*.pbs` | PBS job scripts used on a CPU cluster; change the environment lines for your system |

Splits: folds 1–8 train, fold 9 validation, fold 10 test (PTB-XL's published patient-level folds;
Chapman and CPSC assigned to folds by a fixed hash of the record identifier).

## Licence

MIT. If you use this code, please cite the article.

## Contact

Dibakar Dutta, Department of Physics, Rammohan College, Kolkata — dibakardutta@rammohancollege.ac.in
