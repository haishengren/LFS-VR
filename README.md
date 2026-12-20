# LFS-VR — machine-learning prediction of laminar flame speeds

Reference code for the manuscript *Accurate and Generalizable Prediction of Laminar
Flame Speeds in Hydrocarbon Fuels via an Ensemble Model Enhanced by Sequential
Forward Selection* (Cheng, Guo, Huang, Ren; I&EC Research). The model predicts the
laminar flame speed (LFS, cm/s) of a fuel from its molecular structure and the
operating conditions, and the repository contains everything needed to reproduce
the numbers reported in the paper and in the Supporting Information.

**Pipeline.** SMILES → One-Hot matrix → deterministic 16-dimensional embedding
(a fixed Glorot-uniform projection, seed 42, not trained) → concatenated with 16
standardised condition/Mordred descriptors (T, p, φ + 13 Mordred) → 32-dimensional
input → `VotingRegressor` (XGBoost 0.5 + SVR 0.5).

Because the split is stratified by fuel, every fuel appears in both training and
test partitions. The test metrics therefore describe **interpolation** for fuels
whose chemistry is already represented in training. Generalisation to unseen
fuels is measured separately, by the leave-one-fuel-out, whole-family and RP-3
experiments included here.

---

## Repository layout

```
LFS-VR-main/
├─ README.md                     this file
├─ README_zh.md                  Chinese version of this file
├─ requirements.txt              runtime dependencies of the scripts
├─ data/
│  ├─ features_with_predictions-3754.xlsx   3,754 points, 32-D features, split label
│  ├─ datset1.xlsx                          full dataset, 5 sheets
│  └─ README.md                             column layout and how to read the data
├─ models/
│  └─ voting_regressor_model-LFS-3754.pkl   trained ensemble (XGBoost 0.5 + SVR 0.5)
├─ src/
│  ├─ _common.py                    shared paths, data loader, model definition
│  ├─ train_main_model.py           Table 2 — test-set metrics of the final model
│  ├─ lofo_leave_one_fuel_out.py    Table S8 — leave-one-fuel-out over 39 fuels
│  ├─ family_leave_out.py           Table S8b — whole-family hold-out
│  ├─ mismatch_descriptor_test.py   Table S10c — descriptor-mismatch test
│  ├─ rp3_validation.py             Table 3 / Table S9 — RP-3 hold-out and few-shot curve
│  └─ run_all.py                    runs all five scripts in sequence
├─ notebooks/
│  ├─ 01_main_pipeline.ipynb        feature generation → training → evaluation → model export
│  └─ 02_leave_one_fuel_out_scenarios.ipynb
│                                   feature generation and prediction for a held-out fuel
└─ results/                      written by the scripts (see results/README.md)
```

Every script resolves `data/`, `models/` and `results/` relative to its own
location, so no path editing is needed. The environment variables `LFS_DATA_DIR`,
`LFS_MODELS_DIR` and `LFS_RESULTS_DIR` override the defaults when the data live
elsewhere.

---

## Data

| File | Content |
| --- | --- |
| `data/features_with_predictions-3754.xlsx` | 3,754 measurements × 85 columns. Columns 0–19 raw fields (CAS, SMILES, name, LFS, p, T, φ, 13 Mordred descriptors), 20–51 `train_feature_0…31`, 52–83 `test_feature_0…31`, 84 `dataset_type` (`train` / `test`). |
| `data/datset1.xlsx` | Five sheets: overview, the 3,754-point dataset, the 3,852-point dataset including the 98 RP-3 measurements, the leave-one-fuel-out scenario list, and the prediction set. |

The 32-dimensional input of a row is **not** the last 32 columns of the file. It
is assembled row by row from the block that matches the row's split label:

```python
X = np.zeros((len(df), 32))
split = df['dataset_type'].to_numpy()
for i in range(32):
    tr = df[f'train_feature_{i}'].to_numpy(float)
    te = df[f'test_feature_{i}'].to_numpy(float)
    X[:, i] = np.where(split == 'train', tr, te)
```

`_common.load_dataset()` implements exactly this and is used by every script.
Details of each column are in [`data/README.md`](data/README.md).

---

## Installation

Python 3.9 or newer (verified on 3.11.5).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt  # numpy, pandas, scikit-learn, xgboost, joblib, openpyxl
```

TensorFlow is **not** required: the SMILES embedding is deterministic and shipped
pre-computed in the `train_feature_*` / `test_feature_*` columns. TensorFlow (plus
matplotlib, seaborn, shap and lime) is needed only to re-run the notebooks, for
example to regenerate the embedding or the figures.

---

## Quick start

```bash
python src/run_all.py            # all five scripts, about 50 min (LOFO dominates)
```

or one experiment at a time:

```bash
python src/train_main_model.py
python src/mismatch_descriptor_test.py
python src/family_leave_out.py
python src/rp3_validation.py
python src/lofo_leave_one_fuel_out.py
```

---

## What each script reproduces

| Script | Reported in | Expected console output |
| --- | --- | --- |
| `train_main_model.py` | Table 2 | `R2 = 0.9939  RMSE = 4.386 cm/s  MAE = 2.521 cm/s` (scaler fitted on 2,994 training rows) |
| `lofo_leave_one_fuel_out.py` | Table S8 | mean MAE ≈ 20.3 cm/s, median 10.5 cm/s; 9 of 39 fuels R² > 0.8; 19 of 39 R² ≤ 0 |
| `family_leave_out.py` | Table S8b | Alkanes R² ≈ −6.44, Alkenes 0.81, Alcohols 0.71, Cycloalkanes −12.21, Aromatics −61.89, H₂ −1.29 |
| `mismatch_descriptor_test.py` | Table S10c | whole table: MAE 2.05 → 24.45 cm/s, R² 0.995 → −0.511 |
| `rp3_validation.py` | Table 3, Table S9 | k = 0: R² = −5.79, RMSE 41.86, MAE 41.13 cm/s; few-shot k = 2/5/10/20/49: R² ≈ 0.68/0.84/0.95/0.99/0.99 |

Outputs are written to `results/`:

| File | Written by | Content |
| --- | --- | --- |
| `lofo_full_results.xlsx` | `lofo_leave_one_fuel_out.py` | one row per held-out fuel: n, R², RMSE, MAE, MAPE |
| `lofo_summary.json` | same | mean/median MAE, best and worst fuel, counts of R² > 0.8 and R² ≤ 0 |
| `family_leaveout_results.xlsx` | `family_leave_out.py` | one row per chemical family |
| `mismatch_test_results.xlsx` | `mismatch_descriptor_test.py` | four targeted pairs plus the random whole-table draw |
| `rp3_validation_results.xlsx` | `rp3_validation.py` | strict hold-out and the five few-shot points |

---

## Conventions worth knowing

- **Standardisation.** `train_main_model.py` fits the descriptor scaler on the
  training rows only, which is the setting quoted in Table 2. The feature columns
  shipped in `features_with_predictions-3754.xlsx` were produced with statistics
  computed over the whole table; refitting on the training rows alone changes
  RMSE by 0.007 cm/s (4.379 → 4.386, i.e. 0.16 %).
- **The ensemble uses two members.** The voting weights are 0.5 for XGBoost and
  0.5 for SVR; the gradient-boosting, linear and random-forest members present in
  the notebook carry weight 0 and do not affect the prediction.
- **Seeds.** 42 for the embedding projection and for the models, `RandomState(42)`
  for the randomised part of the mismatch test and for the few-shot permutations.
- **Families** in `family_leave_out.py` are explicit SMILES lists, one list per
  family, so the grouping can be checked line by line.
- **Single-measurement fuels.** Four alkenes are represented by one point each;
  R² is undefined for them and is left empty in the LOFO table. Their MAE is still
  reported.
- **Fuel names.** The name column of the dataset is kept as delivered. Two entries
  do not match their SMILES (`Methylbenzene` is *m*-xylene and `Hexadecane` is
  2-methylpentadecane by structure); the SMILES strings are authoritative and were
  used for all modelling.

---

## Runtime and verification

Measured on a laptop, Python 3.11.5, numpy 1.26.4, pandas 2.2.3, scikit-learn
1.2.2, xgboost 1.6.1, joblib 1.5.3, openpyxl 3.1.2:

| Script | Runtime |
| --- | --- |
| `train_main_model.py` | ~2 min |
| `mismatch_descriptor_test.py` | ~1 min |
| `family_leave_out.py` | ~2 min |
| `rp3_validation.py` | ~5 min |
| `lofo_leave_one_fuel_out.py` | ~42 min |

`python src/run_all.py` executes the five scripts in a single pass and reports
the exit status of each; it exits non-zero if any step fails.

---

## Notebooks

The two notebooks document how the features and the figures were produced and
require TensorFlow:

- `01_main_pipeline.ipynb` — One-Hot encoding, the deterministic embedding layer,
  the stratified split, training of the five base learners and of the ensemble,
  10-fold cross-validation, permutation importance, LIME, and export of the model
  and of the 32-dimensional feature file.
- `02_leave_one_fuel_out_scenarios.ipynb` — builds the 32-dimensional feature
  vector for a fuel that was not part of training and predicts it with the saved
  ensemble.

The notebooks are kept as they were used during the study: their cells reference
the working file names of that time (for example `排错.xlsx`), so paths have to be
adapted before they are re-run outside that working directory.
