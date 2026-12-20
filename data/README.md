# Data shipped with the repository

Both files are required by the scripts in `src/`; nothing has to be downloaded.

## `features_with_predictions-3754.xlsx`

3,754 rows × 85 columns. Each row is one experimental laminar flame speed
measurement of one fuel at one operating condition.

| Columns | Content |
| --- | --- |
| 0 | `cas` — CAS registry number |
| 1 | `smiles` — SMILES string; this column also serves as the fuel identifier |
| 2 | `中文名称` — fuel name as delivered with the dataset |
| 3 | `LFS` — laminar flame speed in cm/s, the regression target |
| 4–6 | `P` (atm), `T` (K), `Φ` (equivalence ratio) |
| 7–19 | 13 Mordred descriptors (SpMax_A, ATS8dv, ATS7d, ATS6v, AATS0m, ATSC2Z, ATSC1v, AATSC0d, Xch-7d, Xc-5d, NaasC, AETA_alpha, AETA_beta_ns) |
| 20–51 | `train_feature_0 … train_feature_31` — 32-dimensional input of the rows labelled `train` |
| 52–83 | `test_feature_0 … test_feature_31` — 32-dimensional input of the rows labelled `test` |
| 84 | `dataset_type` — `train` (2,994 rows) or `test` (760 rows) |

Within the 32-dimensional block, features 0–15 are the deterministic SMILES
embedding and features 16–31 are the standardised descriptors: T, p, φ followed by
the 13 Mordred columns.

**Important:** the 32-dimensional input of a row is selected by its split label,
not by taking the last 32 columns of the file. See `src/_common.load_dataset()`.

`dataset_type` is preserved exactly as used for the reported results. The split is
stratified by fuel, so every fuel occurs in both partitions.

## `datset1.xlsx`

| Sheet | Shape | Content |
| --- | --- | --- |
| `Introduction` | 13 × 12 | legend of the workbook |
| `Dataset_no_RP_3` | 3,754 × 25 | the single-component benchmark used for training and testing |
| `Dataset_include_RP_3` | 3,852 × 53 | the same 3,754 rows (rows 0–3753) followed by the 98 RP-3 measurements (rows 3754–3851); columns 20–35 hold the embedding block and 36–51 the condition + Mordred block |
| `Leave_One_Fuel_Out_Scenarios` | 38 × 20 | operating conditions of the held-out-fuel scenarios |
| `Predict_dataset` | 27 × 88 | the 27-row external prediction set |

The RP-3 rows are only used by `src/rp3_validation.py`; they are never part of
training in the leave-one-fuel-out or family experiments.

## Notes on the fuel column

`smiles` is the authoritative fuel identifier throughout the code. Two entries of
the name column do not agree with their SMILES string — `Methylbenzene`
(`CC1=CC(=CC=C1)C`) is *m*-xylene, and the second `Hexadecane`
(`CCCCCCCCCCCCCC(C)C`) is 2-methylpentadecane. The strings were kept as delivered;
all modelling and all per-fuel grouping use the SMILES column.
