"""Descriptor-mismatch test (manuscript Table S10c).

The operating parameters are left at their true values while the molecular block
- the 16-dimensional SMILES embedding and the 13 Mordred descriptors - is taken
from a different fuel. Four targeted pairs named in review are run first, then a
whole-table random draw (one mismatch per row, seed 42).
"""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from _common import MODELS_DIR, MODEL_FILE, RESULTS_DIR, ensure_results_dir, load_dataset

data = load_dataset()
df, X, y, smiles = data['df'], data['X'], data['y'], data['smiles']
model = joblib.load(os.path.join(MODELS_DIR, MODEL_FILE))

# Molecular block of a fuel = (embedding 0:16, Mordred 19:32) taken from one training row.
fuel_mol = {}
for smiles_str, sub in df[df['dataset_type'] == 'train'].groupby('smiles'):
    idx = sub.index[0]
    fuel_mol[smiles_str] = (X[idx, 0:16].copy(), X[idx, 19:32].copy())

PAIRS = [('[HH]', 'CC'), ('C', 'CCCCCCCCCCCCCCCC'),
         ('CC(C)CC(C)(C)C', 'CCC1CCCCC1'), ('CCO', 'CCCO')]
NAMES = {'[HH]': 'H2', 'C': 'methane', 'CC(C)CC(C)(C)C': 'iso-octane', 'CCO': 'ethanol',
         'CC': 'ethane', 'CCCCCCCCCCCCCCCC': 'n-hexadecane',
         'CCC1CCCCC1': 'ethylcyclohexane', 'CCCO': 'propanol'}


def swap_molecular_block(row, wrong):
    out = row.copy()
    out[0:16] = wrong[0]
    out[19:32] = wrong[1]
    return out


base_pred = model.predict(X)
rows = []
for target, wrong in PAIRS:
    idx = np.where(smiles == target)[0]
    yt, Xt = y[idx], X[idx]
    pred_ok = base_pred[idx]
    pred_bad = model.predict(np.array([swap_molecular_block(x, fuel_mol[wrong]) for x in Xt]))
    rows.append({
        'Target': NAMES[target], 'Wrong_fuel': NAMES[wrong], 'n': int(len(idx)),
        'MAE_cm_s_correct': round(float(mean_absolute_error(yt, pred_ok)), 2),
        'MAE_cm_s_mismatch': round(float(mean_absolute_error(yt, pred_bad)), 2),
        'RMSE_cm_s_correct': round(float(np.sqrt(mean_squared_error(yt, pred_ok))), 2),
        'RMSE_cm_s_mismatch': round(float(np.sqrt(mean_squared_error(yt, pred_bad))), 2),
        'MAE_ratio': round(float(mean_absolute_error(yt, pred_bad)
                                 / max(mean_absolute_error(yt, pred_ok), 1e-9)), 2),
        'R2_correct': round(float(r2_score(yt, pred_ok)), 3),
        'R2_mismatch': round(float(r2_score(yt, pred_bad)), 3),
    })
    print('%-18s -> %-18s n=%3d  MAE %6.2f -> %7.2f  R2 %6.3f -> %7.3f'
          % (NAMES[target], NAMES[wrong], len(idx), rows[-1]['MAE_cm_s_correct'],
             rows[-1]['MAE_cm_s_mismatch'], rows[-1]['R2_correct'], rows[-1]['R2_mismatch']),
          flush=True)

rng = np.random.RandomState(42)
all_fuels = list(fuel_mol.keys())
X_mis = X.copy()
for i in range(len(X)):
    wrong = rng.choice([f for f in all_fuels if f != smiles[i]])
    X_mis[i, 0:16] = fuel_mol[wrong][0]
    X_mis[i, 19:32] = fuel_mol[wrong][1]

pred_random = model.predict(X_mis)
rows.append({
    'Target': 'all 3,754 points', 'Wrong_fuel': 'randomly drawn other fuel', 'n': int(len(X)),
    'MAE_cm_s_correct': round(float(mean_absolute_error(y, base_pred)), 2),
    'MAE_cm_s_mismatch': round(float(mean_absolute_error(y, pred_random)), 2),
    'RMSE_cm_s_correct': round(float(np.sqrt(mean_squared_error(y, base_pred))), 2),
    'RMSE_cm_s_mismatch': round(float(np.sqrt(mean_squared_error(y, pred_random))), 2),
    'MAE_ratio': round(float(mean_absolute_error(y, pred_random)
                             / max(mean_absolute_error(y, base_pred), 1e-9)), 2),
    'R2_correct': round(float(r2_score(y, base_pred)), 3),
    'R2_mismatch': round(float(r2_score(y, pred_random)), 3),
})
print('random mismatch: MAE %.2f -> %.2f cm/s, R2 %.3f -> %.3f'
      % (rows[-1]['MAE_cm_s_correct'], rows[-1]['MAE_cm_s_mismatch'],
         rows[-1]['R2_correct'], rows[-1]['R2_mismatch']))

ensure_results_dir()
out = os.path.join(RESULTS_DIR, 'mismatch_test_results.xlsx')
pd.DataFrame(rows).to_excel(out, index=False)
print('saved', out)
