"""Whole-chemical-family hold-out validation (Table S8b).

Every fuel of one family is withheld at once, so nothing chemically close to the
held-out family remains in training. Families are defined by SMILES, which keeps
the grouping explicit and reproducible.
"""
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from _common import RESULTS_DIR, build_model, ensure_results_dir, load_dataset

FAMILIES = {
    'Alkanes': ['C', 'CC', 'CCC', 'CCCC', 'CCCCC', 'CCCCCCC', 'CCCCCCCC', 'CCCCCCCCC',
                'CCCCCCCCCC', 'CCCCCCCCCCCC', 'CCCCCCCCCCCCCC', 'CCCCCCCCCCCCCCCC',
                'CC(C)CC(C)(C)C', 'CC(C)CCC(C)C', 'CCCCC(C)CC', 'CCCCCCCCCCCCCC(C)C'],
    'Alkenes': ['C=C', 'CC=C', 'CCC=C', 'C=CC=C'],
    'Alcohols': ['CO', 'CCO', 'CCCO', 'CCCCO', 'CCCCCO'],
    'Cycloalkanes': ['C1CCCCC1', 'CC1CCCCC1', 'CCC1CCCCC1', 'CCCC1CCCCC1', 'CCCCC1CCCCC1'],
    'Aromatics': ['C1=CC=CC=C1', 'CC1=CC=CC=C1', 'CC1=CC=CC=C1C', 'CC1=CC(=CC=C1)C',
                  'CC1=CC(=CC(=C1)C)C', 'CCC1=CC=CC=C1', 'CCCC1=CC=CC=C1', 'CCCCC1=CC=CC=C1'],
    'H2': ['[HH]'],
}

data = load_dataset()
X, y, smiles = data['X'], data['y'], data['smiles']

rows = []
t0 = time.time()
for family, fuels in FAMILIES.items():
    held = np.isin(smiles, fuels)
    model = build_model().fit(X[~held], y[~held])
    pred = model.predict(X[held])
    yt = y[held]
    rows.append({
        'Family_held_out': family,
        'n_fuels': len(fuels),
        'n_points': int(held.sum()),
        'R2': round(float(r2_score(yt, pred)), 3),
        'RMSE_cm_s': round(float(np.sqrt(mean_squared_error(yt, pred))), 2),
        'MAE_cm_s': round(float(mean_absolute_error(yt, pred)), 2),
        'MAPE_percent': round(float(np.mean(np.abs((yt - pred) / yt)) * 100), 1),
    })
    print('%-13s fuels=%2d  n=%4d  R2=%8.3f  RMSE=%7.2f  MAE=%7.2f  MAPE=%6.1f%%'
          % (family, len(fuels), held.sum(), rows[-1]['R2'], rows[-1]['RMSE_cm_s'],
             rows[-1]['MAE_cm_s'], rows[-1]['MAPE_percent']), flush=True)

res = pd.DataFrame(rows)
ensure_results_dir()
out = os.path.join(RESULTS_DIR, 'family_leaveout_results.xlsx')
res.to_excel(out, index=False)
print('saved', out, 'elapsed', round(time.time() - t0, 1), 's')
