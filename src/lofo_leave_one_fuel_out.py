"""Leave-one-fuel-out validation over the 39 single-component fuels (Table S8).

Each fuel is withheld in turn; the model is retrained on the remaining fuels and
used to predict every measurement of the held-out fuel. Metrics are therefore
computed on unseen fuels, not on unseen conditions of a known fuel.
"""
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from _common import RESULTS_DIR, build_model, ensure_results_dir, load_dataset

# A fuel with a single measurement leaves R^2 undefined; MAE is still valid.
warnings.filterwarnings('ignore', category=UndefinedMetricWarning)

data = load_dataset()
X, y, smiles = data['X'], data['y'], data['smiles']

fuels = np.unique(smiles)
rows = []
t0 = time.time()

for fuel in fuels:
    held = smiles == fuel
    model = build_model().fit(X[~held], y[~held])
    pred = model.predict(X[held])
    yt = y[held]
    rows.append({
        'SMILES': fuel,
        'n': int(held.sum()),
        'R2': float(r2_score(yt, pred)) if held.sum() >= 2 else float('nan'),
        'RMSE_cm_s': float(np.sqrt(mean_squared_error(yt, pred))),
        'MAE_cm_s': float(mean_absolute_error(yt, pred)),
        'MAPE_percent': float(np.mean(np.abs((yt - pred) / yt)) * 100),
    })
    print('%-24s n=%3d  R2=%7.3f  RMSE=%7.2f  MAE=%7.2f'
          % (fuel, held.sum(), rows[-1]['R2'], rows[-1]['RMSE_cm_s'], rows[-1]['MAE_cm_s']),
          flush=True)

res = pd.DataFrame(rows).sort_values('MAE_cm_s', ascending=False)
summary = {
    'n_fuels': int(len(res)),
    'mean_MAE_cm_s': float(res['MAE_cm_s'].mean()),
    'median_MAE_cm_s': float(res['MAE_cm_s'].median()),
    'worst_fuel': str(res.iloc[0]['SMILES']), 'worst_MAE_cm_s': float(res.iloc[0]['MAE_cm_s']),
    'best_fuel': str(res.iloc[-1]['SMILES']), 'best_MAE_cm_s': float(res.iloc[-1]['MAE_cm_s']),
    'mean_RMSE_cm_s': float(res['RMSE_cm_s'].mean()),
    'mean_R2': float(np.nanmean(res['R2'])),
    'n_R2_above_0.8': int((res['R2'] > 0.8).sum()),
    'n_R2_at_or_below_0': int((res['R2'] <= 0).sum()),
}
summary['fraction_R2_above_0.8_percent'] = 100.0 * summary['n_R2_above_0.8'] / summary['n_fuels']
summary = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in summary.items()}

ensure_results_dir()
xlsx = os.path.join(RESULTS_DIR, 'lofo_full_results.xlsx')
res.to_excel(xlsx, index=False)
with open(os.path.join(RESULTS_DIR, 'lofo_summary.json'), 'w', encoding='utf-8') as fh:
    json.dump(summary, fh, ensure_ascii=False, indent=1)

print('SUMMARY', json.dumps(summary, ensure_ascii=False))
print('saved', xlsx, 'elapsed', round(time.time() - t0, 1), 's')
