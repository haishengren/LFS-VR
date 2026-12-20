"""RP-3 validation: strict hold-out and the few-shot curve (manuscript Table 3, Table S9).

RP-3 is a surrogate blend with no counterpart in the 3,754-point training set.
The model is first trained on the single-component data alone (k = 0) and then
re-trained with k randomly chosen RP-3 points added, which shows how many
measurements of a new fuel are needed before the prediction becomes usable.

Data: data/datset1.xlsx, sheet 'Dataset_include_RP_3'
      rows 0-3753   : the 3,754 single-component points
      rows 3754-3851: the 98 RP-3 points
      columns 20-35 : embedding block, columns 36-51: condition + Mordred block
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from _common import DATA_DIR, RESULTS_DIR, build_model, ensure_results_dir

ds = pd.read_excel(os.path.join(DATA_DIR, 'datset1.xlsx'), sheet_name='Dataset_include_RP_3')
base_df, rp = ds.iloc[:3754], ds.iloc[3754:3852]

X0 = np.hstack([base_df.iloc[:, 20:36].to_numpy(float), base_df.iloc[:, 36:52].to_numpy(float)])
y0 = base_df.iloc[:, 3].to_numpy(float)
Xrp = np.hstack([rp.iloc[:, 20:36].to_numpy(float), rp.iloc[:, 36:52].to_numpy(float)])
yrp = rp.iloc[:, 3].to_numpy(float)


def score(yt, pred):
    return (float(r2_score(yt, pred)),
            float(np.sqrt(mean_squared_error(yt, pred))),
            float(mean_absolute_error(yt, pred)),
            float(np.mean(pred - yt)))


rows = []

print('=== strict hold-out: RP-3 excluded from training (k = 0) ===', flush=True)
r2, rmse, mae, bias = score(yrp, build_model().fit(X0, y0).predict(Xrp))
rows.append({'k_RP3_points_in_training': 0, 'n_predicted': int(len(yrp)),
             'R2': r2, 'RMSE_cm_s': rmse, 'MAE_cm_s': mae, 'bias_cm_s': bias})
print('k=0  n=%3d  R2=%7.4f  RMSE=%6.2f  MAE=%6.2f  bias=%6.2f' % (len(yrp), r2, rmse, mae, bias))

print('\n=== few-shot curve (k RP-3 points added, seed 42) ===', flush=True)
perm = np.random.RandomState(42).permutation(len(yrp))
for k in [2, 5, 10, 20, 49]:
    model = build_model().fit(np.vstack([X0, Xrp[perm[:k]]]),
                              np.concatenate([y0, yrp[perm[:k]]]))
    rest = perm[k:]
    r2, rmse, mae, bias = score(yrp[rest], model.predict(Xrp[rest]))
    rows.append({'k_RP3_points_in_training': k, 'n_predicted': int(len(rest)),
                 'R2': r2, 'RMSE_cm_s': rmse, 'MAE_cm_s': mae, 'bias_cm_s': bias})
    print('k=%-3d n=%3d  R2=%7.4f  RMSE=%6.2f  MAE=%6.2f  bias=%6.2f'
          % (k, len(rest), r2, rmse, mae, bias), flush=True)

ensure_results_dir()
out = os.path.join(RESULTS_DIR, 'rp3_validation_results.xlsx')
pd.DataFrame(rows).round(4).to_excel(out, index=False)
print('saved', out)
