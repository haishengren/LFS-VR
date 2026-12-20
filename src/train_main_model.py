"""Reproduce the reported test metrics with preprocessing fitted on the training rows only.

The 32-dimensional input is rebuilt from the 16-dimensional SMILES embedding
(which is independent of the scaler) and the 16 raw descriptors (T, p, phi plus
13 Mordred descriptors), with StandardScaler fitted on the training rows only.
This is the setting quoted in Table 2 of the manuscript.
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from _common import DATA_DIR, FEATURES_FILE, build_model

df = pd.read_excel(os.path.join(DATA_DIR, FEATURES_FILE))
split = df['dataset_type'].to_numpy()
train, test = split == 'train', split == 'test'

emb = np.zeros((len(df), 16))
for i in range(16):
    emb[:, i] = np.where(train, df['train_feature_%d' % i].to_numpy(float),
                         df['test_feature_%d' % i].to_numpy(float))
raw = df.iloc[:, 4:20].to_numpy(float)
y = df['LFS'].to_numpy(float)

scaler = StandardScaler().fit(raw[train])          # training partition only
X = np.hstack([emb, scaler.transform(raw)])
print('scaler fitted on %d training rows' % train.sum())

model = build_model().fit(X[train], y[train])
pred = model.predict(X[test])
print('test  R2 = %.4f   RMSE = %.3f cm/s   MAE = %.3f cm/s'
      % (r2_score(y[test], pred), np.sqrt(mean_squared_error(y[test], pred)),
         mean_absolute_error(y[test], pred)))
print('expected (manuscript Table 2): R2 = 0.9939, RMSE = 4.386, MAE = 2.521')
