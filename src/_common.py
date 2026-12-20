"""Shared paths, data loading and model definition for the LFS-VR reproduction scripts.

All paths are resolved relative to the repository root, so the scripts can be run
from any working directory:

    repository/
    ├─ data/
    ├─ models/
    ├─ results/
    └─ src/            <- this file lives here

Override the defaults with the environment variables LFS_DATA_DIR,
LFS_MODELS_DIR and LFS_RESULTS_DIR.
"""
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import VotingRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

DATA_DIR = os.environ.get('LFS_DATA_DIR') or os.path.join(ROOT, 'data')
MODELS_DIR = os.environ.get('LFS_MODELS_DIR') or os.path.join(ROOT, 'models')
RESULTS_DIR = os.environ.get('LFS_RESULTS_DIR') or os.path.join(ROOT, 'results')

FEATURES_FILE = 'features_with_predictions-3754.xlsx'
MODEL_FILE = 'voting_regressor_model-LFS-3754.pkl'

XGB_PARAMS = dict(max_depth=4, n_estimators=250, random_state=42,
                  learning_rate=0.25, min_child_weight=4)
SVR_PARAMS = dict(kernel='rbf', C=30000, gamma=0.1)


def ensure_results_dir():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    return RESULTS_DIR


def build_model():
    """VotingRegressor used throughout the paper (XGBoost 0.5 + SVR 0.5)."""
    return VotingRegressor(estimators=[
        ('xgboost', XGBRegressor(**XGB_PARAMS)),
        ('svr', SVR(**SVR_PARAMS))], weights=[0.5, 0.5])


def load_dataset():
    """Load the 3,754-point benchmark and rebuild the 32-dimensional input.

    Columns 20-51 hold the training features and 52-83 the test features, so the
    input for a row is selected by its split label; the last 32 columns of the
    file are not a usable feature block on their own.
    """
    df = pd.read_excel(os.path.join(DATA_DIR, FEATURES_FILE))
    split = df['dataset_type'].to_numpy()

    X = np.zeros((len(df), 32))
    for i in range(32):
        tr = df['train_feature_%d' % i].to_numpy(dtype=float)
        te = df['test_feature_%d' % i].to_numpy(dtype=float)
        X[:, i] = np.where(split == 'train', tr, te)

    y = df['LFS'].to_numpy(dtype=float)
    smiles = df['smiles'].to_numpy()
    return dict(df=df, X=X, y=y, smiles=smiles, split=split,
                train=split == 'train', test=split == 'test')
