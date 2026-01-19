# src/config.py

import os
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / 'data'
SUBMISSIONS_DIR = BASE_DIR / 'submissions'
MODELS_DIR = BASE_DIR / 'models'
NOTEBOOKS_DIR = BASE_DIR / 'notebooks'
SRC_DIR = BASE_DIR / 'src'
ASSETS_DIR = BASE_DIR / 'assets'

TRAIN_DATA_PATH = DATA_DIR / 'doc-1766653704.csv'
LEAK_TEST_DATA_PATH = DATA_DIR / 'doc-1766653696.csv'
TEST_DATA_PATH = DATA_DIR / 'doc-1768808876.csv' #'doc-1767096780.csv'

START_POINT = '2023-01-01'
RANDOM_STATE = 42
TEST_SIZE = 0.15
CV_FOLDS = 5
