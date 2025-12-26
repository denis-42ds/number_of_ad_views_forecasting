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
TEST_DATA_PATH = DATA_DIR / 'doc-1766653696.csv'

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5