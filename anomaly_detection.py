import numpy as np
import pandas as pd
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sklearn
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(42)
normal = pd.DataFrame({
    'amount': rng.normal(300, 80, 1470).round(2),
    'hour': rng.integers(9, 22, 1470),
    'items': rng.integers(1, 6, 1470),
    'distance_km': np.clip(rng.normal(8, 3, 1470), 0.5, None).round(1),
})
normal['is_injected'] = 0
odd = pd.DataFrame({
    'amount': rng.uniform(2000, 5000, 30).round(2),
    'hour': rng.integers(0, 5, 30),
    'items': rng.integers(15, 40, 30),
    'distance_km': rng.uniform(25, 60, 30).round(1),
})
odd['is_injected'] = 1
df = pd.concat([normal, odd], ignore_index=True)

OUT = Path(__file__).resolve().parent
CAPACITY = 40
pd.set_option('display.width', 120)
print(f'scikit-learn {sklearn.__version__} | pandas {pd.__version__} | numpy {np.__version__}')

print('\n=== R1: practice batch ===')
print('Shape:', df.shape)
print(df.describe())
print(f"Max amount {df['amount'].max():.2f} vs median amount {df['amount'].median():.2f}")
print('is_injected counts:', df['is_injected'].value_counts().sort_index().to_dict())

print('\n=== R2: features ===')
features = ['amount', 'hour', 'items', 'distance_km']
X = df[features]  # is_injected is the answer key: it is only for checking, inside X it would leak the answer
assert 'is_injected' not in X.columns
print('Columns in X:', list(X.columns), '| shape:', X.shape)
