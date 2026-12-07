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

print('\n=== R3: Isolation Forest, contamination=0.02 ===')
model = IsolationForest(n_estimators=200, contamination=0.02, random_state=42)
model.fit(X)
print('Model:', model)
df['label'] = model.predict(X)
df['score'] = model.decision_function(X)
print(df['label'].value_counts())
print(f"Flagged rows (label = -1): {(df['label'] == -1).sum()} | expected about 0.02 x {len(df)} = {0.02 * len(df):.0f}")

print('\n=== R4: flags against the answer key ===')
print(pd.crosstab(df['is_injected'], df['label']))
caught = ((df['is_injected'] == 1) & (df['label'] == -1)).sum()
false_alarms = ((df['is_injected'] == 0) & (df['label'] == -1)).sum()
print(f'Planted rows flagged: {caught} of 30 | normal rows flagged (false alarms): {false_alarms}')
print('10 lowest-score flagged rows (lower score = stranger):')
print(df[df['label'] == -1].sort_values('score').head(10))

print('\n=== R5: second model, contamination=0.05 ===')
model_05 = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
model_05.fit(X)
print('Model:', model_05)
df['label_05'] = model_05.predict(X)
df['score_05'] = model_05.decision_function(X)
print(pd.crosstab(df['is_injected'], df['label_05']))
flagged_05 = (df['label_05'] == -1).sum()
caught_05 = ((df['is_injected'] == 1) & (df['label_05'] == -1)).sum()
false_alarms_05 = ((df['is_injected'] == 0) & (df['label_05'] == -1)).sum()
print(f'Flagged rows: {flagged_05} | planted rows flagged: {caught_05} of 30 | false alarms: {false_alarms_05} '
      f'({false_alarms_05 / flagged_05:.0%} of the flags)')
print(f"Every row flagged at 0.02 is also flagged at 0.05: {(df.loc[df['label'] == -1, 'label_05'] == -1).all()}")
print(f"Same row ranking in both models (scores differ by a constant): {np.ptp(df['score'] - df['score_05']) < 1e-9}")
print(f'Review capacity: about {CAPACITY} per batch | 0.02 flags {(df["label"] == -1).sum()} | 0.05 flags {flagged_05}')
