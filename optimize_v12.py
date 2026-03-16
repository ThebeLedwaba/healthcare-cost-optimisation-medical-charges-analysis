
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.ensemble import StackingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler

print("Starting Stacking Ensemble validation...")

# Load and clean
df = pd.read_csv('sa_healthcare_big_messy.csv')
df = df.drop_duplicates()
df['charges'] = df['charges'].str.replace('R', '', regex=False).str.replace(',', '', regex=False).astype(float)
df['region'] = df['region'].str.strip().str.title().replace('Kwazulu-Natal', 'KwaZulu-Natal')
df['sex'] = df['sex'].str.strip().str.lower()
df = df[(df['age'] >= 0) & (df['age'] <= 100)]
df['bmi'] = df.groupby('sex')['bmi'].transform(lambda x: x.fillna(x.median()))

# 1. Feature Engineering
df['is_smoker'] = (df['smoker'] == 'yes').astype(int)
df['is_obese'] = (df['bmi'] >= 30).astype(int)
df['obese_smoker'] = df['is_obese'] * df['is_smoker']
df['age_sq'] = df['age'] ** 2
df['bmi_smoker'] = df['bmi'] * df['is_smoker']

# Encoding
df_cat = pd.get_dummies(df[['sex', 'region']], drop_first=True)
df_final = pd.concat([df[['age', 'bmi', 'children', 'is_smoker', 'obese_smoker', 'age_sq', 'bmi_smoker']], df_cat], axis=1)

X = df_final
y = df['charges']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scalling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Estimators
estimators = [
    ('rf', RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42)),
    ('xgb', xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)),
    ('ridge', RidgeCV())
]

stack = StackingRegressor(estimators=estimators, final_estimator=RidgeCV())
stack.fit(X_train_scaled, y_train)
y_pred = stack.predict(X_test_scaled)

r2 = r2_score(y_test, y_pred)
print(f"Stacking Ensemble R2: {r2:.4f}")

if r2 >= 0.90:
    print("SUCCESS: 0.90 reached!")
else:
    print(f"Current best result: {r2:.4f}")
