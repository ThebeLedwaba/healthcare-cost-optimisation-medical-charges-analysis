
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler

print("Starting deep optimization...")

# Load and clean
df = pd.read_csv('sa_healthcare_big_messy.csv')
df = df.drop_duplicates()
df['charges'] = df['charges'].str.replace('R', '', regex=False).str.replace(',', '', regex=False).astype(float)
df['region'] = df['region'].str.strip().str.title().replace('Kwazulu-Natal', 'KwaZulu-Natal')
df['sex'] = df['sex'].str.strip().str.lower()
df = df[(df['age'] >= 0) & (df['age'] <= 100)]
df['bmi'] = df.groupby('sex')['bmi'].transform(lambda x: x.fillna(x.median()))

print(f"Cleaned dataset: {df.shape}")

# 1. Feature Engineering
df['smoker_num'] = df['smoker'].map({'yes': 1, 'no': 0})
df['is_obese'] = (df['bmi'] >= 30).astype(int)
df['obese_smoker'] = df['is_obese'] * df['smoker_num']
df['age_smoker'] = df['age'] * df['smoker_num']

# Non-linear
df['age_sq'] = df['age'] ** 2
df['bmi_sq'] = df['bmi'] ** 2

# Categories
df['age_cat'] = pd.cut(df['age'], bins=[0, 30, 45, 60, 100], labels=['young', 'middle', 'senior', 'elderly'])

# Encoding
df_final = pd.get_dummies(df, columns=['sex', 'smoker', 'region', 'age_cat'], drop_first=True)

X = df_final.drop(['charges', 'smoker_num', 'is_obese'], axis=1)
y = df_final['charges']

# Standardize
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

print("Training XGBoost...")
xgb_model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
xgb_model.fit(X_train, y_train)
y_pred_xgb = xgb_model.predict(X_test)
r2_xgb = r2_score(y_test, y_pred_xgb)
print(f"XGBoost R2: {r2_xgb:.4f}")

print("Training HistGradientBoosting...")
hgb = HistGradientBoostingRegressor(loss='poisson', max_iter=100, random_state=42)
hgb.fit(X_train, y_train)
r2_hgb = r2_score(y_test, hgb.predict(X_test))
print(f"HGB (Poisson) R2: {r2_hgb:.4f}")
