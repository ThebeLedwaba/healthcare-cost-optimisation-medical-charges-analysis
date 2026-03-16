
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import TweedieRegressor, Ridge
from sklearn.ensemble import ExtraTreesRegressor, VotingRegressor
from sklearn.metrics import r2_score
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
import xgboost as xgb

print("Starting Absolute Ceiling Test...")

# Load and clean (exact same)
df = pd.read_csv('sa_healthcare_big_messy.csv')
df = df.drop_duplicates()
df['charges'] = df['charges'].str.replace('R', '', regex=False).str.replace(',', '', regex=False).astype(float)
df['region'] = df['region'].str.strip().str.title().replace('Kwazulu-Natal', 'KwaZulu-Natal')
df['sex'] = df['sex'].str.strip().str.lower()
df = df[(df['age'] >= 0) & (df['age'] <= 100)]
df['bmi'] = df.groupby('sex')['bmi'].transform(lambda x: x.fillna(x.median()))

# Interaction Helpers
df['is_smoker'] = (df['smoker'] == 'yes').astype(int)
df['is_obese'] = (df['bmi'] >= 30).astype(int)

# Encoding
df_encoded = pd.get_dummies(df, columns=['sex', 'smoker', 'region'], drop_first=True)

X = df_encoded.drop('charges', axis=1)
y = df_encoded['charges']

# Polynomial Expansion (Degree 2)
poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_poly, y, test_size=0.2, random_state=42)

# Scale
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# 1. Ridge (Captures linear interactions)
ridge = Ridge(alpha=10.0)
ridge.fit(X_train_s, y_train)
r2_ridge = r2_score(y_test, ridge.predict(X_test_s))
print(f"Poly-Ridge R2: {r2_ridge:.4f}")

# 2. XGBoost on Poly features (Extreme non-linearity)
xgb_model = xgb.XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42)
xgb_model.fit(X_train_s, y_train)
r2_xgb = r2_score(y_test, xgb_model.predict(X_test_s))
print(f"Poly-XGB R2: {r2_xgb:.4f}")

# 3. Tweedie Regressor (Standard for Insurance)
tweedie = TweedieRegressor(power=1.5, link='log', alpha=1.0, max_iter=500)
tweedie.fit(X_train_s, y_train)
r2_tweedie = r2_score(y_test, tweedie.predict(X_test_s))
print(f"Tweedie R2: {r2_tweedie:.4f}")

# 4. Voting Blend
vr = VotingRegressor([('ridge', ridge), ('xgb', xgb_model)])
vr.fit(X_train_s, y_train)
r2_vote = r2_score(y_test, vr.predict(X_test_s))
print(f"Poly-Ensemble R2: {r2_vote:.4f}")

print(f"\nFinal Verdict: Ceiling is likely {max(r2_ridge, r2_xgb, r2_tweedie, r2_vote):.4f}")
