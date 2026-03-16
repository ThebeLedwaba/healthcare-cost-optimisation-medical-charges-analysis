
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import LabelEncoder

# Load and clean (exact same cleaning as before to be safe)
df = pd.read_csv('sa_healthcare_big_messy.csv')
df = df.drop_duplicates()
df['charges'] = df['charges'].str.replace('R', '', regex=False).str.replace(',', '', regex=False).astype(float)
df['region'] = df['region'].str.strip().str.title().replace('Kwazulu-Natal', 'KwaZulu-Natal')
df['sex'] = df['sex'].str.strip().str.lower()
df = df[(df['age'] >= 0) & (df['age'] <= 100)]
df['bmi'] = df.groupby('sex')['bmi'].transform(lambda x: x.fillna(x.median()))

# 1. Advanced Feature Engineering
df['smoker_num'] = df['smoker'].map({'yes': 1, 'no': 0})
df['is_obese'] = (df['bmi'] >= 30).astype(int)

# Bins
df['age_bin'] = pd.cut(df['age'], bins=[0, 18, 35, 50, 100], labels=['teen', 'young', 'adult', 'senior'])
df['bmi_bin'] = pd.cut(df['bmi'], bins=[0, 18.5, 24.9, 29.9, 100], labels=['underweight', 'ideal', 'overweight', 'obese'])

# High impact interactions
df['smoker_age'] = df['smoker_num'] * df['age']
df['smoker_bmi'] = df['smoker_num'] * df['bmi']
df['obese_smoker'] = df['is_obese'] * df['smoker_num']

# Encoding
df_encoded = pd.get_dummies(df, columns=['sex', 'smoker', 'region', 'age_bin', 'bmi_bin'], drop_first=True)

X = df_encoded.drop(['charges', 'smoker_num', 'is_obese'], axis=1)
y = df_encoded['charges']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# XGBoost with Log-Transform Target (internally or externally)
# Using log transform
y_train_log = np.log(y_train)

param_grid = {
    'n_estimators': [100, 300, 500],
    'learning_rate': [0.01, 0.05, 0.1],
    'max_depth': [3, 4, 5],
    'colsample_bytree': [0.8, 1.0],
    'subsample': [0.8, 1.0]
}

clf = xgb.XGBRegressor(random_state=42)
grid = GridSearchCV(clf, param_grid, cv=5, scoring='r2', n_jobs=-1)
grid.fit(X_train, y_train_log)

best_model = grid.best_estimator_
y_pred_log = best_model.predict(X_test)
y_pred = np.exp(y_pred_log)

r2 = r2_score(y_test, y_pred)
print(f"XGBoost (Log-Target) R2: {r2:.4f}")
print(f"XGBoost (Log-Target) RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.2f}")

# Also try original target
clf_orig = xgb.XGBRegressor(random_state=42)
grid_orig = GridSearchCV(clf_orig, param_grid, cv=5, scoring='r2', n_jobs=-1)
grid_orig.fit(X_train, y_train)
r2_orig = r2_score(y_test, grid_orig.predict(X_test))
print(f"XGBoost (Original Target) R2: {r2_orig:.4f}")

if r2 >= 0.90 or r2_orig >= 0.90:
    print("TARGET REACHED!")
else:
    print("STILL UNDER TARGET. Exploring polynomials on top of XGBoost.")
