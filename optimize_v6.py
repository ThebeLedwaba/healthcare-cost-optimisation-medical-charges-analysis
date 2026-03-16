
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler

# Load and clean
df = pd.read_csv('sa_healthcare_big_messy.csv')
df = df.drop_duplicates()
df['charges'] = df['charges'].str.replace('R', '', regex=False).str.replace(',', '', regex=False).astype(float)
df['region'] = df['region'].str.strip().str.title().replace('Kwazulu-Natal', 'KwaZulu-Natal')
df['sex'] = df['sex'].str.strip().str.lower()
df = df[(df['age'] >= 0) & (df['age'] <= 100)]
df['bmi'] = df.groupby('sex')['bmi'].transform(lambda x: x.fillna(x.median()))

# 1. Deep Feature Engineering
df['smoker_numeric'] = df['smoker'].map({'yes': 1, 'no': 0})
df['is_obese'] = (df['bmi'] >= 30).astype(int)

# Interactions
df['smoker_age'] = df['smoker_numeric'] * df['age']
df['smoker_bmi'] = df['smoker_numeric'] * df['bmi']
df['smoker_obese'] = df['smoker_numeric'] * df['is_obese']
df['age_sq'] = df['age'] ** 2
df['bmi_sq'] = df['bmi'] ** 2

# Treatment of 'children' as categorical if few unique values
# print(df['children'].value_counts())

# Encoding
df_final = pd.get_dummies(df, columns=['sex', 'smoker', 'region'], drop_first=True)

X = df_final.drop(['charges', 'smoker_numeric', 'is_obese'], axis=1) # Remove helpers
y = df_final['charges']

# Scaling (helpful for some models)
# scaler = StandardScaler()
# X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# HistGradientBoostingRegressor often works great on small-to-medium tabular data
hgbr = HistGradientBoostingRegressor(random_state=42)

param_grid = {
    'max_iter': [100, 200, 500],
    'learning_rate': [0.01, 0.05, 0.1],
    'max_depth': [3, 5, 7, None],
    'l2_regularization': [0, 0.1, 1.0],
    'max_leaf_nodes': [15, 31, 63]
}

grid = GridSearchCV(hgbr, param_grid, cv=5, scoring='r2', n_jobs=-1)
grid.fit(X_train, y_train)

print(f"Best Params: {grid.best_params_}")
y_pred = grid.predict(X_test)
r2 = r2_score(y_test, y_pred)
print(f"Deep HGBR R2: {r2:.4f}")

if r2 >= 0.90:
    print("Optimization Goal REACHED!")
else:
    # Try one more: Linear Regression with even more interactions
    from sklearn.preprocessing import PolynomialFeatures
    poly = PolynomialFeatures(degree=2, interaction_only=False, include_bias=False)
    X_poly = poly.fit_transform(X)
    X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(X_poly, y, test_size=0.2, random_state=42)
    
    from sklearn.linear_model import Ridge
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train_p, y_train_p)
    r2_ridge = r2_score(y_test_p, ridge.predict(X_test_p))
    print(f"Poly-Ridge R2: {r2_ridge:.4f}")
