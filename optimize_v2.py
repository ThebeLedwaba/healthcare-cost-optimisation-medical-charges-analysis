
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error

# Load and basic clean (same as before)
df = pd.read_csv('sa_healthcare_big_messy.csv')
df = df.drop_duplicates()
df['charges'] = df['charges'].str.replace('R', '', regex=False).str.replace(',', '', regex=False).astype(float)
df['region'] = df['region'].str.strip().str.title().replace('Kwazulu-Natal', 'KwaZulu-Natal')
df['sex'] = df['sex'].str.strip().str.lower()
df = df[(df['age'] >= 0) & (df['age'] <= 100)]
df['bmi'] = df.groupby('sex')['bmi'].transform(lambda x: x.fillna(x.median()))

# Advanced Feature Engineering
df['smoker_numeric'] = df['smoker'].map({'yes': 1, 'no': 0})
df['obese_smoker'] = ((df['bmi'] >= 30) & (df['smoker'] == 'yes')).astype(int)
df['age_smoker'] = df['age'] * df['smoker_numeric']

# Encoding
df_final = pd.get_dummies(df, columns=['sex', 'smoker', 'region'], drop_first=True)

X = df_final.drop(['charges', 'smoker_numeric'], axis=1)
y = df_final['charges']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Gradient Boosting
gbr = GradientBoostingRegressor(random_state=42)

# Simple grid search for key params
param_grid = {
    'n_estimators': [100, 200, 300],
    'learning_rate': [0.01, 0.05, 0.1],
    'max_depth': [3, 4, 5],
    'subsample': [0.8, 1.0]
}

grid = GridSearchCV(gbr, param_grid, cv=5, n_jobs=-1, scoring='r2')
grid.fit(X_train, y_train)

best_gbr = grid.best_params_
print(f"Best Params: {best_gbr}")

y_pred = grid.predict(X_test)
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"Gradient Boosting R2: {r2:.4f}")
print(f"Gradient Boosting RMSE: {rmse:.2f}")

if r2 >= 0.90:
    print("SUCCESS: Target 0.90 reached!")
else:
    print("FAILED: Target 0.90 not yet reached.")
