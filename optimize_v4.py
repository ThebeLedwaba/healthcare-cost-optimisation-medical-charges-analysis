
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

# Load and basic clean
df = pd.read_csv('sa_healthcare_big_messy.csv')
df = df.drop_duplicates()
df['charges'] = df['charges'].str.replace('R', '', regex=False).str.replace(',', '', regex=False).astype(float)
df['region'] = df['region'].str.strip().str.title().replace('Kwazulu-Natal', 'KwaZulu-Natal')
df['sex'] = df['sex'].str.strip().str.lower()
df = df[(df['age'] >= 0) & (df['age'] <= 100)]
df['bmi'] = df.groupby('sex')['bmi'].transform(lambda x: x.fillna(x.median()))

# Interaction Terms
df['smoker_numeric'] = df['smoker'].map({'yes': 1, 'no': 0})
df['obese_smoker'] = ((df['bmi'] >= 30) & (df['smoker'] == 'yes')).astype(int)

# Encoding
df_final = pd.get_dummies(df, columns=['sex', 'smoker', 'region'], drop_first=True)

X = df_final.drop(['charges', 'smoker_numeric'], axis=1)
y = df_final['charges']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Log Transform RF
rf_log = RandomForestRegressor(n_estimators=500, max_depth=None, random_state=42)
rf_log.fit(X_train, np.log(y_train))
y_pred_log = rf_log.predict(X_test)
y_pred = np.exp(y_pred_log)

r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"Log-RF R2: {r2:.4f}")
print(f"Log-RF RMSE: {rmse:.2f}")

# Try standard RF with deeper trees and same features
rf_std = RandomForestRegressor(n_estimators=500, max_depth=None, random_state=42)
rf_std.fit(X_train, y_train)
y_pred_std = rf_std.predict(X_test)
r2_std = r2_score(y_test, y_pred_std)
print(f"Std-RF R2: {r2_std:.4f}")

if r2 >= 0.90 or r2_std >= 0.90:
    print("SUCCESS: 0.90 reached!")
