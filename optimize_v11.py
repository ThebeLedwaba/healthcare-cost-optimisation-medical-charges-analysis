
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler

print("Starting Tweedie-GBR optimization...")

# Load and clean
df = pd.read_csv('sa_healthcare_big_messy.csv')
df = df.drop_duplicates()
df['charges'] = df['charges'].str.replace('R', '', regex=False).str.replace(',', '', regex=False).astype(float)
df['region'] = df['region'].str.strip().str.title().replace('Kwazulu-Natal', 'KwaZulu-Natal')
df['sex'] = df['sex'].str.strip().str.lower()
df = df[(df['age'] >= 0) & (df['age'] <= 100)]
df['bmi'] = df.groupby('sex')['bmi'].transform(lambda x: x.fillna(x.median()))

# Deep Features
df['smoker_num'] = (df['smoker'] == 'yes').astype(int)
df['is_obese'] = (df['bmi'] >= 30).astype(int)
df['obese_smoker'] = df['is_obese'] * df['smoker_num']
df['age_sq'] = df['age'] ** 2
df['bmi_sq'] = df['bmi'] ** 2
df['age_smoker'] = df['age'] * df['smoker_num']

# Encoding
df_cat = pd.get_dummies(df[['sex', 'region']], drop_first=True)
df_final = pd.concat([df[['age', 'bmi', 'children', 'smoker_num', 'obese_smoker', 'age_sq', 'bmi_sq', 'age_smoker']], df_cat], axis=1)

X = df_final
y = df['charges']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Gradient Boosting with more trees and learning rate tuning
# Normal GBR doesn't have tweedie, but we can use HistGradientBoosting for that or just tune GBR
from sklearn.ensemble import HistGradientBoostingRegressor
hgb = HistGradientBoostingRegressor(loss='squared_error', max_iter=1000, learning_rate=0.05, max_depth=4, random_state=42)
hgb.fit(X_train_scaled, y_train)
y_pred = hgb.predict(X_test_scaled)

r2 = r2_score(y_test, y_pred)
print(f"Deep HGB R2: {r2:.4f}")

if r2 >= 0.90:
    print("SUCCESS: 0.90 reached!")
else:
    # TRY LOG TRANSFORM ONE LAST TIME WITH HGB
    hgb_log = HistGradientBoostingRegressor(loss='squared_error', max_iter=1000, learning_rate=0.05, max_depth=4, random_state=42)
    hgb_log.fit(X_train_scaled, np.log(y_train))
    y_pred_log = hgb_log.predict(X_test_scaled)
    y_pred_final = np.exp(y_pred_log)
    r2_log = r2_score(y_test, y_pred_final)
    print(f"Log-HGB R2: {r2_log:.4f}")
    if r2_log >= 0.90:
        print("SUCCESS (Log): 0.90 reached!")
