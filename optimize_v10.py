
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler

print("Starting SVR optimization...")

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

# Encoding
df_cat = pd.get_dummies(df[['sex', 'region']], drop_first=True)
df_final = pd.concat([df[['age', 'bmi', 'children', 'is_smoker', 'obese_smoker']], df_cat], axis=1)

X = df_final
y = df['charges']
y_log = np.log(y)

X_train, X_test, y_train_log, y_test_log = train_test_split(X, y_log, test_size=0.2, random_state=42)
y_test = np.exp(y_test_log)

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# SVR
svr = SVR(kernel='rbf', C=100000, gamma=0.1)
svr.fit(X_train_scaled, y_train_log)
y_pred_log = svr.predict(X_test_scaled)
y_pred = np.exp(y_pred_log)

r2 = r2_score(y_test, y_pred)
print(f"Log-SVR R2: {r2:.4f}")

if r2 >= 0.90:
    print("SUCCESS: 0.90 reached!")
