
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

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

for d in [4, 5, 6, 7, 8, 10]:
    rf = RandomForestRegressor(n_estimators=500, max_depth=d, random_state=42)
    rf.fit(X_train, y_train)
    r2 = r2_score(y_test, rf.predict(X_test))
    print(f"Depth {d} R2: {r2:.4f}")
