
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# Load and basic clean
df = pd.read_csv('sa_healthcare_big_messy.csv')
df = df.drop_duplicates()
df['charges'] = df['charges'].str.replace('R', '', regex=False).str.replace(',', '', regex=False).astype(float)
df['region'] = df['region'].str.strip().str.title().replace('Kwazulu-Natal', 'KwaZulu-Natal')
df['sex'] = df['sex'].str.strip().str.lower()
df = df[(df['age'] >= 0) & (df['age'] <= 100)]
df['bmi'] = df.groupby('sex')['bmi'].transform(lambda x: x.fillna(x.median()))

# Comprehensive Feature Engineering for Linear Regression
df['smoker_numeric'] = df['smoker'].map({'yes': 1, 'no': 0})
df['is_obese'] = (df['bmi'] >= 30).astype(int)

# Key interactions for medical data
df['smoker_age'] = df['smoker_numeric'] * df['age']
df['smoker_bmi'] = df['smoker_numeric'] * df['bmi']
df['smoker_obese'] = df['smoker_numeric'] * df['is_obese']
df['smoker_obese_bmi'] = df['smoker_numeric'] * df['is_obese'] * df['bmi']

# Encoding
df_final = pd.get_dummies(df, columns=['sex', 'smoker', 'region'], drop_first=True)

X = df_final.drop(['charges', 'smoker_numeric', 'is_obese'], axis=1)
y = df_final['charges']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)

r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"Enhanced Linear Regression R2: {r2:.4f}")
print(f"Enhanced Linear Regression RMSE: {rmse:.2f}")

if r2 >= 0.90:
    print("SUCCESS: Target 0.90 reached!")
elif r2 >= 0.88:
    print("CLOSE: R2 is above 0.88.")
else:
    print("STILL LOW: R2 is below 0.88.")
