
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# Load and clean
df = pd.read_csv('sa_healthcare_big_messy.csv')
df = df.drop_duplicates()
df['charges'] = df['charges'].str.replace('R', '', regex=False).str.replace(',', '', regex=False).astype(float)
df['region'] = df['region'].str.strip().str.title().replace('Kwazulu-Natal', 'KwaZulu-Natal')
df['sex'] = df['sex'].str.strip().str.lower()
df = df[(df['age'] >= 0) & (df['age'] <= 100)]
df['bmi'] = df.groupby('sex')['bmi'].transform(lambda x: x.fillna(x.median()))

# Feature Engineering
df['is_smoker'] = (df['smoker'] == 'yes').astype(int)

# Poly 3 on Age and BMI
poly = PolynomialFeatures(degree=3, include_bias=False)
X_poly = poly.fit_transform(df[['age', 'bmi']])
X_poly_df = pd.DataFrame(X_poly, columns=poly.get_feature_names_out(['age', 'bmi']), index=df.index)

# Interactions with Smoker
for col in X_poly_df.columns:
    df[f'sm_x_{col}'] = df['is_smoker'] * X_poly_df[col]

# Children
df['children_sq'] = df['children'] ** 2

df_cat = pd.get_dummies(df[['sex', 'region']], drop_first=True)
X = pd.concat([X_poly_df, df[[c for c in df.columns if c.startswith('sm_x_')]], df[['children', 'children_sq', 'is_smoker']], df_cat], axis=1)
y = df['charges']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

ridge = RidgeCV(alphas=[0.1, 1.0, 10.0])
ridge.fit(X_train_s, y_train)
r2 = r2_score(y_test, ridge.predict(X_test_s))
print(f"Degree-3 Poly Ridge R2: {r2:.4f}")
