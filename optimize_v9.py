
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler, PolynomialFeatures

print("Starting Polynomial Ridge optimization...")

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

# Polynomial features for age and bmi
poly = PolynomialFeatures(degree=2, include_bias=False)
cont_feats = poly.fit_transform(df[['age', 'bmi']])
cont_feat_names = poly.get_feature_names_out(['age', 'bmi'])
cont_df = pd.DataFrame(cont_feats, columns=cont_feat_names, index=df.index)

# Interactions with Smoker (Crucial)
for col in cont_feat_names:
    df[f'smoker_{col}'] = df['is_smoker'] * cont_df[col]

# Combine all
df_model = pd.concat([df[['charges', 'is_smoker', 'children']], cont_df], axis=1)

# Add remaining categorical
df_cat = pd.get_dummies(df[['sex', 'region']], drop_first=True)
df_final = pd.concat([df_model, df_cat], axis=1)

# Interaction cols (smoker_age, smoker_bmi, etc.) were already added to df
smoker_inter_cols = [c for c in df.columns if c.startswith('smoker_')]
df_final = pd.concat([df_final, df[smoker_inter_cols]], axis=1)

X = df_final.drop('charges', axis=1)
y = df_final['charges']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Ridge
ridge = Ridge(alpha=0.5)
ridge.fit(X_train, y_train)
y_pred = ridge.predict(X_test)
r2 = r2_score(y_test, y_pred)
print(f"Polynomial Ridge R2: {r2:.4f}")

if r2 >= 0.90:
    print("SUCCESS: 0.90 reached!")
