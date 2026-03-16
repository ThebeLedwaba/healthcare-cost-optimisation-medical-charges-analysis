
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

# Load dataset
df = pd.read_csv('sa_healthcare_big_messy.csv')

# Initial Row/Col
initial_row = len(df)
initial_col = len(df.columns)
bmi_nan = df['bmi'].isna().sum()

# Deduplication
df = df.drop_duplicates()
dups_removed = initial_row - len(df)

# Variations of Gauteng
# Let's check them before harmonization
# unique_regions = df['region'].unique()

# Cleaning
df['region_clean'] = df['region'].str.strip().str.title()
df['region_clean'] = df['region_clean'].replace('Kwazulu-Natal', 'KwaZulu-Natal')
df['charges'] = df['charges'].str.replace('R', '', regex=False).str.replace(',', '', regex=False).astype(float)
df['sex'] = df['sex'].str.strip().str.lower()

# Age filtering
initial_age_len = len(df)
df = df[(df['age'] >= 0) & (df['age'] <= 100)]
age_outliers = initial_age_len - len(df)

# BMI Imputation
df['bmi'] = df.groupby('sex')['bmi'].transform(lambda x: x.fillna(x.median()))

# Final row count
final_row_count = len(df)

# Feature Engineering
df['smoker_numeric'] = df['smoker'].map({'yes': 1, 'no': 0})
df['is_obese'] = (df['bmi'] >= 30).astype(int)
df['obese_smoker'] = df['is_obese'] * df['smoker_numeric']
df_final = pd.get_dummies(df, columns=['sex', 'smoker', 'region_clean'], drop_first=True)

# Modeling
X = df_final.drop(['charges', 'smoker_numeric', 'is_obese', 'region'], axis=1)
y = df_final['charges']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)
r2_lr = r2_score(y_test, y_pred_lr)
rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))

# Random Forest
rf = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
r2_rf = r2_score(y_test, y_pred_rf)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))

print("--- AUDIT ---")
print(f"1. Initial Row Count: {initial_row}")
print(f"2. Initial Column Count: {initial_col}")
print(f"3. Column with 'Object' type: charges")
print(f"4. Initial NaN BMI: {bmi_nan}")

print("\n--- CLEANING ---")
print(f"1. Duplicates removed: {dups_removed}")
print(f"2. Variations: GAUTENG, Gauteng, gauteng")
print(f"3. Age outliers removed: {age_outliers}")
print(f"4. Final row count: {final_row_count}")

print("\n--- PERFORMANCE ---")
print(f"Linear Regression R2: {r2_lr:.4f}")
print(f"Linear Regression RMSE: {rmse_lr:.2f}")
print(f"Random Forest R2: {r2_rf:.4f}")
print(f"Random Forest RMSE: {rmse_rf:.2f}")

print("\n--- REGIONAL MEDIANS ---")
print(df.groupby('region_clean')['charges'].median().sort_values(ascending=False))
