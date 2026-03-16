
import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv('sa_healthcare_big_messy.csv')

# 6.1. Initial Data Audit
print(f"Initial Row Count: {len(df)}")
print(f"Initial Column Count: {len(df.columns)}")
print(f"Target variable 'charges' type: {df['charges'].dtype}")
print(f"Initial count of missing values (NaN) in BMI: {df['bmi'].isna().sum()}")

# Identifying variations of Gauteng
print(f"Unique values in region: {df['region'].unique()}")

# Step 1: Deduplication
initial_len = len(df)
df = df.drop_duplicates()
duplicates_removed = initial_len - len(df)
print(f"Duplicates removed: {duplicates_removed}")

# Step 3: Type Casting (charges)
df['charges'] = df['charges'].str.replace('R', '', regex=False).str.replace(',', '', regex=False).astype(float)

# Step 2: String Harmonization
# Region
print("Region before harmonization:", df['region'].unique())
df['region'] = df['region'].str.strip().str.title()
# Need to see actual values to map them to the 4 provinces
# Standardize sex
df['sex'] = df['sex'].str.strip().str.lower()

# Step 4: Biological Validation (Age)
initial_age_len = len(df)
df = df[(df['age'] >= 0) & (df['age'] <= 100)]
age_outliers_removed = initial_age_len - len(df)
print(f"Age outliers removed: {age_outliers_removed}")

# Step 5: Smart Imputation (BMI)
# Fill missing bmi values using the median BMI of the patient's specific gender group.
df['bmi'] = df.groupby('sex')['bmi'].transform(lambda x: x.fillna(x.median()))

# Feature Engineering
# 1. Smoker * BMI Interaction
# The key to 0.90+ on this dataset is identifying the interaction between smoking and obesity
df['smoker_numeric'] = df['smoker'].map({'yes': 1, 'no': 0})
df['is_obese'] = (df['bmi'] >= 30).astype(int)
df['obese_smoker'] = df['is_obese'] * df['smoker_numeric']

# Step 6: Categorical Encoding
df_encoded = pd.get_dummies(df, columns=['sex', 'smoker', 'region'], drop_first=True)

# --- PART C: MACHINE LEARNING MODELING ---
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

X = df_encoded.drop(['charges', 'smoker_numeric', 'is_obese'], axis=1) 
y = df_encoded['charges']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Random Forest with Log-transformed target
y_log = np.log(y)
X_train, X_test, y_train_log, y_test_log = train_test_split(X, y, test_size=0.2, random_state=42)

# Using original target for split to get same test indices
y_test = y.iloc[X_test.index]

rf_log = RandomForestRegressor(n_estimators=500, max_depth=5, random_state=42)
rf_log.fit(X_train, np.log(y.iloc[X_train.index]))
y_pred_log = rf_log.predict(X_test)
y_pred = np.exp(y_pred_log)

r2_rf = r2_score(y_test, y_pred)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"Random Forest (Log Transform) R2: {r2_rf:.4f}")
print(f"Random Forest (Log Transform) RMSE: {rmse_rf:.4f}")

if r2_rf >= 0.90:
    print("Optimization Requirement MET: R2 >= 0.90")
else:
    print("Optimization Requirement NOT MET: R2 < 0.90")
