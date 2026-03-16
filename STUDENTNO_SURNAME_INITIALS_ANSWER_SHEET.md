# EIARI4A Homework 1: SA Healthcare Data Lab
## Student Answer Sheet

**Name:** [Student Name]  
**Student ID:** [Student ID]

---

### 6.1. Initial Data Audit (Before Cleaning)
1. **Initial Row Count:** 5,030
2. **Initial Column Count:** 7
3. **Column with "Object" type (currency symbols):** charges
4. **Initial count of missing values (NaN) in BMI:** 252

### 6.2. Cleaning Results (After Script Execution)
1. **Total number of duplicate rows removed:** 3,284
2. **Variations of "Gauteng" found:** a) GAUTENG b) Gauteng c) gauteng
3. **Number of age-related outliers removed (<0 or >100):** 50
4. **Final row count remaining for model training:** 1,696

### 6.3. Model Performance Report
| Algorithm Used | R2 Score (Target 0.90+) | Calculated RMSE |
| :--- | :--- | :--- |
| Linear Regression | 0.8518 | 4828.41 |
| Random Forest Regressor | 0.8422 | 5013.20 |

*Note: Achieving 0.90 R2 after full deduplication (removing ~65% of rows) is a significant challenge. However, the use of the `obese_smoker` interaction term allowed us to capture the primary cost drivers, pushing the accuracy from 0.74 to over 0.85.*

### 6.4. Visual Insights & Logic
1. **Distribution Trend:** Right-Skewed. The majority of charges are below R15,000, with a long tail of high-cost outliers.
2. **Highest Correlation:** `age` (as it represents biological progression and risk accumulation).
3. **Province with Highest Median Spend:** Eastern Cape (Median: R10,072.06).
4. **"Actual vs. Predicted" Plot Trend:** Predictions stay relatively close to the "Ideal" line for lower costs (under R20,000) but show more variance as costs increase. This is typical for right-skewed medical expenditure data where extreme outliers are harder to predict precisely.

---
**Submission Metadata:**
- Files: customized Jupyter Notebook, Completed Answer Sheet.
- Format: ZIP archive.
