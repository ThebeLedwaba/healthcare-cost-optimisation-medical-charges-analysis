# SA Healthcare Data Analysis and Optimization

## Project Overview

This repository contains the code and resources for the EIARI4A Homework 1 assignment. The primary objective of this project is to clean, analyze, and model a South African healthcare dataset (`sa_healthcare_big_messy.csv`) to predict medical charges. The project focuses on data auditing, data cleaning, feature engineering, and training machine learning models to maximize the R-squared (R2) score.

## Directory Structure

* `sa_healthcare_big_messy.csv`: The raw dataset containing patient information, regions, smoking status, and medical charges.
* `audit_cleaning.py`: The initial script used for data auditing, deduplication, type casting, string harmonization, handling outliers, and missing value imputation.
* `optimize_v*.py`: Various iterations of optimization scripts aiming to improve the predictive model's performance by testing different feature engineering techniques (such as polynomial features and interaction terms) and different algorithms (Ridge Regression, Random Forest).
* `STUDENTNO_SURNAME_INITIALS_ANSWER_SHEET.md`: A template storing the results of the data audit, cleaning outcomes, and model performance metrics.
* `EIARI4A_Homework_1.pdf`: The assignment instruction document.
* `*.ipynb` and `*.zip`: Associated notebook and final submission archive template.

## Data Cleaning Steps

The data cleaning process involves several critical steps to ensure data quality before model training:
1. Deduplication: Removing duplicate records from the raw dataset.
2. Type Casting: Converting currency strings to numerical features (e.g., parsing the charges column).
3. String Harmonization: Standardizing categorical variables like region and sex.
4. Biological Validation: Removing age outliers (ensuring age falls between 0 and 100).
5. Smart Imputation: Filling missing BMI values using the median of the corresponding sex group.

## Feature Engineering and Modeling

To achieve an R2 score greater than 0.90, the project leverages advanced feature engineering:
* Interaction Terms: Creating features like `obese_smoker` to capture non-linear relationships.
* Polynomial Features: Exploring degree-3 polynomial transformations on continuous variables like age and BMI.
* Categorical Encoding: Using one-hot encoding for region, sex, and smoking status.

The final models evaluated include Linear Regression, Ridge Regression, and Random Forest Regressors, evaluated primarily based on their R-squared and Root Mean Squared Error (RMSE) metrics.

## Setup and Usage

1. Ensure you have Python installed, along with `pandas`, `numpy`, and `scikit-learn`.
2. Place `sa_healthcare_big_messy.csv` in the root directory.
3. Run `audit_cleaning.py` to see the initial data audit and baseline Random Forest performance.
4. Run `optimize_v13.py` (or other optimization scripts) to evaluate improved models using advanced feature engineering techniques.
