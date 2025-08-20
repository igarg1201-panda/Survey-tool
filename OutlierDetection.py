""" 
OutlierDetection - A Python tool for handling missing data in survey datasets.

Features:
1. Upload a CSV file with raw survey data.
2. Perform Little's MCAR test to check if data is Missing Completely at Random.
3. If MCAR → use mean/median for numeric and mode for categorical (based on skewness).
4. If not MCAR → use MICE (Iterative Imputer) for numeric and mode for categorical.
5. Preserve decimal precision when imputing numeric columns.
6. Save imputed dataset and show a summary of imputation decisions.
"""

import pandas as pd
import numpy as np
from scipy.stats import chi2
from sklearn.impute import SimpleImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from google.colab import files

# ---------- File Upload ----------
print("📂 Please upload your CSV file")
uploaded = files.upload()
file_name = list(uploaded.keys())[0]
df = pd.read_csv(file_name)

# ---------- Little's MCAR Test Function ----------
def littles_mcar_test(df):
    df = df.dropna(axis=1, how='all')
    df_num = df.select_dtypes(include=[np.number])

    complete_cases = df_num.dropna()
    mean_vec = complete_cases.mean()
    cov_mat = complete_cases.cov()

    cov_inv = pd.DataFrame(np.linalg.inv(cov_mat),
                           index=cov_mat.columns,
                           columns=cov_mat.columns)

    chi_square = 0
    df_count = 0
    patterns = df_num.isnull().astype(int).drop_duplicates()

    for _, pattern in patterns.iterrows():
        mask = (df_num.isnull() == pattern).all(axis=1)
        sub_data = df_num.loc[mask]
        observed_cols = sub_data.columns[pattern == 0]

        if len(observed_cols) > 0:
            mean_diff = sub_data[observed_cols] - mean_vec[observed_cols]
            cov_sub = cov_inv.loc[observed_cols, observed_cols]
            for _, row in mean_diff.iterrows():
                chi_square += np.dot(np.dot(row, cov_sub), row)
            df_count += len(observed_cols)

    p_value = 1 - chi2.cdf(chi_square, df_count)
    return chi_square, df_count, p_value

# ---------- Run MCAR Test ----------
chi_sq, df_deg, p_val = littles_mcar_test(df)
print(f"\nLittle's MCAR test → Chi-Square: {chi_sq:.3f}, df: {df_deg}, p-value: {p_val:.4f}")

# ---------- Imputation ----------
summary = []
df_imputed = df.copy()

if p_val > 0.05:
    print("\n✅ Missing values are MCAR. Applying strict symmetry rule...\n")
    for col in df.columns:
        if df[col].dtype in ['float64', 'int64']:
            skewness = df[col].dropna().skew()
            if abs(skewness) < 0.3:
                strategy = 'mean'
            else:
                strategy = 'median'
        else:
            strategy = 'most_frequent'
            skewness = 'NA'

        imputer = SimpleImputer(strategy=strategy)
        df_imputed[[col]] = imputer.fit_transform(df[[col]])

        summary.append({
            'Column': col,
            'Data Type': 'Numeric' if df[col].dtype in ['float64', 'int64'] else 'Categorical',
            '% Missing': round(df[col].isnull().mean() * 100, 2),
            'Skewness': skewness if skewness != 'NA' else 'NA',
            'Chosen Method': strategy
        })

else:
    print("\n❌ Missing values are NOT MCAR. Using MICE for numeric columns...\n")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    imputer_num = IterativeImputer()
    df_imputed[numeric_cols] = imputer_num.fit_transform(df[numeric_cols])

    for col in numeric_cols:
        summary.append({
            'Column': col,
            'Data Type': 'Numeric',
            '% Missing': round(df[col].isnull().mean() * 100, 2),
            'Skewness': df[col].dropna().skew(),
            'Chosen Method': 'MICE'
        })

    for col in df.select_dtypes(exclude=[np.number]).columns:
        mode_val = df[col].mode()[0]
        df_imputed[col] = df[col].fillna(mode_val)
        summary.append({
            'Column': col,
            'Data Type': 'Categorical',
            '% Missing': round(df[col].isnull().mean() * 100, 2),
            'Skewness': 'NA',
            'Chosen Method': 'most_frequent'
        })

# ---------- Rounding Step ----------
for col in df_imputed.select_dtypes(include=[np.number]).columns:
    if df[col].notnull().sum() > 0:
        decimals = df[col].dropna().astype(str).apply(lambda x: len(x.split('.')[1]) if '.' in x else 0)
        max_decimals = decimals.max()
        df_imputed[col] = df_imputed[col].round(int(max_decimals))

# ---------- Save Imputed Data ----------
df_imputed.to_csv("imputed_data.csv", index=False)
files.download("imputed_data.csv")

# ---------- Summary ----------
summary_df = pd.DataFrame(summary)
print("\nSummary of Imputation Decisions:")
print(summary_df)
