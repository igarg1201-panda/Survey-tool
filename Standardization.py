"""
Standardization - A Python tool for fitting probability distributions 
to numeric columns in a dataset.

Features:
1. Upload a CSV file.
2. Remove rows with missing values.
3. Detect numeric columns.
4. Fit multiple probability distributions using the `fitter` library.
5. Display the best-fitting distribution and plot the results for each numeric column.
"""

from google.colab import files

# ---------- File Upload ----------
uploaded = files.upload()
for fn in uploaded.keys():
    print('User uploaded file "{name}" with length {length} bytes'.format(
        name=fn, length=len(uploaded[fn])))

# ---------- Install Required Library ----------
!pip install fitter

import pandas as pd
import numpy as np
from fitter import Fitter
import matplotlib.pyplot as plt

# ---------- Load Data ----------
# Replace 'your_file.csv' with your actual file name if needed
file_path = 'your_file.csv'

try:
    # Read CSV into DataFrame
    df = pd.read_csv(file_path)

    # Remove rows with NA values
    df_cleaned = df.dropna()
    print(f"Initial DataFrame shape: {df.shape}")
    print(f"Cleaned DataFrame shape after removing NAs: {df_cleaned.shape}")

    # Find numeric columns
    numeric_columns = df_cleaned.select_dtypes(include=np.number).columns
    print(f"\nFound {len(numeric_columns)} numeric columns to analyze.")

    # ---------- Analyze Distributions ----------
    for column_name in numeric_columns:
        print(f"\nAnalyzing column: {column_name}")

        data = df_cleaned[column_name].values

        if data.size > 0:
            # Fit distributions
            f = Fitter(data)
            f.fit(progress=False)

            # Get best-fitting distribution
            best_fit = f.get_best()
            print(f"Best-fitting distribution for '{column_name}': {list(best_fit.keys())[0]}")

            # Plot summary
            f.summary()
            plt.title(f"Distribution Fit for Column: {column_name}")
            plt.xlabel("Value")
            plt.ylabel("Frequency")
            plt.show()
        else:
            print(f"No valid data to analyze for column: {column_name}")

except FileNotFoundError:
    print(f"Error: The file '{file_path}' was not found. Please check the file path.")
except Exception as e:
    print(f"An error occurred: {e}")
