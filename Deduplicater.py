""" 
Deduplicater - A Python tool for detecting suspected duplicate rows in survey data.

Steps:
1. Upload a CSV file (raw survey data).
2. Check column-by-column for duplicates.
3. Count how many columns each row is duplicated in.
4. Flag rows that are duplicated in >= 50% of columns.
5. Save suspected duplicates to a new CSV file.
"""

import pandas as pd
from google.colab import files
from collections import Counter

# Step 1: Upload CSV
print("📂 Upload your raw survey CSV:")
uploaded = files.upload()
filename = list(uploaded.keys())[0]
df = pd.read_csv(filename)

print(f"✅ File loaded: {filename}")
print(f"Rows: {len(df)}, Columns: {len(df.columns)}")

# Step 2: Find duplicate rows column by column
duplicate_sets = []

for col in df.columns:
    dup_rows = set(df[df.duplicated(subset=[col], keep=False)].index)
    duplicate_sets.append(dup_rows)

# Step 3: Count how many columns each row is duplicated in
dup_counter = Counter()
for dup_set in duplicate_sets:
    for row_idx in dup_set:
        dup_counter[row_idx] += 1

# Step 4: Decide threshold
threshold = max(2, int(len(df.columns) * 0.5))  # at least 50% of columns duplicated
suspected_indices = [idx for idx, count in dup_counter.items() if count >= threshold]

# Step 5: Extract suspected duplicates
suspected_duplicates = df.loc[suspected_indices]
print(f"\n🔍 Found {len(suspected_duplicates)} suspected duplicates (>= {threshold} duplicate columns)")
display(suspected_duplicates)

# Step 6: Save results
output_file = "suspected_duplicates_fast.csv"
suspected_duplicates.to_csv(output_file, index=False)
files.download(output_file)
print(f"📁 Results saved to {output_file}")
