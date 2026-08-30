import pandas as pd

# Load the original dataset
df = pd.read_csv("spam_assassin.csv")

# Display original number of rows
print("Original rows:", len(df))

# Remove exact duplicate rows
df_cleaned = df.drop_duplicates().reset_index(drop=True)

# Display cleaned number of rows
print("Rows after removing duplicates:", len(df_cleaned))

# Display number of duplicates removed
print("Duplicates removed:", len(df) - len(df_cleaned))

# Save the cleaned dataset
df_cleaned.to_csv("spam_assassin_cleaned.csv", index=False)

print("Cleaned dataset saved as spam_assassin_cleaned.csv")
# Check target label distribution
print("\nTarget distribution:")
print(df_cleaned["target"].value_counts())

# Check target distribution in percentage
print("\nTarget distribution (%):")
print(df_cleaned["target"].value_counts(normalize=True) * 100)