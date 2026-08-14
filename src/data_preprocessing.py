import pandas as pd


# --------------------------------------------------
# 1. Load the raw dataset
# --------------------------------------------------

DATA_PATH = "data/raw/Iris.csv"
PROCESSED_PATH = "data/processed/iris_cleaned.csv"

df = pd.read_csv(DATA_PATH)


# --------------------------------------------------
# 2. Display basic dataset information
# --------------------------------------------------

print("=" * 60)
print("IRIS DATASET - DATA PREPROCESSING")
print("=" * 60)

print(f"\nOriginal dataset shape: {df.shape}")

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())


# --------------------------------------------------
# 3. Check data types
# --------------------------------------------------

print("\nData types:")
print(df.dtypes)


# --------------------------------------------------
# 4. Check missing values
# --------------------------------------------------

print("\nMissing values before cleaning:")
print(df.isnull().sum())


# --------------------------------------------------
# 5. Check duplicate rows
# --------------------------------------------------

duplicate_count = df.duplicated().sum()

print(f"\nDuplicate rows found: {duplicate_count}")


# --------------------------------------------------
# 6. Remove duplicate rows
# --------------------------------------------------

if duplicate_count > 0:
    df = df.drop_duplicates()
    print(f"Removed {duplicate_count} duplicate rows.")
else:
    print("No duplicate rows to remove.")


# --------------------------------------------------
# 7. Validate required columns
# --------------------------------------------------

required_columns = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
    "species"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Required columns are missing: {missing_columns}"
    )

print("\nRequired columns validation: PASSED")


# --------------------------------------------------
# 8. Check missing values after cleaning
# --------------------------------------------------

print("\nMissing values after cleaning:")
print(df.isnull().sum())


# --------------------------------------------------
# 9. Display cleaned dataset information
# --------------------------------------------------

print("\nCleaned dataset shape:")
print(df.shape)

print("\nSpecies distribution:")
print(df["species"].value_counts())


# --------------------------------------------------
# 10. Save the processed dataset
# --------------------------------------------------

df.to_csv(PROCESSED_PATH, index=False)


# --------------------------------------------------
# 11. Final preprocessing summary
# --------------------------------------------------

print("\n" + "=" * 60)
print("DATA PREPROCESSING SUMMARY")
print("=" * 60)

print(f"Original samples: 150")
print(f"Cleaned samples: {len(df)}")
print(f"Number of features: 4")
print(f"Target variable: species")

print("\nProcessed dataset saved to:")
print(PROCESSED_PATH)

print("\nData preprocessing completed successfully!")