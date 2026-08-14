import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# 🌸 IRIS FLOWER CLASSIFICATION - DATA VISUALIZATIONS
# ============================================================

# File paths
DATA_PATH = "data/processed/iris_cleaned.csv"
OUTPUT_DIR = "outputs/figures"

# Create output directory if it does not exist
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 📂 1. Load Processed Dataset
# ============================================================

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("IRIS FLOWER CLASSIFICATION - VISUALIZATIONS")
print("=" * 60)

print(f"\nProcessed dataset shape: {df.shape}")
print(f"Features: {list(df.columns)}")


# Numerical features used for visualization
features = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width"
]


# ============================================================
# 🌸 2. Species Distribution
# ============================================================

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="species"
)

plt.title("Iris Species Distribution")
plt.xlabel("Species")
plt.ylabel("Number of Samples")
plt.xticks(rotation=10)

plt.tight_layout()

species_path = os.path.join(
    OUTPUT_DIR,
    "species_distribution.png"
)

plt.savefig(species_path, dpi=300)
plt.close()

print("\n✓ Species distribution chart created")
print(f"  Saved to: {species_path}")


# ============================================================
# 📊 3. Feature Distribution
# ============================================================

plt.figure(figsize=(9, 6))

for feature in features:
    sns.kdeplot(
        data=df,
        x=feature,
        label=feature
    )

plt.title("Iris Feature Distribution")
plt.xlabel("Measurement (cm)")
plt.ylabel("Density")
plt.legend()

plt.tight_layout()

feature_path = os.path.join(
    OUTPUT_DIR,
    "feature_distribution.png"
)

plt.savefig(feature_path, dpi=300)
plt.close()

print("\n✓ Feature distribution chart created")
print(f"  Saved to: {feature_path}")


# ============================================================
# 🔥 4. Feature Correlation Heatmap
# ============================================================

correlation = df[features].corr()

plt.figure(figsize=(8, 6))

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="viridis",
    linewidths=0.5
)

plt.title("Iris Feature Correlation")

plt.tight_layout()

correlation_path = os.path.join(
    OUTPUT_DIR,
    "feature_correlation.png"
)

plt.savefig(correlation_path, dpi=300)
plt.close()

print("\n✓ Feature correlation heatmap created")
print(f"  Saved to: {correlation_path}")


# ============================================================
# ✅ 5. Completion Summary
# ============================================================

print("\n" + "=" * 60)
print("VISUALIZATION GENERATION COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nGenerated figures:")

print("🌸 1. species_distribution.png")
print("📊 2. feature_distribution.png")
print("🔥 3. feature_correlation.png")

print("\nAll figures saved to:")
print("outputs/figures/")

print("\n✓ Visualization task completed successfully!")