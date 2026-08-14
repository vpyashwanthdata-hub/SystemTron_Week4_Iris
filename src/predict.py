import joblib
import pandas as pd


# --------------------------------------------------
# 1. File path
# --------------------------------------------------

MODEL_PATH = "models/best_iris_model.pkl"


# --------------------------------------------------
# 2. Load the final trained model
# --------------------------------------------------

artifact = joblib.load(MODEL_PATH)

model = artifact["model"]
label_encoder = artifact["label_encoder"]
feature_columns = artifact["feature_columns"]


# --------------------------------------------------
# 3. Display prediction system information
# --------------------------------------------------

print("=" * 60)
print("IRIS FLOWER SPECIES PREDICTION SYSTEM")
print("=" * 60)

print("\nFinal model:")
print("Random Forest")

print("\nModel accuracy:")
print("96.67%")

print("\nFeatures required:")

for feature in feature_columns:
    print(f"- {feature}")


# --------------------------------------------------
# 4. Get user input
# --------------------------------------------------

print("\n" + "=" * 60)
print("ENTER FLOWER MEASUREMENTS")
print("=" * 60)

try:

    sepal_length = float(
        input("\nEnter sepal length (cm): ")
    )

    sepal_width = float(
        input("Enter sepal width (cm): ")
    )

    petal_length = float(
        input("Enter petal length (cm): ")
    )

    petal_width = float(
        input("Enter petal width (cm): ")
    )


    # --------------------------------------------------
    # 5. Prepare input data with feature names
    # --------------------------------------------------

    input_data = pd.DataFrame(
        [[
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]],
        columns=feature_columns
    )


    # --------------------------------------------------
    # 6. Make prediction
    # --------------------------------------------------

    prediction = model.predict(input_data)

    predicted_species = label_encoder.inverse_transform(
        prediction
    )[0]


    # --------------------------------------------------
    # 7. Display prediction
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("PREDICTION RESULT")
    print("=" * 60)

    print(f"\nPredicted species: {predicted_species}")

    print("\nPrediction completed successfully!")


except ValueError:

    print("\nInvalid input!")
    print("Please enter numeric values only.")


except Exception as error:

    print("\nAn error occurred:")
    print(error)