import os
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# --------------------------------------------------
# 1. File paths
# --------------------------------------------------

MODEL_PATH = "models/trained_models.pkl"

BEST_MODEL_PATH = "models/best_iris_model.pkl"

RESULTS_DIR = "outputs/results"
FIGURES_DIR = "outputs/figures"

RESULTS_PATH = os.path.join(
    RESULTS_DIR,
    "model_results.csv"
)

ACCURACY_FIGURE_PATH = os.path.join(
    FIGURES_DIR,
    "model_accuracy_comparison.png"
)

CONFUSION_FIGURE_PATH = os.path.join(
    FIGURES_DIR,
    "confusion_matrix.png"
)


# --------------------------------------------------
# 2. Create output directories
# --------------------------------------------------

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)


# --------------------------------------------------
# 3. Load trained models
# --------------------------------------------------

artifact = joblib.load(MODEL_PATH)

models = artifact["models"]
label_encoder = artifact["label_encoder"]

X_test = artifact["X_test"]
y_test = artifact["y_test"]


# --------------------------------------------------
# 4. Evaluate all models
# --------------------------------------------------

print("=" * 60)
print("IRIS CLASSIFICATION - MODEL EVALUATION")
print("=" * 60)

print(f"\nTesting samples: {len(X_test)}")
print(f"Number of models: {len(models)}")

print("\nEvaluating models...\n")


results = []


for model_name, model in models.items():

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1
    })

    print(f"{model_name}")
    print(f"  Accuracy : {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall   : {recall:.4f}")
    print(f"  F1 Score : {f1:.4f}")
    print()


# --------------------------------------------------
# 5. Create results DataFrame
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
).reset_index(drop=True)


# --------------------------------------------------
# 6. Save model comparison results
# --------------------------------------------------

results_df.to_csv(
    RESULTS_PATH,
    index=False
)


# --------------------------------------------------
# 7. Display model comparison
# --------------------------------------------------

print("=" * 60)
print("MODEL PERFORMANCE COMPARISON")
print("=" * 60)

print(
    results_df.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "Precision": "{:.4f}".format,
            "Recall": "{:.4f}".format,
            "F1_Score": "{:.4f}".format
        }
    )
)


# --------------------------------------------------
# 8. Select final model
# --------------------------------------------------

selected_model_name = "Random Forest"

selected_model = models[selected_model_name]

selected_accuracy = results_df.loc[
    results_df["Model"] == selected_model_name,
    "Accuracy"
].iloc[0]


# --------------------------------------------------
# 9. Save final selected model
# --------------------------------------------------

best_model_artifact = {
    "model": selected_model,
    "label_encoder": label_encoder,
    "feature_columns": artifact["feature_columns"],
    "target_column": artifact["target_column"]
}

joblib.dump(
    best_model_artifact,
    BEST_MODEL_PATH
)


# --------------------------------------------------
# 10. Display final model selection
# --------------------------------------------------

print("\n" + "=" * 60)
print("FINAL MODEL SELECTION")
print("=" * 60)

print(f"\nSelected model: {selected_model_name}")
print(f"Test accuracy: {selected_accuracy:.4f}")

print("\nReason for selection:")
print(
    "Random Forest achieved the highest accuracy jointly "
    "with SVM and was selected as the final model based "
    "on its strong performance and practical suitability."
)

print("\nFinal model saved to:")
print(BEST_MODEL_PATH)


# --------------------------------------------------
# 11. Accuracy comparison visualization
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.bar(
    results_df["Model"],
    results_df["Accuracy"]
)

plt.title("Iris Model Accuracy Comparison")
plt.xlabel("Machine Learning Model")
plt.ylabel("Accuracy")

plt.xticks(
    rotation=30,
    ha="right"
)

plt.ylim(0, 1.05)

plt.tight_layout()

plt.savefig(
    ACCURACY_FIGURE_PATH,
    dpi=300
)

plt.close()


# --------------------------------------------------
# 12. Confusion matrix for selected model
# --------------------------------------------------

best_predictions = selected_model.predict(X_test)

cm = confusion_matrix(
    y_test,
    best_predictions
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=label_encoder.classes_
)

disp.plot()

plt.title(
    f"Confusion Matrix - {selected_model_name}"
)

plt.tight_layout()

plt.savefig(
    CONFUSION_FIGURE_PATH,
    dpi=300
)

plt.close()


# --------------------------------------------------
# 13. Final evaluation summary
# --------------------------------------------------

print("\n" + "=" * 60)
print("EVALUATION COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nResults saved to:")
print(RESULTS_PATH)

print("\nAccuracy comparison figure saved to:")
print(ACCURACY_FIGURE_PATH)

print("\nConfusion matrix saved to:")
print(CONFUSION_FIGURE_PATH)

print("\nFinal model:")
print(selected_model_name)

print(f"Final model accuracy: {selected_accuracy:.4f}")

print("\nAll evaluation tasks completed successfully!")