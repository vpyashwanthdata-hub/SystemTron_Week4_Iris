import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB


# --------------------------------------------------
# 1. File paths
# --------------------------------------------------

DATA_PATH = "data/processed/iris_cleaned.csv"
MODEL_PATH = "models/trained_models.pkl"


# --------------------------------------------------
# 2. Load processed dataset
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)


# --------------------------------------------------
# 3. Separate features and target
# --------------------------------------------------

feature_columns = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width"
]

target_column = "species"

X = df[feature_columns]
y = df[target_column]


# --------------------------------------------------
# 4. Encode target labels
# --------------------------------------------------

label_encoder = LabelEncoder()

y_encoded = label_encoder.fit_transform(y)


# --------------------------------------------------
# 5. Train/Test Split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)


# --------------------------------------------------
# 6. Define machine learning models
# --------------------------------------------------

models = {

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "K-Nearest Neighbors": Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(n_neighbors=5))
    ]),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "Support Vector Machine": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC())
    ]),

    "Naive Bayes": GaussianNB()
}


# --------------------------------------------------
# 7. Train all models
# --------------------------------------------------

print("=" * 60)
print("IRIS CLASSIFICATION - MODEL TRAINING")
print("=" * 60)

print(f"\nTotal samples: {len(df)}")
print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

print("\nTraining models...\n")


trained_models = {}

for model_name, model in models.items():

    model.fit(X_train, y_train)

    trained_models[model_name] = model

    print(f"✓ {model_name} trained successfully")


# --------------------------------------------------
# 8. Save trained models and metadata
# --------------------------------------------------

training_artifact = {
    "models": trained_models,
    "label_encoder": label_encoder,
    "feature_columns": feature_columns,
    "target_column": target_column,
    "X_test": X_test,
    "y_test": y_test
}

joblib.dump(training_artifact, MODEL_PATH)


# --------------------------------------------------
# 9. Final training summary
# --------------------------------------------------

print("\n" + "=" * 60)
print("MODEL TRAINING COMPLETED")
print("=" * 60)

print(f"\nNumber of models trained: {len(trained_models)}")

print("\nModels trained:")

for model_name in trained_models:
    print(f"- {model_name}")

print("\nTraining artifact saved to:")
print(MODEL_PATH)

print("\nAll models are ready for evaluation.")
