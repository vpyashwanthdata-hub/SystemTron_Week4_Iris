# 🌸 Iris Flower Classification

**SystemTron Data Science Internship — Week 4**

## Project Description

This project implements a complete machine learning pipeline to classify Iris flowers into one of three species — *Iris-setosa*, *Iris-versicolor*, and *Iris-virginica* — based on four physical measurements. The project was built entirely in **VS Code using modular Python scripts**, covering data preprocessing, model training, evaluation, visualization, and prediction.

## Problem Statement

Given measurements of an iris flower's sepal and petal dimensions, the goal is to accurately predict which of the three species the flower belongs to. This is a classic multi-class classification problem used to demonstrate a full, structured data science workflow.

## Objectives

- Clean and preprocess the raw Iris dataset
- Train and compare multiple classification algorithms
- Evaluate models using standard classification metrics
- Visualize the dataset and model performance
- Select and save the best-performing model
- Build a working prediction system for new inputs

## Dataset

**Raw dataset:** `data/raw/IRIS.csv`

| Detail | Value |
|---|---|
| Original size | 150 rows × 5 columns |
| Missing values | 0 |
| Duplicate rows found | 3 |
| Duplicate rows removed | 3 |
| Final cleaned dataset | 147 rows × 5 columns |
| Processed dataset | `data/processed/iris_cleaned.csv` |

## Variables

- `sepal_length`
- `sepal_width`
- `petal_length`
- `petal_width`
- `species` (target)

**Species classes:**
- Iris-setosa
- Iris-versicolor
- Iris-virginica

## Data Preparation

Handled in `src/data_preprocessing.py`, the script:

- Loads the raw Iris dataset
- Inspects dataset shape and columns
- Checks data types
- Checks for missing values
- Detects duplicate rows
- Removes duplicate rows
- Validates required columns
- Checks the cleaned dataset
- Saves the processed dataset

**Result:** 150 original records → 147 cleaned records.

## Exploratory Data Analysis 📊

EDA was performed using `src/visualizations.py`, which generates the following charts:

1. **Species Distribution** — `outputs/figures/species_distribution.png`
2. **Feature Distribution** — `outputs/figures/feature_distribution.png`
3. **Feature Correlation Heatmap** — `outputs/figures/feature_correlation.png`

## Modelling Methodology

**Train-test split:**

| Split | Samples |
|---|---|
| Training | 117 |
| Testing | 30 |

Six classification algorithms were trained and compared using the same train-test split:

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Decision Tree
4. Random Forest
5. Support Vector Machine (SVM)
6. Naive Bayes

Training is handled in `src/train_models.py`.

## Results

| Model | Accuracy |
|---|---|
| Random Forest | 96.67% |
| Support Vector Machine | 96.67% |
| Logistic Regression | 93.33% |
| K-Nearest Neighbors | 93.33% |
| Decision Tree | 93.33% |
| Naive Bayes | 93.33% |

Random Forest and SVM achieved the highest accuracy at **96.67%**.

## Best Model ✅

**Final selected model:** Random Forest

**Reason:** Random Forest achieved the highest test accuracy of 96.67%, tied with SVM, and was selected as the final model because of its strong classification performance and practical suitability for this project.

- Final model: `models/best_iris_model.pkl`
- All trained models: `models/trained_models.pkl`

## Confusion Matrices

Evaluation was performed in `src/evaluate_models.py` using the following metrics:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

**Outputs:**
- Results file: `outputs/results/model_results.csv`
- `outputs/figures/model_accuracy_comparison.png`
- `outputs/figures/confusion_matrix.png`

## Sample Prediction 🔍

The prediction system (`src/predict.py`) accepts four inputs:

- Sepal length
- Sepal width
- Petal length
- Petal width

**Sample input:**

| Feature | Value |
|---|---|
| Sepal length | 4.5 |
| Sepal width | 3.1 |
| Petal length | 1.4 |
| Petal width | 0.6 |

**Predicted output:** `Iris-setosa`

The prediction system loads and uses the saved Random Forest model.

## Model Persistence

Trained models are saved using `joblib`:

- `models/best_iris_model.pkl` — final selected model (Random Forest)
- `models/trained_models.pkl` — all six trained models

## Project Structure

```
SystemTron_Week4_Iris/
│
├── data/
│   ├── raw/
│   │   └── IRIS.csv
│   │
│   └── processed/
│       └── iris_cleaned.csv
│
├── models/
│   ├── best_iris_model.pkl
│   └── trained_models.pkl
│
├── outputs/
│   ├── figures/
│   │   ├── confusion_matrix.png
│   │   ├── feature_correlation.png
│   │   ├── feature_distribution.png
│   │   ├── model_accuracy_comparison.png
│   │   └── species_distribution.png
│   │
│   └── results/
│       └── model_results.csv
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── evaluate_models.py
│   ├── predict.py
│   ├── train_models.py
│   └── visualizations.py
│
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Technology Stack 🛠️

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Visual Studio Code
- Git
- GitHub

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd SystemTron_Week4_Iris
   ```

2. Create and activate a virtual environment (optional but recommended):
   ```bash
   python -m venv venv
   venv\Scripts\activate   # Windows
   source venv/bin/activate  # macOS/Linux
   ```

3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Run / Reproduce Workflow

Run the scripts in the following order:

```bash
# 1. Preprocess the raw data
python src/data_preprocessing.py

# 2. Train all classification models
python src/train_models.py

# 3. Evaluate and compare models
python src/evaluate_models.py

# 4. Generate visualizations
python src/visualizations.py

# 5. Run predictions on new data
python src/predict.py
```

## Key Findings

- The dataset was clean overall, requiring only the removal of 3 duplicate rows.
- Random Forest and SVM were the top performers, both reaching 96.67% accuracy.
- The remaining four models — Logistic Regression, KNN, Decision Tree, and Naive Bayes — performed consistently at 93.33% accuracy.
- The petal-related features showed the strongest separation between species, which is consistent with well-known patterns in the Iris dataset.

## Limitations and Future Improvements

- The dataset is small (147 records after cleaning), which limits how confidently the results generalize.
- Hyperparameter tuning (e.g., GridSearchCV) was not extensively applied and could further improve model performance.
- Cross-validation could be added for a more robust accuracy estimate beyond a single train-test split.
- A simple web interface (e.g., Streamlit or Flask) could be built around `predict.py` to make the model more accessible.

## Project Status

✅ Completed — All core objectives (preprocessing, training, evaluation, visualization, and prediction) have been implemented and tested successfully.

## Author
 Yashwanth V P
SystemTron Data Science Internship — Week 4 Project
