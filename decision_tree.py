
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report


# ---------------- PROJECT PATH ----------------

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "cleaned_career_dataset.csv"


# ---------------- LOAD DATASET ----------------

data = pd.read_csv(DATA_PATH)

print("Dataset Loaded Successfully!")
print("Dataset Shape:", data.shape)


# ---------------- FEATURES ----------------

FEATURES = [
    "Python",
    "Machine_Learning",
    "Maths",
    "Communication",
    "Creativity",
    "Problem_Solving"
]


# ---------------- CHECK DATA ----------------

if not all(feature in data.columns for feature in FEATURES):
    raise ValueError("Required feature columns are missing from dataset!")

if "Career" not in data.columns:
    raise ValueError("Career column is missing from dataset!")

X = data[FEATURES]
y = data["Career"]


# ---------------- SPLIT DATASET ----------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ---------------- KNN MODEL ----------------

knn_model = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=3))
])

knn_model.fit(X_train, y_train)

knn_predictions = knn_model.predict(X_test)

knn_accuracy = accuracy_score(
    y_test,
    knn_predictions
)


# ---------------- DECISION TREE MODEL ----------------

decision_tree_model = DecisionTreeClassifier(
    max_depth=5,
    random_state=42
)

decision_tree_model.fit(X_train, y_train)

tree_predictions = decision_tree_model.predict(X_test)

tree_accuracy = accuracy_score(
    y_test,
    tree_predictions
)


# ---------------- MODEL COMPARISON ----------------

print("\n========== MODEL ACCURACY COMPARISON ==========")

print("KNN Accuracy:", round(knn_accuracy * 100, 2), "%")

print(
    "Decision Tree Accuracy:",
    round(tree_accuracy * 100, 2),
    "%"
)


# ---------------- CLASSIFICATION REPORT ----------------

print("\nKNN CLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        knn_predictions,
        zero_division=0
    )
)

print("\nDECISION TREE CLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        tree_predictions,
        zero_division=0
    )
)


# ---------------- SAVE DECISION TREE MODEL ----------------

MODEL_PATH = BASE_DIR / "decision_tree_model.pkl"

joblib.dump(decision_tree_model, MODEL_PATH)

print("\nDecision Tree Model Saved Successfully!")
print("Model Location:", MODEL_PATH)


# ---------------- SAVE ACCURACY DATA ----------------

accuracy_data = {
    "KNN": round(knn_accuracy * 100, 2),
    "Decision Tree": round(tree_accuracy * 100, 2),
    "Test Records": len(y_test)
}

ACCURACY_PATH = BASE_DIR / "model_accuracy.pkl"

joblib.dump(accuracy_data, ACCURACY_PATH)

print("\nAccuracy Data Saved Successfully!")
print("Accuracy File Location:", ACCURACY_PATH)

print("\n========== TRAINING COMPLETED ==========")
