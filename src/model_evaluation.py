from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt


# Project folder ka path
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset aur model ka path
DATA_PATH = BASE_DIR / "data" / "cleaned_career_dataset.csv"
MODEL_PATH = BASE_DIR / "career_model.pkl"


# Dataset load karna
data = pd.read_csv(DATA_PATH)


# Input features aur target select karna
FEATURES = [
    "Python",
    "Machine_Learning",
    "Maths",
    "Communication",
    "Creativity",
    "Problem_Solving"
]

X = data[FEATURES]
y = data["Career"]


# Training aur testing data ko split karna
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Trained model load karna
model = joblib.load(MODEL_PATH)


# Test data se prediction karna
y_pred = model.predict(X_test)


# Accuracy calculate karna
accuracy = accuracy_score(y_test, y_pred)

print("\n===== MODEL ACCURACY =====")
print(f"Accuracy: {accuracy * 100:.2f}%")


# Classification Report
print("\n===== CLASSIFICATION REPORT =====")

labels = sorted(y.unique())

print(
    classification_report(
        y_test,
        y_pred,
        labels=labels,
        target_names=labels,
        zero_division=0
    )
)


# Confusion Matrix
cm = confusion_matrix(y_test, y_pred, labels=labels)

print("\n===== CONFUSION MATRIX =====")

cm_table = pd.DataFrame(
    cm,
    index=[f"Actual: {label}" for label in labels],
    columns=[f"Predicted: {label}" for label in labels]
)

print(cm_table)


# Confusion Matrix ka graph
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

display.plot(xticks_rotation=25, values_format="d")

plt.title("CareerPath AI - Confusion Matrix")
plt.tight_layout()
plt.show()