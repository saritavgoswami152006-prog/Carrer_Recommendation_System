
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

base_path = Path(__file__).resolve().parent.parent
data = pd.read_csv(
    base_path / "data" / "cleaned_career_dataset.csv"
)

print("Dataset Loaded Successfully!")
print("Total Records:", len(data))

X = data[
    [
        "Python",
        "Machine_Learning",
        "Maths",
        "Communication",
        "Creativity",
        "Problem_Solving"
    ]
]

y = data["Career"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=3))
])

model.fit(X_train, y_train)

print("KNN Model Training Completed!")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy * 100)

print(classification_report(y_test, y_pred))

model_path = base_path / "career_model.pkl"
joblib.dump(model, model_path)

print("Model Saved Successfully!")
