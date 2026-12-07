
import pandas as pd
import joblib
from pathlib import Path

base_path = Path(__file__).resolve().parent.parent
model = joblib.load(base_path / "career_model.pkl")

print("Welcome to CareerPath AI")
print("Enter Your Skills (Rating 1 to 5)")


python = int(input("Python Skills (1-5): "))
ml = int(input("Machine Learning Skills (1-5): "))
maths = int(input("Maths Skills (1-5): "))
communication = int(input("Communication Skills (1-5): "))
creativity = int(input("Creativity Skills (1-5): "))
problem_solving = int(input("Problem Solving Skills (1-5): "))

student = pd.DataFrame([[
    python, ml, maths, communication,
    creativity, problem_solving
]], columns=[
    "Python",
    "Machine_Learning",
    "Maths",
    "Communication",
    "Creativity",
    "Problem_Solving"
])

prediction = model.predict(student)
print("\nRecommended Career:", prediction[0])
