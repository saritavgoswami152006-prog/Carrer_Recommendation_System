
import pandas as pd
import joblib
from pathlib import Path

# Load trained ML model
BASE_DIR = Path(__file__).resolve().parent.parent
model = joblib.load(BASE_DIR / "career_model.pkl")

# Required skills for each career
career_skills = {
    "Data Scientist": {
        "Python": 5,
        "Machine_Learning": 5,
        "Maths": 5,
        "Communication": 4,
        "Creativity": 3,
        "Problem_Solving": 5
    },
    "Web Developer": {
        "Python": 4,
        "Machine_Learning": 2,
        "Maths": 3,
        "Communication": 4,
        "Creativity": 5,
        "Problem_Solving": 4
    },
    "Software Tester": {
        "Python": 3,
        "Machine_Learning": 2,
        "Maths": 3,
        "Communication": 5,
        "Creativity": 3,
        "Problem_Solving": 5
    }
}

# Take student skill ratings
print("===== CareerPath AI System =====")

student_skills = {}

skills = [
    "Python",
    "Machine_Learning",
    "Maths",
    "Communication",
    "Creativity",
    "Problem_Solving"
]

for skill in skills:
    rating = int(input(f"Enter your {skill} rating (1-5): "))
    student_skills[skill] = rating

# Convert input into DataFrame
student_data = pd.DataFrame([student_skills])

# Predict career
predicted_career = model.predict(student_data)[0]

print("\nRecommended Career:", predicted_career)

# Skill Gap Analysis
print("\n===== Skill Gap Analysis =====")

required_skills = career_skills[predicted_career]

for skill, required_level in required_skills.items():
    current_level = student_skills[skill]

    if current_level < required_level:
        gap = required_level - current_level
        print(skill, "- Needs Improvement:", gap)
    else:
        print(skill, "- Requirement Achieved")

print("\n===== Analysis Completed =====")
