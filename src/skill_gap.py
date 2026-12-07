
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

student_skills = {
    "Python": 3,
    "Machine_Learning": 2,
    "Maths": 3,
    "Communication": 4,
    "Creativity": 3,
    "Problem_Solving": 4
}

selected_career = "Data Scientist"

print("Career:", selected_career)
print("\nSkill Gap Analysis:")

required_skills = career_skills[selected_career]

for skill, required_level in required_skills.items():
    current_level = student_skills[skill]

    if current_level < required_level:
        gap = required_level - current_level
        print(skill, "Needs Improvement:", gap)
    else:
        print(skill, "Requirement Achieved")
