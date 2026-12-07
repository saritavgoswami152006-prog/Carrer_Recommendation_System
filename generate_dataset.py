
import pandas as pd
import random

random.seed(42)

data = []

for i in range(34):
    data.append([
        random.randint(4, 5),
        random.randint(4, 5),
        random.randint(4, 5),
        random.randint(1, 3),
        random.randint(1, 3),
        random.randint(4, 5),
        "Data Scientist"
    ])

for i in range(33):
    data.append([
        random.randint(3, 5),
        random.randint(1, 3),
        random.randint(2, 4),
        random.randint(3, 5),
        random.randint(4, 5),
        random.randint(3, 5),
        "Web Developer"
    ])

for i in range(33):
    data.append([
        random.randint(2, 4),
        random.randint(2, 4),
        random.randint(2, 4),
        random.randint(3, 5),
        random.randint(2, 4),
        random.randint(4, 5),
        "Software Tester"
    ])

columns = [
    "Python",
    "Machine_Learning",
    "Maths",
    "Communication",
    "Creativity",
    "Problem_Solving",
    "Career"
]

df = pd.DataFrame(data, columns=columns)

df.to_csv("data/career_dataset.csv", index=False)

print("Dataset Created Successfully!")
print("Total Student Records:", len(df))
print(df.head())
print(df["Career"].value_counts())
