
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import matplotlib.pyplot as plt


# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="CareerPath AI",
    page_icon="🎓",
    layout="wide"
)


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0b1020, #151b35);
    color: white;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1150px;
}

.hero {
    background: linear-gradient(120deg, #5435b5, #1766c5);
    padding: 35px;
    border-radius: 22px;
    text-align: center;
    margin-bottom: 30px;
    box-shadow: 0 8px 30px rgba(65, 80, 200, 0.25);
}

.hero h1 {
    color: white;
    font-size: 42px;
    font-weight: 800;
}

.hero p {
    color: #e0e7ff;
    font-size: 17px;
}

.section-card {
    background: #1c2540;
    padding: 24px;
    border-radius: 18px;
    border: 1px solid #344267;
    margin-bottom: 20px;
}

.result-card {
    background: linear-gradient(120deg, #263b70, #46338b);
    padding: 28px;
    border-radius: 20px;
    text-align: center;
    margin: 20px 0;
}

.result-card h2 {
    color: white;
    font-size: 30px;
}

div.stButton > button {
    background: linear-gradient(90deg, #7653e8, #3278df);
    color: white;
    border: none;
    border-radius: 12px;
    height: 50px;
    font-size: 17px;
    font-weight: bold;
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #9275ff, #4d91ff);
    color: white;
    border: none;
}

h1, h2, h3 {
    color: white !important;
}

p, label {
    color: #d1d5db;
}

div[data-testid="stMetric"] {
    background: #1c2540;
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #344267;
}
</style>
""", unsafe_allow_html=True)


# ---------------- PROJECT PATH ----------------

BASE_DIR = Path(__file__).resolve().parent

KNN_MODEL_PATH = BASE_DIR / "career_model.pkl"
TREE_MODEL_PATH = BASE_DIR / "decision_tree_model.pkl"
ACCURACY_PATH = BASE_DIR / "model_accuracy.pkl"


# ---------------- LOAD MODELS ----------------

if not KNN_MODEL_PATH.exists():
    st.error("KNN model not found: career_model.pkl")
    st.stop()

if not TREE_MODEL_PATH.exists():
    st.error("Decision Tree model not found: decision_tree_model.pkl")
    st.stop()

if not ACCURACY_PATH.exists():
    st.error("Accuracy file not found: model_accuracy.pkl. Please run decision_tree.py first.")
    st.stop()

try:
    knn_model = joblib.load(KNN_MODEL_PATH)
    decision_tree_model = joblib.load(TREE_MODEL_PATH)
    accuracy_data = joblib.load(ACCURACY_PATH)

except Exception as e:
    st.error(f"Error loading project files: {e}")
    st.stop()


# ---------------- SKILL FEATURES ----------------

FEATURES = [
    "Python",
    "Machine_Learning",
    "Maths",
    "Communication",
    "Creativity",
    "Problem_Solving"
]


# ---------------- SKILL LEVELS ----------------

skill_levels = {
    "Beginner": 1,
    "Basic": 2,
    "Intermediate": 3,
    "Advanced": 4,
    "Expert": 5
}

skill_info = {
    "Python": "🐍",
    "Machine_Learning": "🤖",
    "Maths": "📐",
    "Communication": "💬",
    "Creativity": "🎨",
    "Problem_Solving": "🧩"
}


# ---------------- CAREER REQUIREMENTS ----------------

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


# ---------------- HERO SECTION ----------------

st.markdown("""
<div class="hero">
    <h1>🎓 CareerPath AI</h1>
    <p>Discover Your Future. Explore Your Potential.</p>
    <p>Your Intelligent Career Recommendation Assistant</p>
</div>
""", unsafe_allow_html=True)


# ---------------- INTRODUCTION ----------------

st.markdown("""
<div class="section-card">
    <h3>✨ Welcome to CareerPath AI</h3>
    <p>
    Find a suitable career based on your current skills.
    Our Machine Learning models analyze your skills
    and recommend career paths with a skill improvement plan.
    </p>
</div>
""", unsafe_allow_html=True)


# ---------------- MODEL STATUS ----------------

with st.expander("🤖 Machine Learning Model Status"):

    st.success("KNN Model Loaded Successfully!")
    st.success("Decision Tree Model Loaded Successfully!")
    st.success("Model Accuracy Data Loaded Successfully!")

    st.write("Algorithm 1: K-Nearest Neighbors")
    st.write("Algorithm 2: Decision Tree Classifier")


# ---------------- OVERALL MODEL ACCURACY ----------------

st.header("📊 CareerPath AI Model Accuracy")

knn_accuracy = accuracy_data["KNN"]

st.metric(
    label="Overall Model Accuracy",
    value=f"{knn_accuracy:.2f}%"
)

st.caption(
    f"Calculated using {accuracy_data['Test Records']} test records "
    "with the KNN algorithm."
)


# ---------------- STUDENT SKILLS ----------------

st.header("👩‍🎓 Student Skill Assessment")

st.write(
    "Choose one option for each skill according to your current ability."
)

student_skills = {}

col1, col2 = st.columns(2)

for i, skill in enumerate(FEATURES):

    with col1 if i % 2 == 0 else col2:

        with st.container(border=True):

            st.subheader(
                f"{skill_info[skill]} {skill.replace('_', ' ')}"
            )

            selected_level = st.radio(
                "Select your skill level:",
                options=list(skill_levels.keys()),
                index=2,
                key=skill,
                horizontal=False
            )

            student_skills[skill] = skill_levels[selected_level]

            st.caption(f"Selected Level: {selected_level}")


# ---------------- RECOMMENDATION ----------------

if st.button(
    "🚀 FIND MY CAREER",
    type="primary",
    use_container_width=True
):

    student_data = pd.DataFrame(
        [student_skills],
        columns=FEATURES
    )

    # ---------------- KNN PREDICTION ----------------

    knn_career = knn_model.predict(student_data)[0]

    # ---------------- DECISION TREE PREDICTION ----------------

    tree_career = decision_tree_model.predict(student_data)[0]

    # KNN is the primary recommendation
    predicted_career = knn_career

    st.balloons()

    st.markdown("""
    <div class="result-card">
        <h2>🎯 Your Career Recommendation</h2>
        <p>Based on your skills, our AI models recommend:</p>
    </div>
    """, unsafe_allow_html=True)

    st.success(
        f"🌟 Primary Career Recommendation: {predicted_career}"
    )


    # ---------------- ALGORITHM COMPARISON ----------------

    st.header("🤖 AI Algorithm Prediction Comparison")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("KNN Algorithm")

        st.metric(
            "KNN Prediction",
            knn_career
        )

        st.caption("K-Nearest Neighbors")


    with col2:

        st.subheader("Decision Tree Algorithm")

        st.metric(
            "Decision Tree Prediction",
            tree_career
        )

        st.caption("Decision Tree Classifier")


    if knn_career == tree_career:

        st.success(
            "✅ Both algorithms recommend the same career!"
        )

    else:

        st.info(
            "Both algorithms have generated different predictions. "
            "KNN is used as the primary recommendation for "
            "the Skill Gap Analysis."
        )


    # ---------------- SKILL GAP ANALYSIS ----------------

    if predicted_career in career_skills:

        required_skills = career_skills[predicted_career]

        st.header("📊 Your Skill Gap Analysis")

        results = []

        for skill in FEATURES:

            current = student_skills[skill]

            required = required_skills[skill]

            gap = max(0, required - current)

            results.append({

                "Skill": skill.replace("_", " "),

                "Current Level": current,

                "Required Level": required,

                "Skill Gap": gap

            })


        result_df = pd.DataFrame(results)


        # ---------------- SUMMARY METRICS ----------------

        total_gaps = sum(
            item["Skill Gap"] for item in results
        )

        metric1, metric2, metric3 = st.columns(3)

        with metric1:

            st.metric(
                "Total Skills",
                len(FEATURES)
            )

        with metric2:

            st.metric(
                "Skills Achieved",
                sum(
                    item["Skill Gap"] == 0
                    for item in results
                )
            )

        with metric3:

            st.metric(
                "Total Skill Gap",
                total_gaps
            )


        # ---------------- SKILL PROGRESS ----------------

        st.subheader("📈 Skill Progress")

        for item in results:

            skill_name = item["Skill"]

            current = item["Current Level"]

            required = item["Required Level"]

            st.write(f"**{skill_name}**")

            progress = min(current / required, 1.0)

            st.progress(progress)

            if current >= required:

                st.success("✅ Requirement achieved")

            else:

                st.warning(
                    f"📌 Improve by {required - current} level(s)"
                )


        # ---------------- DETAILED REPORT ----------------

        st.subheader("📋 Detailed Skill Report")

        st.dataframe(
            result_df,
            use_container_width=True,
            hide_index=True
        )


        # ---------------- IMPROVEMENT PLAN ----------------

        st.subheader("💡 Your Improvement Plan")

        for item in results:

            if item["Skill Gap"] > 0:

                st.write(
                    f"🔹 Improve **{item['Skill']}** "
                    f"by {item['Skill Gap']} level(s)."
                )


        if total_gaps == 0:

            st.success(
                "🎉 Congratulations! You have achieved "
                "all the listed skill requirements."
            )


    else:

        st.warning(
            "Skill requirements for this career "
            "are not available yet."
        )


# ---------------- SKILL DISTRIBUTION CHART ----------------

st.divider()

st.header("📊 Student Skill Progress")

st.subheader("✨ My Skill Distribution")

skills = [
    "Python",
    "Machine Learning",
    "Maths",
    "Communication",
    "Creativity",
    "Problem Solving"
]


# ---------------- STUDENT SKILL VALUES ----------------

values = [

    student_skills.get("Python", 0),

    student_skills.get("Machine_Learning", 0),

    student_skills.get("Maths", 0),

    student_skills.get("Communication", 0),

    student_skills.get("Creativity", 0),

    student_skills.get("Problem_Solving", 0)

]


colors = [
    "#B8A1E3",
    "#A7DCC5",
    "#FFD6A5",
    "#FFB7C5",
    "#A9C9F5",
    "#C9B6E4"
]


fig, ax = plt.subplots(figsize=(8, 6))

wedges, texts, autotexts = ax.pie(

    values,

    labels=skills,

    colors=colors,

    autopct="%1.1f%%",

    startangle=90,

    pctdistance=0.82,

    labeldistance=1.12,

    wedgeprops={
        "width": 0.42,
        "edgecolor": "white",
        "linewidth": 3
    },

    textprops={
        "fontsize": 10,
        "color": "#444444"
    }

)


for text in autotexts:

    text.set_fontweight("bold")

    text.set_color("#333333")


# ---------------- CENTRE TEXT ----------------

ax.text(
    0, 0,
    "SKILL\nPROFILE",
    ha="center",
    va="center",
    fontsize=14,
    fontweight="bold",
    color="#6B5B95"
)


ax.set_title(
    "Student Skill Overview",
    fontsize=18,
    fontweight="bold",
    color="#6B5B95",
    pad=20
)


ax.axis("equal")

plt.tight_layout()

st.pyplot(fig, use_container_width=True)

plt.close(fig)


# ---------------- FOOTER ----------------

st.divider()

st.markdown("""
<div style="text-align:center; padding:20px;">
    <h4>🎓 CareerPath AI</h4>
    <p>Powered by Machine Learning | Built with Python & Streamlit</p>
    <p>Discover Skills. Discover Careers. Build Your Future.</p>
</div>
""", unsafe_allow_html=True)
