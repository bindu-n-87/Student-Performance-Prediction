import streamlit as st
import numpy as np
import joblib

st.set_page_config(page_title="Student AI V2", layout="wide")

model = joblib.load("models/model.pkl")

# -----------------------------
# HEADER
# -----------------------------
st.title("🎓 Student Performance AI — Industry V2")
st.caption("Advanced EdTech Analytics System")

st.write("---")

# -----------------------------
# INPUTS
# -----------------------------
st.sidebar.header("Student Profile")

study_hours = st.sidebar.slider("Study Hours", 0, 10, 5)
attendance = st.sidebar.slider("Attendance (%)", 0, 100, 60)
previous_score = st.sidebar.slider("Previous Score", 0, 100, 50)
sleep_hours = st.sidebar.slider("Sleep Hours", 0, 12, 6)
assignments = st.sidebar.slider("Assignments", 0, 10, 5)
practice_tests = st.sidebar.slider("Practice Tests", 0, 10, 3)

input_data = np.array([[study_hours, attendance, previous_score,
                        sleep_hours, assignments, practice_tests]])

# -----------------------------
# PREDICTION
# -----------------------------
prediction = model.predict(input_data)[0]
prediction = np.clip(prediction, 0, 100)

# -----------------------------
# RISK ENGINE (NEW FEATURE)
# -----------------------------
if prediction < 40:
    risk = "🔴 High Risk"
elif prediction < 70:
    risk = "🟠 Medium Risk"
else:
    risk = "🟢 Low Risk"

# -----------------------------
# PROBABILITY SIMULATION (INDUSTRY STYLE)
# -----------------------------
prob_high = min(max(prediction / 100, 0), 1) * 100

# -----------------------------
# LAYOUT
# -----------------------------
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Predicted Score", f"{prediction:.1f}/100")

with col2:
    st.metric("Performance Risk", risk)

with col3:
    st.metric("Success Probability", f"{prob_high:.1f}%")

st.write("---")

# -----------------------------
# INSIGHT ENGINE (EXPLAINABILITY)
# -----------------------------
st.subheader("📊 AI Insight Report")

if prediction < 40:
    st.error("Student is at HIGH risk of underperformance.")
    st.write("Recommendation: Increase study hours + improve attendance.")
elif prediction < 70:
    st.warning("Student is moderately performing.")
    st.write("Recommendation: Improve consistency and practice tests.")
else:
    st.success("Student is performing well.")
    st.write("Recommendation: Maintain current performance level.")

# -----------------------------
# FEATURE IMPACT SIMULATION
# -----------------------------
st.subheader("🧠 Key Factors Impacting Performance")

st.progress(study_hours / 10)
st.write("Study Hours Impact")

st.progress(attendance / 100)
st.write("Attendance Impact")

st.progress(previous_score / 100)
st.write("Previous Score Impact")

# -----------------------------
# DEBUG
# -----------------------------
st.write("Raw Model Output:", prediction)