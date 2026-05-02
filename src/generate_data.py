import numpy as np
import pandas as pd

print("🚀 Generating fully balanced 0–100 student dataset...")

np.random.seed(42)

n_students = 2000

# -----------------------------
# FEATURES (REALISTIC DISTRIBUTION)
# -----------------------------
study_hours = np.random.randint(0, 11, n_students)
attendance = np.random.randint(0, 101, n_students)
previous_score = np.random.randint(0, 101, n_students)
sleep_hours = np.random.randint(0, 12, n_students)
assignments = np.random.randint(0, 11, n_students)
practice_tests = np.random.randint(0, 11, n_students)

# -----------------------------
# NORMALIZED CONTRIBUTION (CRITICAL FIX)
# Each feature contributes fairly to 0–100 range
# -----------------------------
study_score = study_hours * 5
attendance_score = attendance * 0.3
previous_score_w = previous_score * 0.3
sleep_score = np.where((sleep_hours >= 6) & (sleep_hours <= 8), 10, 5)
assignment_score = assignments * 4
practice_score = practice_tests * 3

# -----------------------------
# FINAL SCORE (STRICT 0–100 CONTROL)
# -----------------------------
final_score = (
    study_score +
    attendance_score +
    previous_score_w +
    sleep_score +
    assignment_score +
    practice_score
)

# noise for realism
noise = np.random.normal(0, 5, n_students)
final_score += noise

# HARD CLAMP (VERY IMPORTANT)
final_score = np.clip(final_score, 0, 100)

df = pd.DataFrame({
    "study_hours": study_hours,
    "attendance": attendance,
    "previous_score": previous_score,
    "sleep_hours": sleep_hours,
    "assignments": assignments,
    "practice_tests": practice_tests,
    "final_score": final_score
})

df.to_csv("data/students.csv", index=False)

print("✅ Dataset ready with full 0–100 range")
print(df["final_score"].describe())