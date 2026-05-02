import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

# Load dataset
df = pd.read_csv("data/students.csv")

# -----------------------------
# Features & Target
# -----------------------------
X = df.drop("final_score", axis=1)
y = df["final_score"]

# -----------------------------
# Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Feature Scaling (VERY IMPORTANT)
# -----------------------------
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------
# Save scaler for deployment
# -----------------------------
joblib.dump(scaler, "models/scaler.pkl")

print("Data preprocessing completed")
print("Training samples:", X_train.shape)
print("Testing samples:", X_test.shape)