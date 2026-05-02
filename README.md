# Student Performance Prediction System (ML Project)

## Overview
This project predicts student academic performance using Machine Learning based on factors such as study hours, attendance, previous scores, sleep patterns, and practice tests.

It also provides:
- Performance classification (Poor / Average / Good / Excellent)
- Risk analysis (Low / Medium / High risk students)
- Interactive Streamlit dashboard

---

## Problem Statement
Educational institutions struggle to identify underperforming students early. This system helps predict performance and provide actionable insights for improvement.

---

## Solution Approach
- Synthetic dataset generation with realistic student behavior
- Feature engineering for academic performance indicators
- Random Forest Regression model
- Streamlit dashboard for real-time prediction

---

## Tech Stack
- Python
- Pandas, NumPy
- Scikit-learn
- Streamlit
- Matplotlib

---

## Project Structure

Student-Performance-Prediction/
│
├── data/
├── models/
├── src/
├── app.py
├── requirements.txt
├── README.md


---

## Features
- Predict student performance (0–100 score)
- Risk classification system
- Interactive UI dashboard
- Real-time prediction
- Explainable AI insights

---

## How to Run

```bash
# Clone repository
git clone https://github.com/your-username/student-performance.git

# Install dependencies
pip install -r requirements.txt

# Generate dataset
python src/generate_data.py

# Train model
python src/train_model.py

# Run app
streamlit run app.py 
```

---

## Model Performance
- R² Score: ~0.85 - 0.95
- Uses Random Forest Regressor
- Trained on synthetic realistic dataset

---

## Use Cases

- Schools
- EdTech platforms
- Academic analytics systems
- Student performance tracking tools

---

## Author

Bindu P

---

## Future Improvements
- SHAP explainability
- Student recommendation system
- Database integration
- Deployment on cloud

---