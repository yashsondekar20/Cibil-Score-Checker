
import streamlit as st
import pandas as pd
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv("credit_data.csv")

# Train Classification Model
X_class = df[['age','income','current_loan','credit_history','emi_paid_ratio','utilization_ratio']]
y_class = df['credit_score']

model_class = RandomForestClassifier()
model_class.fit(X_class, y_class)

# Train Regression Model
X_limit = df[['income','current_limit','credit_score_numeric','utilization_ratio','emi_paid_ratio']]
y_limit = df['suggested_limit']

model_limit = RandomForestRegressor()
model_limit.fit(X_limit, y_limit)

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("💳 AI-Based Credit Scoring & Limit Adjuster")

st.write("Enter customer details below:")

age = st.number_input("Age", min_value=18, max_value=80)
income = st.number_input("Monthly Income", min_value=10000, max_value=200000)
current_loan = st.number_input("Current Loans", min_value=0, max_value=10)
credit_history = st.number_input("Credit History (Years)", min_value=0, max_value=20)
emi_paid_ratio = st.slider("EMI Paid Ratio", 0.0, 1.0, 0.5)
utilization_ratio = st.slider("Utilization Ratio", 0.0, 1.0, 0.5)

current_limit = st.number_input("Current Credit Limit", min_value=10000, max_value=200000)
credit_score_numeric = st.selectbox("Credit Score Numeric", [0,1,2])

# Predict Button
if st.button("Predict"):
    # Predict credit score
    input_class = np.array([[age, income, current_loan, credit_history,
                             emi_paid_ratio, utilization_ratio]])
    score = model_class.predict(input_class)[0]

    # Predict new credit limit
    input_limit = np.array([[income, current_limit, credit_score_numeric,
                             utilization_ratio, emi_paid_ratio]])
    limit = model_limit.predict(input_limit)[0]

    st.success(f"Predicted Credit Score: **{score}**")
    st.info(f"Suggested Credit Limit: **₹{int(limit)}**")