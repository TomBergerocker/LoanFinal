import streamlit as st
import pandas as pd
import numpy as np
import pickle

st.set_page_config(page_title="Loan Approval & Lender Routing", page_icon="💳", layout="centered")

@st.cache_resource
def load_model():
    with open("my_model.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

# Automatically pull the exact feature list & order saved in my_model.pkl
FEATURE_COLUMNS = list(model.feature_names_in_)

st.title("💳 Personal Loan Approval & Optimal Lender Router")
st.write("Enter applicant details below to predict loan approval likelihood and identify the highest-payout lending partner.")

# --- User Inputs ---
col1, col2 = st.columns(2)

with col1:
    fico = st.number_input("FICO Score", min_value=300, max_value=850, value=680, step=5)
    income = st.number_input("Monthly Gross Income ($)", min_value=1, max_value=25000, value=5500, step=100)
    housing = st.number_input("Monthly Housing Payment ($)", min_value=0, max_value=10000, value=1500, step=50)

with col2:
    loan_amt = st.number_input("Requested Loan Amount ($)", min_value=1000, max_value=150000, value=35000, step=1000)
    emp_status = st.selectbox("Employment Status", ["full_time", "part_time", "unemployed"])
    emp_sector = st.selectbox(
        "Employment Sector",
        [
            "Unknown",
            "communication_services",
            "consumer_discretionary",
            "consumer_staples",
            "energy",
            "financials",
            "health_care",
            "industrials",
            "information_technology",
            "materials",
            "real_estate",
            "utilities",
        ],
    )
    bankrupt = st.selectbox("Ever Bankrupt or Foreclosed?", ["No (0)", "Yes (1)"])

# Show live engineered feature to the user
loan_to_income = loan_amt / income
st.caption(f"Calculated Loan-to-Income Ratio: **{loan_to_income:.2f}x** monthly income")

def build_feature_row(lender_choice: str) -> pd.DataFrame:
    # Initialize all model columns to 0
    row = {col: 0 for col in FEATURE_COLUMNS}

    # Populate numeric & engineered features
    numeric_map = {
        "Requested_Loan_Amount": loan_amt,
        "FICO_score": fico,
        "Monthly_Gross_Income": income,
        "Monthly_Housing_Payment": housing,
        "Ever_Bankrupt_or_Foreclose": 1 if bankrupt == "Yes (1)" else 0,
        "Loan_to_Income_Ratio": loan_amt / income,
    }
    for k, v in numeric_map.items():
        if k in row:
            row[k] = v

    # Populate categorical one-hot dummies (drop_first=True baseline stays 0)
    dummy_candidates = [
        f"Employment_Status_{emp_status}",
        f"Employment_Sector_{emp_sector}",
        f"Lender_{lender_choice}",
    ]
    for col_name in dummy_candidates:
        if col_name in row:
            row[col_name] = 1

    # Return DataFrame in exact column order expected by model
    return pd.DataFrame([row])[FEATURE_COLUMNS]

# --- Prediction & Lender Routing ---
if st.button("Evaluate Applicant & Recommend Lender", type="primary"):
    payouts = {"A": 250, "B": 350, "C": 150}
    results = []

    for lender, bounty in payouts.items():
        X_input = build_feature_row(lender)
        prob = float(model.predict_proba(X_input)[0, 1])
        exp_payout = prob * bounty
        results.append({
            "Lender": f"Lender {lender}",
            "Bounty ($)": bounty,
            "Approval Probability (%)": round(prob * 100, 2),
            "Expected Payout ($)": round(exp_payout, 2),
        })

    res_df = pd.DataFrame(results).sort_values(by="Expected Payout ($)", ascending=False)
    best = res_df.iloc[0]

    st.success(f"**Recommended Partner: {best['Lender']}** (Expected Payout: **${best['Expected Payout ($)']:.2f}** | Approval Odds: **{best['Approval Probability (%)']:.1f}%**)")
    st.subheader("Lender Comparison Breakdown")
    st.dataframe(res_df, use_container_width=True, hide_index=True)
