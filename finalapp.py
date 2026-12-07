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

st.title("💳 Personal Loan Approval & Optimal Lender Router")
st.write("Enter applicant details below to predict loan approval likelihood and identify the highest-payout lending partner.")

# --- User Inputs ---
col1, col2 = st.columns(2)

with col1:
    fico = st.number_input("FICO Score", min_value=300, max_value=850, value=680, step=5)
    income = st.number_input("Monthly Gross Income ($)", min_value=0, max_value=25000, value=5500, step=100)
    housing = st.number_input("Monthly Housing Payment ($)", min_value=0, max_value=10000, value=1500, step=50)
    loan_amt = st.number_input("Requested Loan Amount ($)", min_value=1000, max_value=150000, value=35000, step=1000)

with col2:
    reason = st.selectbox(
        "Loan Reason",
        [
            "cover_an_unexpected_cost",
            "credit_card_refinancing",
            "debt_conslidation",
            "home_improvement",
            "major_purchase",
            "other",
        ],
    )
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

# Exact feature list from X_train.columns (with drop_first=True)
FEATURE_COLUMNS = [
    "Requested_Loan_Amount",
    "FICO_score",
    "Monthly_Gross_Income",
    "Monthly_Housing_Payment",
    "Ever_Bankrupt_or_Foreclose",
    "Reason_credit_card_refinancing",
    "Reason_debt_conslidation",
    "Reason_home_improvement",
    "Reason_major_purchase",
    "Reason_other",
    "Employment_Status_part_time",
    "Employment_Status_unemployed",
    "Employment_Sector_communication_services",
    "Employment_Sector_consumer_discretionary",
    "Employment_Sector_consumer_staples",
    "Employment_Sector_energy",
    "Employment_Sector_financials",
    "Employment_Sector_health_care",
    "Employment_Sector_industrials",
    "Employment_Sector_information_technology",
    "Employment_Sector_materials",
    "Employment_Sector_real_estate",
    "Employment_Sector_utilities",
    "Lender_B",
    "Lender_C",
]

def build_feature_row(lender_choice: str) -> pd.DataFrame:
    row = {col: 0 for col in FEATURE_COLUMNS}
    row["Requested_Loan_Amount"] = loan_amt
    row["FICO_score"] = fico
    row["Monthly_Gross_Income"] = income
    row["Monthly_Housing_Payment"] = housing
    row["Ever_Bankrupt_or_Foreclose"] = 1 if bankrupt == "Yes (1)" else 0

    if f"Reason_{reason}" in row:
        row[f"Reason_{reason}"] = 1
    if f"Employment_Status_{emp_status}" in row:
        row[f"Employment_Status_{emp_status}"] = 1
    if f"Employment_Sector_{emp_sector}" in row:
        row[f"Employment_Sector_{emp_sector}"] = 1

    # Lender A is the baseline (both Lender_B and Lender_C = 0)
    if lender_choice == "B":
        row["Lender_B"] = 1
    elif lender_choice == "C":
        row["Lender_C"] = 1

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