"""
Streamlit Web App — Sri Lanka ODI Win Predictor
Run with: streamlit run app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🏏 SL ODI Win Predictor",
    page_icon="🏏",
    layout="centered"
)

st.title("🏏 Sri Lanka ODI Match Win Predictor")
st.markdown("""
This app uses a **Gradient Boosting Classifier** trained on Sri Lanka ODI results 
(1975–present) to predict the probability of Sri Lanka winning a match.
""")

# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open("gbc_model.pkl", "rb") as f:
        return pickle.load(f)

try:
    bundle = load_model()
    model  = bundle["model"]
    le_opp = bundle["le_opp"]
    le_grd = bundle["le_grd"]
    FEATURES = bundle["features"]
    st.success("✅ Model loaded successfully!")
except FileNotFoundError:
    st.error("Model file not found. Run `assignment_main.py` first to generate `gbc_model.pkl`.")
    st.stop()

# ── Sidebar inputs ─────────────────────────────────────────────────────────────
st.sidebar.header("🔧 Match Parameters")

won_toss = st.sidebar.selectbox("Did Sri Lanka win the toss?", ["Yes", "No"])
bat_first = st.sidebar.selectbox("Sri Lanka batting:", ["1st (Bat First)", "2nd (Field First)"])
is_home = st.sidebar.selectbox("Match location:", ["Home (Sri Lanka)", "Away / Neutral"])

opponents = list(le_opp.classes_)
opposition = st.sidebar.selectbox("Opponent", opponents)

grounds = list(le_grd.classes_)
ground = st.sidebar.selectbox("Ground", grounds)

year = st.sidebar.slider("Year", 1975, 2025, 2023)
month = st.sidebar.slider("Month", 1, 12, 6)

# ── Predict ────────────────────────────────────────────────────────────────────
won_toss_enc = 1 if won_toss == "Yes" else 0
bat_first_enc = 1 if "1st" in bat_first else 0
is_home_enc = 1 if "Home" in is_home else 0
bat_toss_enc = won_toss_enc * bat_first_enc

try:
    opp_enc = le_opp.transform([opposition])[0]
    grd_enc = le_grd.transform([ground])[0]
except:
    opp_enc, grd_enc = 0, 0

input_data = pd.DataFrame([[
    won_toss_enc, bat_first_enc, bat_toss_enc,
    is_home_enc, opp_enc, grd_enc, year, month
]], columns=FEATURES)

prob = model.predict_proba(input_data)[0, 1]
prediction = "🟢 WIN" if prob >= 0.5 else "🔴 LOSS"

# ── Display ────────────────────────────────────────────────────────────────────
st.markdown("---")
col1, col2 = st.columns(2)
col1.metric("Prediction", prediction)
col2.metric("Win Probability", f"{prob:.1%}")

# Gauge-style bar
fig, ax = plt.subplots(figsize=(6, 1.2))
ax.barh(0, prob,         color="#10B981", height=0.5)
ax.barh(0, 1 - prob, left=prob, color="#EF4444", height=0.5)
ax.axvline(0.5, color="white", lw=2, linestyle="--")
ax.set_xlim(0, 1)
ax.set_yticks([])
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
ax.set_title(f"Win Probability: {prob:.1%}", fontsize=11)
st.pyplot(fig)
plt.close()

st.markdown("---")

# Feature contribution (perturbation)
st.subheader("🔍 Feature Contributions for this Prediction")
base_prob = prob
contribs = {}
for feat in FEATURES:
    p = input_data.copy()
    p[feat] = 0  # neutral value
    new_p = model.predict_proba(p)[0, 1]
    contribs[feat] = base_prob - new_p

contrib_df = pd.DataFrame(list(contribs.items()), columns=["Feature", "Contribution"])
contrib_df = contrib_df.sort_values("Contribution", ascending=True)

fig2, ax2 = plt.subplots(figsize=(7, 3.5))
colors = ["#10B981" if v > 0 else "#EF4444" for v in contrib_df["Contribution"]]
ax2.barh(contrib_df["Feature"], contrib_df["Contribution"], color=colors)
ax2.axvline(0, color="black", lw=0.8)
ax2.set_xlabel("Contribution to Win Probability")
ax2.set_title("Feature Contributions (Local Explanation)", fontsize=11)
st.pyplot(fig2)
plt.close()

st.caption("Green = increases win probability | Red = decreases win probability")

# ── Raw input table ───────────────────────────────────────────────────────────
with st.expander("Show raw input to model"):
    st.dataframe(input_data)

st.markdown("""
---
*Built for ML Assignment | Algorithm: Gradient Boosting Classifier (sklearn)*
""")
