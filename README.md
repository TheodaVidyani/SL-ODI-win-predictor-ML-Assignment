# Sri Lanka ODI Match Win Predictor

> **CM4370 — Machine Learning and Pattern Recognition Assignment**  
> Binary classification model to predict Sri Lanka ODI match outcomes using Gradient Boosting

---

## Overview

This project predicts whether Sri Lanka will **win or lose** an ODI cricket match using only **pre-match contextual information** — information available before the first ball is bowled.

The model is trained on **839 ODI matches** played by Sri Lanka between **1975 and 2024**, sourced from ESPNcricinfo. A full interactive web dashboard is built using **Streamlit**.

---

## Problem Statement

**Can we predict whether Sri Lanka will win an ODI match using only pre-match features such as toss outcome, home/away venue, opponent, and year?**

This is a **binary classification** task:
- `1` - Sri Lanka **Wins**
- `0` - Sri Lanka **Loses**

---

## Algorithm — Gradient Boosting Classifier

The algorithm used is **`sklearn.ensemble.GradientBoostingClassifier`** — not covered in lectures (which focused on Decision Trees, Logistic Regression, and k-NN).

Gradient Boosting builds trees **sequentially**, where each new tree corrects the errors of the previous one by fitting to the residuals (gradient of the loss function).

**Why Gradient Boosting?**
- Handles non-linear feature interactions naturally
- No feature scaling required (tree-based)
- Strong overfitting control via learning rate + min leaf size
- Industry standard for structured/tabular data

**Hyperparameters** (tuned via GridSearchCV with 5-fold cross-validation):

| Parameter | Value |
|---|---|
| `n_estimators` | 200 |
| `learning_rate` | 0.05 |
| `max_depth` | 4 |
| `subsample` | 1.0 |
| `min_samples_leaf` | 10 |

---

## Dataset

| Property | Value |
|---|---|
| Source | [ESPNcricinfo](https://www.espncricinfo.com) |
| Raw records | 910 matches |
| Usable records | 839 (after removing no-result/abandoned) |
| Period | 1975 – 2024 |
| Features | 8 pre-match features |
| Target | Win (1) / Loss (0) |
| Class balance | 401 wins (47.8%) / 438 losses (52.2%) |

### Features Used

| Feature | Description |
|---|---|
| `Won_Toss` | 1 if Sri Lanka won the toss |
| `Bat_First` | 1 if Sri Lanka batted first |
| `Bat_Toss_Interaction` | Won toss AND chose to bat |
| `Is_Home` | 1 if match played in Sri Lanka |
| `Opp_Encoded` | Opponent team (label encoded) |
| `Ground_Encoded` | Venue (label encoded) |
| `Year` | Year of the match (1975–2024) |
| `Month` | Month of the match (1–12) |

> `Margin` and `BR` columns were **excluded** to prevent data leakage — they are only known after the match ends.

---

## Model Performance

| Split | Accuracy | F1 Score | AUC-ROC |
|---|---|---|---|
| Training | 86.0% | 0.852 | 0.952 |
| Validation | 63.5% | 0.610 | 0.686 |
| **Test** | **57.9%** | **0.547** | **0.643** |

> The test AUC of **0.643** is meaningfully above the random baseline of 0.50. The gap between train and test accuracy reflects cricket's inherent randomness — pre-match features alone have limited predictive power for individual match outcomes.

### Confusion Matrix
![Confusion Matrix](plots/confusion_matrix.png)

### ROC Curve
![ROC Curve](plots/roc_curve.png)

### Feature Importances
![Feature Importance](plots/feature_importance.png)

### Learning Curve
![Learning Curve](plots/learning_curve.png)

---

## Explainability

Three explainability methods were applied:

### 1. Built-in Feature Importance
Shows how much each feature reduces impurity across all 200 trees. **Year** is the top feature, reflecting Sri Lanka's changing team quality over 50 years.

### 2. Permutation Importance
More reliable — shuffles each feature and measures accuracy drop. **Is_Home** is the strongest generalisation signal: Sri Lanka wins **63% at home vs 41% away**.

![Permutation Importance](plots/permutation_importance.png)

### 3. Partial Dependence Plots (PDP)
Shows *how* each feature affects the prediction. The Year PDP shows a clear upward trend from 1975 → 2005 (Sri Lanka's rise), peaking around 2000–2010 (golden era), then declining — perfectly matching real cricket history.

![PDP](plots/pdp.png)

---

## Web Application (Streamlit)

A full interactive dashboard built with Streamlit

### Running the App

```bash
# 1. Install dependencies
pip install streamlit pandas numpy matplotlib scikit-learn

# 2. Make sure gbc_model.pkl is in the same folder
# (run regenerate_model.py first if needed — see below)

# 3. Launch the app
streamlit run app_streamlit.py
```

The app opens automatically at `http://localhost:8501`

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/YourUsername/sl-odi-win-predictor.git
cd sl-odi-win-predictor
```

### 2. Install dependencies

```bash
pip install streamlit pandas numpy matplotlib scikit-learn
```

### 3. Generate the trained model

Run this in **Google Colab** or locally (upload `sl_match_results_odi.csv` first):

```bash
python regenerate_model.py
```

This trains the Gradient Boosting model and saves it as `gbc_model.pkl` (~372 KB).

### 4. Run the full notebook

Open `STEP_BY_STEP_COLAB.ipynb` in Google Colab or Jupyter Notebook for the complete step-by-step analysis including all charts.

### 5. Launch the web app

```bash
streamlit run app_streamlit_v2.py
```

## Limitations

- Test accuracy of 58% reflects cricket's inherent randomness
- No player-level data (squad changes, injuries, current form)
- Random split used — a temporal split would better simulate real forecasting
- Predictions for future years involve extrapolation beyond training data
- Not intended for gambling or high-stakes decisions

---

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.10+ |
| ML | scikit-learn (GradientBoostingClassifier) |
| Data | pandas, numpy |
| Visualisation | matplotlib, seaborn |
| Explainability | sklearn.inspection (PDP, Permutation Importance) |
| Web App | Streamlit |
| Notebook | Google Colab / Jupyter |

<div align="center">
  <b>Built with 🏏 and Python</b>
</div>
