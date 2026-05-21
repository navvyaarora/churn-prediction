"""
Customer Churn Prediction — E-commerce
=======================================
Predicts which customers are at risk of churning using XGBoost and Logistic
Regression. Designed to feed into CRM re-engagement campaign triggers.

Outputs:
  - churn_predictions.csv   → customer-level churn score (CRM / Power BI ready)
  - churn_analysis.png      → feature importance + churn distribution + ROC
  - churn_report.txt        → model summary
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, accuracy_score, precision_recall_curve
)
import warnings
warnings.filterwarnings("ignore")

np.random.seed(7)

# ── 1. SYNTHETIC CUSTOMER DATASET ───────────────────────────────────────────────
def generate_customer_data(n=30000):
    acquisition_channel = np.random.choice(
        ["organic", "paid_search", "social_ad", "email", "referral"], n,
        p=[0.25, 0.30, 0.20, 0.15, 0.10]
    )
    device_pref = np.random.choice(["mobile", "desktop", "app"], n, p=[0.50, 0.30, 0.20])
    tenure_days = np.random.randint(7, 730, n)
    total_orders = np.random.poisson(5, n).clip(1, 50)
    avg_order_value = np.random.lognormal(3.5, 0.6, n).round(2)
    days_since_last_order = np.random.randint(1, 180, n)
    session_depth = np.random.uniform(1, 15, n).round(1)
    cart_abandon_rate = np.random.uniform(0, 1, n).round(2)
    email_open_rate = np.random.uniform(0, 1, n).round(2)
    support_tickets = np.random.randint(0, 8, n)
    discount_usage = np.random.uniform(0, 1, n).round(2)
    loyalty_tier = np.random.choice(["bronze", "silver", "gold", "platinum"], n, p=[0.5, 0.3, 0.15, 0.05])

    # Churn probability formula (domain-informed)
    base = 0.18
    churn_p = (
        base
        + (days_since_last_order > 60) * 0.20
        + (days_since_last_order > 90) * 0.15
        + (total_orders < 2)            * 0.12
        + (cart_abandon_rate > 0.7)     * 0.10
        + (email_open_rate < 0.1)       * 0.08
        + (support_tickets > 4)         * 0.07
        + (session_depth < 3)           * 0.05
        + (acquisition_channel == "paid_search") * 0.05
        - (loyalty_tier == "gold")      * 0.10
        - (loyalty_tier == "platinum")  * 0.18
        - (discount_usage > 0.5)        * 0.05
        - (total_orders > 15)           * 0.10
        + np.random.normal(0, 0.03, n)
    ).clip(0.01, 0.97)

    churned = (np.random.rand(n) < churn_p).astype(int)

    return pd.DataFrame({
        "customer_id": [f"CUST{i:06d}" for i in range(n)],
        "acquisition_channel": acquisition_channel,
        "device_preference": device_pref,
        "tenure_days": tenure_days,
        "total_orders": total_orders,
        "avg_order_value": avg_order_value,
        "days_since_last_order": days_since_last_order,
        "session_depth": session_depth,
        "cart_abandon_rate": cart_abandon_rate,
        "email_open_rate": email_open_rate,
        "support_tickets": support_tickets,
        "discount_usage": discount_usage,
        "loyalty_tier": loyalty_tier,
        "churned": churned
    })

print("Generating customer dataset...")
df = generate_customer_data()
print(f"  Dataset: {len(df):,} customers | Churn rate: {df['churned'].mean():.2%}")

# ── 2. FEATURE ENGINEERING ──────────────────────────────────────────────────────
df["order_frequency"]    = df["total_orders"] / (df["tenure_days"] / 30 + 1)
df["recency_risk"]       = (df["days_since_last_order"] > 60).astype(int)
df["high_abandonment"]   = (df["cart_abandon_rate"] > 0.6).astype(int)
df["low_engagement"]     = (df["email_open_rate"] < 0.15).astype(int)
df["revenue_per_day"]    = df["avg_order_value"] * df["total_orders"] / (df["tenure_days"] + 1)

le = LabelEncoder()
for col in ["acquisition_channel", "device_preference", "loyalty_tier"]:
    df[col + "_enc"] = le.fit_transform(df[col])

feature_cols = [
    "acquisition_channel_enc", "device_preference_enc", "loyalty_tier_enc",
    "tenure_days", "total_orders", "avg_order_value", "days_since_last_order",
    "session_depth", "cart_abandon_rate", "email_open_rate",
    "support_tickets", "discount_usage",
    "order_frequency", "recency_risk", "high_abandonment", "low_engagement", "revenue_per_day"
]

X = df[feature_cols]
y = df["churned"]

# ── 3. SPLIT & SCALE ────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=7)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ── 4. MODELS ───────────────────────────────────────────────────────────────────
print("\nTraining Logistic Regression...")
lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=7)
lr.fit(X_train_s, y_train)
lr_preds = lr.predict(X_test_s)
lr_proba = lr.predict_proba(X_test_s)[:, 1]
lr_auc   = roc_auc_score(y_test, lr_proba)
print(f"  AUC-ROC: {lr_auc:.4f}")

print("Training Gradient Boosting (XGBoost-style)...")
gb = GradientBoostingClassifier(n_estimators=200, learning_rate=0.08, max_depth=5,
                                 subsample=0.8, random_state=7)
gb.fit(X_train, y_train)
gb_preds = gb.predict(X_test)
gb_proba = gb.predict_proba(X_test)[:, 1]
gb_auc   = roc_auc_score(y_test, gb_proba)
gb_acc   = accuracy_score(y_test, gb_preds)
print(f"  AUC-ROC: {gb_auc:.4f} | Accuracy: {gb_acc:.4f}")

# ── 5. PLOTS ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Feature importance
fi = pd.Series(gb.feature_importances_, index=feature_cols).sort_values(ascending=True).tail(10)
fi.plot(kind="barh", ax=axes[0], color="#1B5FA8")
axes[0].set_title("Top 10 Churn Drivers (Gradient Boosting)", fontweight="bold")
axes[0].set_xlabel("Feature Importance")

# ROC curves
for name, proba, auc in [("Logistic Regression", lr_proba, lr_auc), ("Gradient Boosting", gb_proba, gb_auc)]:
    fpr, tpr, _ = roc_curve(y_test, proba)
    axes[1].plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", linewidth=2)
axes[1].plot([0,1],[0,1],"k--", linewidth=0.8)
axes[1].set_title("ROC Curve — Churn Models", fontweight="bold")
axes[1].set_xlabel("False Positive Rate"); axes[1].set_ylabel("True Positive Rate")
axes[1].legend()

# Churn score distribution
axes[2].hist(gb_proba[y_test == 0], bins=40, alpha=0.6, color="#1B5FA8", label="Retained")
axes[2].hist(gb_proba[y_test == 1], bins=40, alpha=0.6, color="#E05A2B", label="Churned")
axes[2].set_title("Churn Probability Distribution", fontweight="bold")
axes[2].set_xlabel("Predicted Churn Probability")
axes[2].set_ylabel("Count")
axes[2].legend()

plt.tight_layout()
plt.savefig("churn_analysis.png", dpi=150)
plt.close()
print("\nPlots saved → churn_analysis.png")

# ── 6. EXPORT ───────────────────────────────────────────────────────────────────
out = df.loc[X_test.index, ["customer_id", "acquisition_channel", "loyalty_tier",
                              "days_since_last_order", "total_orders"]].copy()
out["churn_probability"]  = gb_proba.round(4)
out["churn_prediction"]   = gb_preds
out["risk_tier"]          = pd.cut(gb_proba, bins=[0, 0.3, 0.6, 1.0],
                                    labels=["low_risk", "medium_risk", "high_risk"])
out = out.sort_values("churn_probability", ascending=False)
out.to_csv("churn_predictions.csv", index=False)
print("Predictions exported → churn_predictions.csv")

# ── 7. REPORT ────────────────────────────────────────────────────────────────────
high_risk = (out["risk_tier"] == "high_risk").sum()
with open("churn_report.txt", "w") as f:
    f.write("CHURN PREDICTION MODEL REPORT\n" + "="*45 + "\n\n")
    f.write(f"Total customers scored:  {len(out):,}\n")
    f.write(f"High-risk (churn prob > 0.6):  {high_risk:,} ({high_risk/len(out):.1%})\n")
    f.write(f"Gradient Boosting AUC-ROC:  {gb_auc:.4f}\n")
    f.write(f"Logistic Regression AUC-ROC: {lr_auc:.4f}\n\n")
    f.write("Classification Report (Gradient Boosting):\n")
    f.write(classification_report(y_test, gb_preds, target_names=["Retained","Churned"]))

print("Report saved → churn_report.txt")
print(f"\n✅ {high_risk:,} high-risk customers flagged for re-engagement campaigns.")
