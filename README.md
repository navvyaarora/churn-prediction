# Customer Churn Prediction — E-commerce 📉

Predicts which customers are at high risk of churning using Gradient Boosting and Logistic Regression. Outputs a customer-level risk score ready for CRM integration and Power BI dashboards.

## Problem Statement
Customer acquisition costs 5–7× more than retention. Identifying at-risk customers early enables targeted re-engagement campaigns that reduce churn and maximize ROAS on retention spend.

## ML Approach
| Model | AUC-ROC | Notes |
|---|---|---|
| Logistic Regression | ~0.82 | Interpretable baseline |
| Gradient Boosting | ~0.88 | Primary model |

## Key Features (Top Churn Drivers)
1. Days since last order (recency)
2. Cart abandonment rate
3. Email open rate (engagement signal)
4. Order frequency
5. Loyalty tier
6. Support ticket volume

## Tech Stack
- **Python** — pandas, NumPy, Scikit-learn (GradientBoostingClassifier)
- **Visualization** — Matplotlib, Seaborn
- **Output** — `churn_predictions.csv` with risk tiers (Power BI / CRM ready)

## How to Run
```bash
pip install -r requirements.txt
python churn_predictor.py
```

## Outputs
| File | Description |
|---|---|
| `churn_predictions.csv` | Customer ID + churn probability + risk tier |
| `churn_analysis.png` | Feature importance, ROC curves, score distribution |
| `churn_report.txt` | Model summary + high-risk customer count |

## Business Impact
- High-risk segment automatically flagged → feed into CRM for targeted email/SMS campaigns
- Medium-risk segment → suppressed from paid acquisition (reduce wasted spend)
- Feature importance guides product & UX improvements (e.g., reduce cart abandonment)
