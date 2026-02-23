# Cloud Gaming Platform — Player Retention & Capacity Optimization

An end-to-end data science pipeline that predicts player churn, segments users
by behavioral profile, and prescriptively allocates cloud gaming server capacity
across global regions using constraint optimization.

---

## Motivation

Cloud gaming platforms face two tightly coupled problems:

1. **Retention** — identifying which players are likely to churn and why, so
   intervention can happen before they leave.
2. **Capacity** — allocating GPU server resources efficiently across regions and
   time slots to meet real demand without over-provisioning.

This project addresses both in a single connected pipeline, where the output of
the churn model directly informs the capacity optimizer.

---

## Pipeline Architecture

```
data/telco_churn.csv
        |
        v
[ Part 1: Churn Prediction ]
  - Feature engineering (cloud gaming context)
  - XGBoost / RandomForest / LogisticRegression / GradientBoosting
  - MLflow experiment tracking
  - Output: user_risk_scores.csv
        |
        v
[ Part 2: Player Segmentation ]
  - K-Means clustering (silhouette-optimized k)
  - UMAP / PCA dimensionality reduction
  - Segment labeling: power_user, casual_gamer, at_risk, churned_likely
  - Output: user_segments.csv
        |
        v
[ Part 3: Capacity Optimization ]
  - Demand simulation by region and time slot
  - CP-SAT constraint optimization (Google OR-Tools)
  - Constraints: SLA load factor, infrastructure ceiling, smooth ramp
  - Output: capacity_plan.csv
```

---

## Results

### Part 1 — Churn Prediction

| Model               | ROC-AUC | F1 Score |
|---------------------|---------|----------|
| XGBoost             | ~0.84   | ~0.62    |
| Random Forest       | ~0.83   | ~0.60    |
| Gradient Boosting   | ~0.83   | ~0.61    |
| Logistic Regression | ~0.75   | ~0.55    |

Top churn predictors: tenure, subscription plan stability, monthly spend,
engagement score, and connection quality.

### Part 2 — Player Segmentation

4 behavioral segments identified across 7,043 users:

| Segment        | Description                                        | Recommended Action                          |
|----------------|----------------------------------------------------|---------------------------------------------|
| power_user     | Long tenure, high engagement, low churn risk       | Upsell premium tier, loyalty rewards        |
| casual_gamer   | Moderate usage, low risk, low spend                | Re-engagement campaigns, feature trials     |
| at_risk        | Medium-high churn risk, declining engagement       | Proactive outreach, targeted discounts      |
| churned_likely | High churn probability, minimal feature usage      | Last-chance offer, exit survey, win-back    |

### Part 3 — Capacity Optimization

- Solver status: **OPTIMAL**
- 5 regions, 6 time slots (4-hour blocks, 24-hour cycle)
- Average server utilization: **83.7%** (within 85% SLA threshold)
- Total simulated allocation cost: **$3,079.50**
- Peak demand correctly routed to 20-24 UTC evening slot
- EU-Central flagged as highest utilization region (95.3%) — candidate for
  capacity upgrade in peak hours

---

## Project Structure

```
.
├── data/
│   └── telco_churn.csv              # Source dataset (Kaggle Telco Churn)
├── outputs/
│   ├── user_risk_scores.csv         # Churn probability per user (Part 1)
│   ├── user_segments.csv            # Segment labels per user (Part 2)
│   ├── capacity_plan.csv            # Optimized server allocation (Part 3)
│   └── eda/
│       ├── churn_analysis.png
│       ├── feature_importance.png
│       ├── confusion_matrix.png
│       ├── optimal_k.png
│       ├── segmentation_map.png
│       ├── segment_distribution.png
│       ├── capacity_allocation.png
│       └── capacity_vs_demand.png
├── part1_churn_prediction.py
├── part2_segmentation.py
├── part3_capacity_optimizer.py
├── requirements.txt
└── README.md
```

---

## Setup

```bash
git clone https://github.com/<your-username>/cloud-gaming-churn-capacity
cd cloud-gaming-churn-capacity

pip install -r requirements.txt
```

Download the dataset from Kaggle:
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Save it to `data/telco_churn.csv`, then run each part in order:

```bash
python part1_churn_prediction.py
python part2_segmentation.py
python part3_capacity_optimizer.py
```

To inspect MLflow experiment runs:

```bash
mlflow ui
# Open http://localhost:5000
```

---

## Dataset Note

This project uses the publicly available Telco Customer Churn dataset as a
proxy for cloud gaming subscriber data. Column names and feature semantics have
been reframed to reflect a cloud gaming product context (e.g., `tenure` ->
`months_subscribed`, `StreamingTV` -> `streams_on_tv`). The modeling approach,
pipeline architecture, and optimization logic are directly applicable to real
platform telemetry data.

---

## Tech Stack

- **Python** — pandas, numpy, scikit-learn, XGBoost
- **MLflow** — experiment tracking, model registry
- **Google OR-Tools CP-SAT** — prescriptive constraint optimization
- **UMAP / PCA** — dimensionality reduction for segment visualization
- **Matplotlib / Seaborn** — visualization

---

## Author

Kirti Tomar
MS Artificial Intelligence and Business Analytics, University of South Florida
[LinkedIn](https://linkedin.com/in/kirti-tomar) | [GitHub](https://github.com/KirtiTomar20)