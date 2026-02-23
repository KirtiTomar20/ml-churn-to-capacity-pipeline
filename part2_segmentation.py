# ============================================================
# GeForce NOW - Player Segmentation Pipeline
# Part 2: K-Means Clustering + Dimensionality Reduction
# ============================================================
# Input:  data/telco_churn.csv
#         outputs/user_risk_scores.csv  (from Part 1)
# Output: outputs/user_segments.csv
#         outputs/eda/optimal_k.png
#         outputs/eda/segmentation_map.png
#         outputs/eda/segment_distribution.png
# ============================================================

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import mlflow
import mlflow.sklearn

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score

warnings.filterwarnings("ignore")

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

OUTPUT_DIR = "outputs/eda"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEGMENT_COLORS = {
    "power_user":     "#76b900",
    "casual_gamer":   "#1a73e8",
    "at_risk":        "#ff6d00",
    "churned_likely": "#e53935",
}

RENAME_MAP = {
    "customerID":       "user_id",
    "gender":           "gender",
    "SeniorCitizen":    "is_senior_user",
    "Partner":          "has_household_sharing",
    "Dependents":       "has_family_plan",
    "tenure":           "months_subscribed",
    "PhoneService":     "has_mobile_streaming",
    "MultipleLines":    "multi_device_streaming",
    "InternetService":  "connection_type",
    "OnlineSecurity":   "has_account_protection",
    "OnlineBackup":     "has_cloud_saves",
    "DeviceProtection": "has_device_warranty",
    "TechSupport":      "has_priority_support",
    "StreamingTV":      "streams_on_tv",
    "StreamingMovies":  "streams_4k_content",
    "Contract":         "subscription_plan",
    "PaperlessBilling": "uses_digital_billing",
    "PaymentMethod":    "payment_method",
    "MonthlyCharges":   "monthly_spend_usd",
    "TotalCharges":     "total_spend_usd",
    "Churn":            "churned",
}


# ============================================================
# Data Loading
# ============================================================

def load_data(raw_path="data/telco_churn.csv",
              risk_path="outputs/user_risk_scores.csv"):
    df = pd.read_csv(raw_path).rename(columns=RENAME_MAP)

    df["total_spend_usd"] = pd.to_numeric(df["total_spend_usd"], errors="coerce")
    df["monthly_spend_usd"] = pd.to_numeric(df["monthly_spend_usd"], errors="coerce")
    df["total_spend_usd"] = df["total_spend_usd"].fillna(
        df["monthly_spend_usd"] * df["months_subscribed"]
    )

    risk_df = pd.read_csv(risk_path)[
        ["user_id", "churn_risk_score", "risk_tier", "engagement_score"]
    ]
    df = df.merge(risk_df, on="user_id", how="left")

    print(f"Loaded {len(df)} users.")
    return df


# ============================================================
# Feature Engineering
# ============================================================

def build_cluster_features(df):
    df = df.copy()

    binary_cols = [
        "has_mobile_streaming", "multi_device_streaming",
        "streams_on_tv", "streams_4k_content",
        "has_cloud_saves", "has_priority_support",
        "has_account_protection", "uses_digital_billing",
    ]
    for col in binary_cols:
        df[col] = (df[col] == "Yes").astype(int)

    df["plan_stability"] = df["subscription_plan"].map(
        {"Month-to-month": 0, "One year": 1, "Two year": 2}
    ).fillna(0)

    df["connection_quality"] = df["connection_type"].map(
        {"No": 0, "DSL": 1, "Fiber optic": 2}
    ).fillna(0)

    feature_cols = [
        "months_subscribed",
        "monthly_spend_usd",
        "engagement_score",
        "churn_risk_score",
        "plan_stability",
        "connection_quality",
        "streams_on_tv",
        "streams_4k_content",
        "has_priority_support",
        "is_senior_user",
    ]

    X = df[feature_cols].fillna(0).values
    X_scaled = StandardScaler().fit_transform(X)

    return X_scaled, feature_cols, df


# ============================================================
# Optimal K Selection
# ============================================================

def find_optimal_k(X_scaled, k_range=range(2, 9)):
    inertias, silhouettes = [], []

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, labels))
        print(f"  k={k}  inertia={km.inertia_:,.0f}  silhouette={silhouettes[-1]:.4f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Optimal Number of Player Segments", fontsize=12)

    ax1.plot(list(k_range), inertias, marker="o", color="#76b900")
    ax1.set_title("Elbow Method")
    ax1.set_xlabel("Number of Clusters")
    ax1.set_ylabel("Inertia")
    ax1.grid(alpha=0.3)

    ax2.plot(list(k_range), silhouettes, marker="o", color="#1a73e8")
    ax2.set_title("Silhouette Score")
    ax2.set_xlabel("Number of Clusters")
    ax2.set_ylabel("Silhouette Score")
    ax2.grid(alpha=0.3)

    best_k = list(k_range)[int(np.argmax(silhouettes))]
    ax2.axvline(x=best_k, color="red", linestyle="--", label=f"Best k={best_k}")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/optimal_k.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Optimal k: {best_k}")
    return best_k


# ============================================================
# K-Means Clustering
# ============================================================

def run_kmeans(X_scaled, df, n_clusters=4):
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df = df.copy()
    df["cluster_id"] = km.fit_predict(X_scaled)

    sil = silhouette_score(X_scaled, df["cluster_id"])
    db = davies_bouldin_score(X_scaled, df["cluster_id"])

    print(f"Silhouette score:     {sil:.4f}")
    print(f"Davies-Bouldin score: {db:.4f}")

    profile = df.groupby("cluster_id").agg(
        n_users=("user_id", "count"),
        avg_tenure=("months_subscribed", "mean"),
        avg_spend=("monthly_spend_usd", "mean"),
        avg_engagement=("engagement_score", "mean"),
        avg_churn_risk=("churn_risk_score", "mean"),
        avg_plan_stability=("plan_stability", "mean"),
    ).round(3)

    print("\nCluster profiles:")
    print(profile.to_string())

    def assign_label(row):
        if row["avg_churn_risk"] > 0.55:
            return "churned_likely"
        elif row["avg_tenure"] > 30 and row["avg_engagement"] >= 3:
            return "power_user"
        elif row["avg_churn_risk"] > 0.35:
            return "at_risk"
        else:
            return "casual_gamer"

    segment_map = {cid: assign_label(profile.loc[cid]) for cid in profile.index}
    df["segment"] = df["cluster_id"].map(segment_map)

    print("\nSegment assignments:")
    for cid, label in segment_map.items():
        count = (df["segment"] == label).sum()
        print(f"  Cluster {cid} -> {label} ({count} users)")

    return df, km, sil, db


# ============================================================
# Visualization
# ============================================================

def visualize_segments(X_scaled, df):
    if HAS_UMAP:
        reducer = umap.UMAP(n_components=2, random_state=42)
        method = "UMAP"
    else:
        reducer = PCA(n_components=2, random_state=42)
        method = "PCA"

    embedding = reducer.fit_transform(X_scaled)
    df = df.copy()
    df["dim1"] = embedding[:, 0]
    df["dim2"] = embedding[:, 1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"GeForce NOW Player Segments ({method})", fontsize=12)

    colors = [SEGMENT_COLORS.get(s, "#999999") for s in df["segment"]]
    ax1.scatter(df["dim1"], df["dim2"], c=colors, alpha=0.4, s=6)
    ax1.set_title("Segment Labels")
    ax1.set_xlabel(f"{method} Component 1")
    ax1.set_ylabel(f"{method} Component 2")
    legend_handles = [
        mpatches.Patch(color=c, label=l.replace("_", " ").title())
        for l, c in SEGMENT_COLORS.items()
    ]
    ax1.legend(handles=legend_handles, fontsize=8)

    sc = ax2.scatter(
        df["dim1"], df["dim2"],
        c=df["churn_risk_score"],
        cmap="RdYlGn_r", alpha=0.4, s=6, vmin=0, vmax=1
    )
    ax2.set_title("Churn Risk Score Overlay")
    ax2.set_xlabel(f"{method} Component 1")
    plt.colorbar(sc, ax=ax2, label="Churn Risk Score")

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/segmentation_map.png", dpi=150, bbox_inches="tight")
    plt.close()

    return df


def plot_segment_distribution(df):
    counts = df["segment"].value_counts()
    colors = [SEGMENT_COLORS.get(s, "#999") for s in counts.index]
    total = len(df)

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(counts.index, counts.values, color=colors)

    for bar, val in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 10,
            f"{val:,} ({val / total * 100:.1f}%)",
            ha="center", fontsize=9
        )

    ax.set_title("Player Segment Distribution")
    ax.set_ylabel("Number of Players")
    ax.set_ylim(0, counts.max() * 1.2)
    ax.grid(axis="y", alpha=0.3)
    ax.set_xticklabels(
        [l.replace("_", " ").title() for l in counts.index], rotation=15
    )
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/segment_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()


# ============================================================
# Business Summary
# ============================================================

def segment_summary(df):
    summary = df.groupby("segment").agg(
        users=("user_id", "count"),
        avg_tenure_months=("months_subscribed", "mean"),
        avg_monthly_spend=("monthly_spend_usd", "mean"),
        avg_engagement=("engagement_score", "mean"),
        avg_churn_risk=("churn_risk_score", "mean"),
        churn_rate=("churned", lambda x: (x == "Yes").mean()),
    ).round(3)

    print("\nSegment summary:")
    print(summary.to_string())

    actions = {
        "power_user":     "Upsell Ultimate tier. Loyalty rewards. Beta feature access.",
        "casual_gamer":   "Re-engagement campaigns. Free trial of premium features.",
        "at_risk":        "Proactive outreach. Targeted discounts. Latency issue resolution.",
        "churned_likely": "Last-chance retention offer. Exit survey. Win-back campaign.",
    }

    print("\nRecommended actions by segment:")
    for seg, action in actions.items():
        count = (df["segment"] == seg).sum()
        pct = count / len(df) * 100
        print(f"  {seg:<20} ({count} users, {pct:.1f}%): {action}")

    return summary


# ============================================================
# Save Outputs
# ============================================================

def save_outputs(df):
    output_cols = [
        "user_id", "segment", "cluster_id",
        "churn_risk_score", "risk_tier",
        "months_subscribed", "monthly_spend_usd",
        "total_spend_usd", "engagement_score",
        "subscription_plan", "connection_type",
    ]
    cols = [c for c in output_cols if c in df.columns]
    df[cols].to_csv("outputs/user_segments.csv", index=False)
    print("\nSegmented user data saved to outputs/user_segments.csv")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    mlflow.set_experiment("GeForceNOW_Segmentation")

    df = load_data()
    X_scaled, feature_cols, df = build_cluster_features(df)
    best_k = find_optimal_k(X_scaled)

    with mlflow.start_run(run_name="KMeans_Segmentation"):
        df, km, sil, db = run_kmeans(X_scaled, df, n_clusters=best_k)

        mlflow.log_params({
            "n_clusters": best_k,
            "n_features": len(feature_cols),
            "n_users": len(df),
        })
        mlflow.log_metrics({
            "silhouette_score": round(sil, 4),
            "davies_bouldin_score": round(db, 4),
        })

    df = visualize_segments(X_scaled, df)
    plot_segment_distribution(df)
    segment_summary(df)
    save_outputs(df)

    print("\nPart 2 complete")
    print("To view MLflow runs: mlflow ui -> http://localhost:5000")