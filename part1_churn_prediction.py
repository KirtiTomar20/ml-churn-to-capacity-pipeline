
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, roc_auc_score, confusion_matrix,
    precision_recall_curve, average_precision_score, f1_score
)
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier
import os

# ============================================================
# STEP 1: Load & Rename Columns to GeForce NOW Context
# ============================================================

def load_and_rename(filepath="data/telco_churn.csv"):
    """
    Load Telco dataset and rename columns to cloud gaming equivalents.
    This reframes the problem in GeForce NOW terminology.
    """
    df = pd.read_csv(filepath)

    rename_map = {
        "customerID":        "user_id",
        "gender":            "gender",
        "SeniorCitizen":     "is_senior_user",
        "Partner":           "has_household_sharing",
        "Dependents":        "has_family_plan",
        "tenure":            "months_subscribed",
        "PhoneService":      "has_mobile_streaming",
        "MultipleLines":     "multi_device_streaming",
        "InternetService":   "connection_type",           # DSL=WiFi, Fiber=Wired, No=None
        "OnlineSecurity":    "has_account_protection",
        "OnlineBackup":      "has_cloud_saves",
        "DeviceProtection":  "has_device_warranty",
        "TechSupport":       "has_priority_support",
        "StreamingTV":       "streams_on_tv",
        "StreamingMovies":   "streams_4k_content",
        "Contract":          "subscription_plan",         # Month=Monthly, 1yr=Annual, 2yr=Biennial
        "PaperlessBilling":  "uses_digital_billing",
        "PaymentMethod":     "payment_method",
        "MonthlyCharges":    "monthly_spend_usd",
        "TotalCharges":      "total_spend_usd",
        "Churn":             "churned"
    }

    df = df.rename(columns=rename_map)
    return df


# ============================================================
# STEP 2: Exploratory Data Analysis
# ============================================================

def run_eda(df, output_dir="outputs/eda"):
    os.makedirs(output_dir, exist_ok=True)

    churn_counts = df["churned"].value_counts()
    churn_rate = df["churned"].map({"Yes": 1, "No": 0}).mean()

    # Plot 1: Churn rate by subscription plan
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("GeForce NOW - Player Churn Analysis", fontsize=14, fontweight="bold")

    plan_churn = df.groupby("subscription_plan")["churned"].apply(
        lambda x: (x == "Yes").mean()
    ).sort_values(ascending=False)
    axes[0].bar(plan_churn.index, plan_churn.values, color=["#76b900", "#1a73e8", "#ff6d00"])
    axes[0].set_title("Churn Rate by Subscription Plan")
    axes[0].set_ylabel("Churn Rate")
    axes[0].set_ylim(0, 1)
    for i, v in enumerate(plan_churn.values):
        axes[0].text(i, v + 0.01, f"{v:.1%}", ha="center", fontweight="bold")

    # Plot 2: Tenure distribution by churn
    churned = df[df["churned"] == "Yes"]["months_subscribed"]
    retained = df[df["churned"] == "No"]["months_subscribed"]
    axes[1].hist(retained, bins=30, alpha=0.6, label="Retained", color="#76b900")
    axes[1].hist(churned, bins=30, alpha=0.6, label="Churned", color="#ff4444")
    axes[1].set_title("Months Subscribed: Churned vs Retained")
    axes[1].set_xlabel("Months Subscribed")
    axes[1].legend()

    # Plot 3: Monthly spend vs churn
    df_plot = df.copy()
    df_plot["monthly_spend_usd"] = pd.to_numeric(df_plot["monthly_spend_usd"], errors="coerce")
    axes[2].boxplot(
        [df_plot[df_plot["churned"] == "No"]["monthly_spend_usd"].dropna(),
         df_plot[df_plot["churned"] == "Yes"]["monthly_spend_usd"].dropna()],
        labels=["Retained", "Churned"],
        patch_artist=True,
        boxprops=dict(facecolor="#76b900", alpha=0.7)
    )
    axes[2].set_title("Monthly Spend by Churn Status")
    axes[2].set_ylabel("Monthly Spend (USD)")

    plt.tight_layout()
    plt.savefig(f"{output_dir}/churn_analysis.png", dpi=150, bbox_inches="tight")
    plt.close()


# ============================================================
# STEP 3: Feature Engineering
# ============================================================

def engineer_features(df):
    """
    Create meaningful features for churn prediction.
    These mirror real signals GeForce NOW would track.
    """
    df = df.copy()

    # Fix data types
    df["total_spend_usd"] = pd.to_numeric(df["total_spend_usd"], errors="coerce")
    df["monthly_spend_usd"] = pd.to_numeric(df["monthly_spend_usd"], errors="coerce")
    df["total_spend_usd"] = df["total_spend_usd"].fillna(
        df["monthly_spend_usd"] * df["months_subscribed"]
    )

    # --- Engineered features ---

    # Avg spend per session proxy
    df["avg_monthly_spend"] = df["total_spend_usd"] / (df["months_subscribed"] + 1)

    # User engagement score (count of active features)
    engagement_cols = [
        "has_mobile_streaming", "multi_device_streaming",
        "streams_on_tv", "streams_4k_content",
        "has_cloud_saves", "has_priority_support"
    ]
    df["engagement_score"] = df[engagement_cols].apply(
        lambda row: sum(1 for v in row if v == "Yes"), axis=1
    )

    # Is a high-value user?
    df["is_high_value"] = (df["monthly_spend_usd"] > df["monthly_spend_usd"].median()).astype(int)

    # Early tenure (first 6 months = highest churn risk window)
    df["is_early_tenure"] = (df["months_subscribed"] <= 6).astype(int)

    # Loyalty tier
    df["loyalty_tier"] = pd.cut(
        df["months_subscribed"],
        bins=[0, 6, 12, 24, 72],
        labels=["new", "developing", "established", "loyal"]
    )

    # Spend trend proxy: high monthly but low total = recent high spender
    df["spend_acceleration"] = df["monthly_spend_usd"] / (df["avg_monthly_spend"] + 1)

    # Has no premium features = risk signal
    df["no_premium_features"] = (df["engagement_score"] == 0).astype(int)

    return df


# ============================================================
# STEP 4: Preprocessing
# ============================================================

def preprocess(df):
    df = df.copy()

    # Target
    df["churned"] = (df["churned"] == "Yes").astype(int)

    # Drop ID
    df = df.drop(columns=["user_id"])

    # Encode categoricals
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    le = LabelEncoder()
    for col in cat_cols:
        df[col] = le.fit_transform(df[col].astype(str))

    X = df.drop(columns=["churned"])
    y = df["churned"]

    return X, y


# ============================================================
# STEP 5: Train Models with MLflow Tracking
# ============================================================

def train_models(X, y, experiment_name="GeForceNOW_Churn_Prediction"):
    mlflow.set_experiment(experiment_name)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=5,
            class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
            eval_metric="logloss", random_state=42, verbosity=0
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=150, max_depth=4, learning_rate=0.05,
            random_state=42
        )
    }

    results = {}
    best_auc = 0
    best_model_name = None

    

    for name, model in models.items():
        with mlflow.start_run(run_name=name):
            # Use scaled data for LR, raw for tree models
            Xtr = X_train_scaled if name == "LogisticRegression" else X_train
            Xte = X_test_scaled if name == "LogisticRegression" else X_test

            model.fit(Xtr, y_train)
            y_pred = model.predict(Xte)
            y_prob = model.predict_proba(Xte)[:, 1]

            # Metrics
            auc = roc_auc_score(y_test, y_prob)
            ap = average_precision_score(y_test, y_prob)
            f1 = f1_score(y_test, y_pred)
            report = classification_report(y_test, y_pred, output_dict=True)

            # Log to MLflow
            mlflow.log_params({
                "model_type": name,
                "train_size": len(X_train),
                "test_size": len(X_test),
                "churn_rate": float(y.mean()),
                "n_features": X.shape[1]
            })
            mlflow.log_metrics({
                "roc_auc": round(auc, 4),
                "avg_precision": round(ap, 4),
                "f1_score": round(f1, 4),
                "precision": round(report["1"]["precision"], 4),
                "recall": round(report["1"]["recall"], 4),
            })

            if name != "LogisticRegression":
                mlflow.sklearn.log_model(model, artifact_path=f"model_{name}")

            results[name] = {
                "model": model,
                "auc": auc,
                "ap": ap,
                "f1": f1,
                "y_pred": y_pred,
                "y_prob": y_prob,
                "X_test": Xte,
                "y_test": y_test
            }

            

            if auc > best_auc:
                best_auc = auc
                best_model_name = name

    print(f"Best Model: {best_model_name} (AUC = {best_auc:.4f})")
    return results, best_model_name, X_test, y_test, scaler


# ============================================================
# STEP 6: Feature Importance & Risk Scoring
# ============================================================

def analyze_best_model(results, best_model_name, X, output_dir="outputs/eda"):
    os.makedirs(output_dir, exist_ok=True)
    best = results[best_model_name]
    model = best["model"]

    # Feature importance
    if hasattr(model, "feature_importances_"):
        importance_df = pd.DataFrame({
            "feature": X.columns,
            "importance": model.feature_importances_
        }).sort_values("importance", ascending=False).head(15)

        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.barh(
            importance_df["feature"][::-1],
            importance_df["importance"][::-1],
            color="#76b900"
        )
        ax.set_title(f"Top 15 Churn Predictors ({best_model_name})\nGeForce NOW Player Retention Model",
                     fontweight="bold")
        ax.set_xlabel("Feature Importance Score")
        plt.tight_layout()
        plt.savefig(f"{output_dir}/feature_importance.png", dpi=150, bbox_inches="tight")
        plt.close()

    # Confusion matrix
    cm = confusion_matrix(best["y_test"], best["y_pred"])
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
                xticklabels=["Retained", "Churned"],
                yticklabels=["Retained", "Churned"])
    ax.set_title(f"Confusion Matrix - {best_model_name}")
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()


# ============================================================
# STEP 7: Generate Churn Risk Scores per User Segment
# ============================================================

def generate_risk_scores(df_original, results, best_model_name, scaler):
    """
    Output a risk score for every user — this feeds into Part 3 (capacity optimizer).
    """
    best = results[best_model_name]
    model = best["model"]

    df_scored = df_original.copy()
    df_scored["churned_label"] = (df_scored["churned"] == "Yes").astype(int)

    # Preprocess for scoring
    # Drop identifiers/labels so prediction input matches training features
    df_proc = df_scored.drop(columns=["user_id", "churned", "churned_label"], errors="ignore")
    df_proc["total_spend_usd"] = pd.to_numeric(df_proc["total_spend_usd"], errors="coerce").fillna(0)
    df_proc["monthly_spend_usd"] = pd.to_numeric(df_proc["monthly_spend_usd"], errors="coerce").fillna(0)

    cat_cols = df_proc.select_dtypes(include=["object", "category"]).columns
    le = LabelEncoder()
    for col in cat_cols:
        df_proc[col] = le.fit_transform(df_proc[col].astype(str))

    # Prepare input for model. Apply scaler for models that were trained on scaled data (e.g., LogisticRegression).
    if isinstance(model, LogisticRegression):
        X_input = scaler.transform(df_proc.values)
    else:
        X_input = df_proc.values

    probs = model.predict_proba(X_input)[:, 1]
    df_scored["churn_risk_score"] = probs

    # Risk tier
    df_scored["risk_tier"] = pd.cut(
        df_scored["churn_risk_score"],
        bins=[0, 0.3, 0.6, 1.0],
        labels=["low_risk", "medium_risk", "high_risk"]
    )

    os.makedirs("outputs", exist_ok=True)
    df_scored[["user_id", "churn_risk_score", "risk_tier",
               "months_subscribed", "monthly_spend_usd",
               "subscription_plan", "engagement_score"]].to_csv(
        "outputs/user_risk_scores.csv", index=False
    )

    return df_scored


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":


    # 1. Load data
    df = load_and_rename("data/telco_churn.csv")

    # 2. EDA
    run_eda(df)

    # 3. Feature engineering
    df = engineer_features(df)

    # 4. Preprocess
    X, y = preprocess(df)

    # 5. Train & track with MLflow
    results, best_model_name, X_test, y_test, scaler = train_models(X, y)

    # 6. Analyze best model
    analyze_best_model(results, best_model_name, X)

    # 7. Generate risk scores (input for Part 3)
    df_raw = load_and_rename("data/telco_churn.csv")
    df_raw = engineer_features(df_raw)
    df_scored = generate_risk_scores(df_raw, results, best_model_name, scaler)

    print("PART 1 COMPLETE")