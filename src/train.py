from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "churn_model.joblib"
FIGURES_DIR = ROOT / "reports" / "figures"
METRICS_PATH = ROOT / "reports" / "metrics.json"


def generate_dataset(n_samples: int = 2500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tenure_months = rng.integers(1, 73, size=n_samples)
    monthly_charges = rng.uniform(20.0, 120.0, size=n_samples).round(2)
    support_tickets = rng.poisson(1.5, size=n_samples)
    contract_type = rng.choice(
        ["Month-to-Month", "One-Year", "Two-Year"],
        size=n_samples,
        p=[0.55, 0.25, 0.20],
    )
    payment_method = rng.choice(
        ["Electronic Check", "Credit Card", "Bank Transfer"],
        size=n_samples,
        p=[0.45, 0.30, 0.25],
    )

    logit = (
        -1.6
        - 0.04 * tenure_months
        + 0.025 * monthly_charges
        + 0.55 * support_tickets
        + np.where(contract_type == "Month-to-Month", 1.1, 0.0)
        + np.where(contract_type == "Two-Year", -1.2, 0.0)
        + np.where(payment_method == "Electronic Check", 0.45, 0.0)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churn = (rng.uniform(0, 1, size=n_samples) < prob).astype(int)

    return pd.DataFrame(
        {
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "support_tickets": support_tickets,
            "contract_type": contract_type,
            "payment_method": payment_method,
            "churn": churn,
        }
    )


def build_pipeline() -> Pipeline:
    numeric = ["tenure_months", "monthly_charges", "support_tickets"]
    categorical = ["contract_type", "payment_method"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=8,
        class_weight="balanced",
        random_state=42,
    )

    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def save_plots(y_test, y_prob, pipeline: Pipeline) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = pipeline.named_steps["model"].feature_importances_
    order = np.argsort(importances)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_test, y_prob):.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].set_title("ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend()

    axes[1].plot(recall, precision, color="tab:orange")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")

    axes[2].barh(feature_names[order], importances[order], color="tab:green")
    axes[2].set_title("Feature Importances")
    axes[2].tick_params(axis="y", labelsize=8)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "evaluation.png", dpi=150)
    plt.close(fig)


def main() -> None:
    df = generate_dataset()
    X = df.drop(columns=["churn"])
    y = df["churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "rows_total": int(len(df)),
        "rows_train": int(len(X_train)),
        "rows_test": int(len(X_test)),
        "churn_rate": round(float(y.mean()), 4),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "f1": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    save_plots(y_test, y_prob, pipeline)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
