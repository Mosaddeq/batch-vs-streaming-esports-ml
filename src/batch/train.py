from __future__ import annotations

from pathlib import Path
import json
import os
import time

import joblib
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


# ------------------------------------------------------------
# TRAIN SCRIPT
# ------------------------------------------------------------
# goal:
# - load clean gold feature dataset
# - split by GameID to avoid leakage
# - train 3 models: logistic regression, random forest, xgboost
# - compare predictive performance + inference latency
# - choose final model
# - save final model artifacts
#
# run from thesis root with:
# python -m src.batch.train
# ------------------------------------------------------------


def get_project_root() -> Path:
    """Return thesis project root based on this file location."""
    return Path(__file__).resolve().parents[2]


def load_gold_dataset(project_root: Path) -> pd.DataFrame:
    """Load final gold parquet created by build_features.py."""
    gold_path = project_root / "data" / "gold" / "round_team_features.parquet"
    return pd.read_parquet(gold_path)


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return final model feature list."""
    feature_cols = [
        "ScoreDiff",
        "Round",
        "EconomyAdv",
        "EconomyRatio",
        "BuyAdvantage",
        "BuyAdvRatio",
        "TeamMapBias",
    ]

    if "PrevRoundWin" in df.columns:
        feature_cols.append("PrevRoundWin")

    return feature_cols


def prepare_train_test_split(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "Target",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """
    Split dataset by GameID to avoid leakage across rounds
    from the same game.
    """
    model_df = df[["GameID"] + feature_cols + [target_col]].dropna().copy()

    gss = GroupShuffleSplit(test_size=0.2, n_splits=1, random_state=42)
    train_idx, test_idx = next(gss.split(model_df, groups=model_df["GameID"]))

    train_df = model_df.iloc[train_idx].copy()
    test_df = model_df.iloc[test_idx].copy()

    X_train = train_df[feature_cols]
    y_train = train_df[target_col]

    X_test = test_df[feature_cols]
    y_test = test_df[target_col]

    return train_df, test_df, X_train, y_train, X_test, y_test


def build_preprocessor(feature_cols: list[str]) -> ColumnTransformer:
    """Create shared preprocessing pipeline."""
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, feature_cols),
        ]
    )

    return preprocessor


def build_models(preprocessor: ColumnTransformer) -> dict[str, Pipeline]:
    """Create candidate model pipelines."""
    models: dict[str, Pipeline] = {}

    models["Logistic Regression"] = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ])

    models["Random Forest"] = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            n_jobs=-1,
        )),
    ])

    models["XGBoost"] = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
        )),
    ])

    return models


def evaluate_model(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float]:
    """Evaluate one model on the test set."""
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    start = time.time()
    _ = model.predict_proba(X_test)
    inference_time = time.time() - start

    metrics = {
        "Accuracy": accuracy_score(y_test, preds),
        "Precision": precision_score(y_test, preds),
        "Recall": recall_score(y_test, preds),
        "F1": f1_score(y_test, preds),
        "ROC_AUC": roc_auc_score(y_test, probs),
        "InferenceTimeSec": inference_time,
    }

    return metrics


def train_and_compare_models(
    models: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[dict[str, Pipeline], pd.DataFrame]:
    """Train all candidate models and return evaluation table."""
    trained_models: dict[str, Pipeline] = {}
    results: list[dict[str, float | str]] = []

    for model_name, model in models.items():
        print(f"\ntraining {model_name}...")
        model.fit(X_train, y_train)

        trained_models[model_name] = model
        metrics = evaluate_model(model, X_test, y_test)
        metrics["Model"] = model_name
        results.append(metrics)

        print(f"{model_name} results:")
        for key, value in metrics.items():
            if key != "Model":
                print(f"  {key}: {value:.6f}")

    results_df = pd.DataFrame(results)
    results_df = results_df[
        ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "InferenceTimeSec"]
    ].sort_values("ROC_AUC", ascending=False)

    return trained_models, results_df


def choose_final_model(
    trained_models: dict[str, Pipeline],
    results_df: pd.DataFrame,
) -> tuple[str, Pipeline]:
    """
    Choose final model for streaming deployment.

    Thesis choice:
    - use LogReg for streaming because it is much faster and gives smoother,
      easier-to-interpret probability outputs
    - even if XGBoost scores slightly higher, deployment suitability matters
    """
    final_model_name = "Logistic Regression"
    final_model = trained_models[final_model_name]

    print("\nfinal model selected for deployment:", final_model_name)
    return final_model_name, final_model


def save_artifacts(
    project_root: Path,
    final_model: Pipeline,
    final_model_name: str,
    feature_cols: list[str],
    results_df: pd.DataFrame,
) -> None:
    """Save final model and metadata to artifacts folder."""
    artifact_dir = project_root / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)

    model_path = artifact_dir / "winprob_pipeline.joblib"
    feature_path = artifact_dir / "feature_cols.json"
    metadata_path = artifact_dir / "model_metadata.json"
    results_path = artifact_dir / "model_comparison.csv"

    joblib.dump(final_model, model_path)

    with open(feature_path, "w") as f:
        json.dump(feature_cols, f, indent=2)

    metadata = {
        "model_type": final_model_name,
        "artifact_type": "sklearn_pipeline",
        "target": "Target",
        "dataset": "data/gold/round_team_features.parquet",
        "features": feature_cols,
        "uses_scaling": True,
        "selection_reason": (
            "Selected for streaming deployment due to lower inference latency "
            "and smoother probability outputs, despite XGBoost potentially "
            "achieving slightly higher predictive performance."
        ),
    }

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    results_df.to_csv(results_path, index=False)

    print("\nartifacts saved:")
    print(f"  model: {model_path}")
    print(f"  features: {feature_path}")
    print(f"  metadata: {metadata_path}")
    print(f"  comparison table: {results_path}")


def main() -> None:
    project_root = get_project_root()

    print("loading gold dataset...")
    df = load_gold_dataset(project_root)

    print("choosing final feature set...")
    feature_cols = get_feature_columns(df)
    print("features used:", feature_cols)

    print("preparing group-aware train/test split...")
    train_df, test_df, X_train, y_train, X_test, y_test = prepare_train_test_split(
        df=df,
        feature_cols=feature_cols,
        target_col="Target",
    )

    print("train rows:", X_train.shape)
    print("test rows :", X_test.shape)
    print("train games:", train_df["GameID"].nunique())
    print("test games :", test_df["GameID"].nunique())

    print("building preprocessing pipeline...")
    preprocessor = build_preprocessor(feature_cols)

    print("building candidate models...")
    models = build_models(preprocessor)

    print("training and comparing models...")
    trained_models, results_df = train_and_compare_models(
        models=models,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
    )

    print("\nmodel comparison:")
    print(results_df)

    final_model_name, final_model = choose_final_model(
        trained_models=trained_models,
        results_df=results_df,
    )

    save_artifacts(
        project_root=project_root,
        final_model=final_model,
        final_model_name=final_model_name,
        feature_cols=feature_cols,
        results_df=results_df,
    )

    print("\ndone.")


if __name__ == "__main__":
    main()