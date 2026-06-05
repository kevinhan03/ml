from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier


TARGET_COLUMN = "isReturned"
DEFAULT_DATA_PATH = Path("data/raw/asos_return_prediction_interpretable.pkl")
DEFAULT_OUTPUT_DIR = Path("results/asos_step5")
FINAL_MODEL_NAME = "xgboost"
HIGH_RISK_TOP_SHARE = 0.30
CUSTOMER_LEAKAGE_RISK_FEATURES = {
    "customerReturnRate",
    "returnsPerCustomer",
    "salesPerCustomer",
}
PRODUCT_LEAKAGE_RISK_FEATURES = {
    "productReturnRate",
    "returnsPerProduct",
    "salesPerProduct",
}
DIRECT_RETURN_HISTORY_FEATURES = CUSTOMER_LEAKAGE_RISK_FEATURES | PRODUCT_LEAKAGE_RISK_FEATURES
RISK_SCORE_FEATURES = ["customer_risk_score", "product_risk_score"]
CANDIDATE_MODEL_DIR = "models"


@dataclass(frozen=True)
class Step5Config:
    data_path: str
    output_dir: str
    test_size: float
    random_state: int
    run_candidate_models: bool
    candidate_train_rows: int
    candidate_test_rows: int
    final_model_name: str
    high_risk_top_share: float
    high_risk_threshold: float
    shap_max_rows: int


def load_asos_dataset(data_path: Path) -> pd.DataFrame:
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    if data_path.suffix == ".pkl":
        df = pd.read_pickle(data_path)
    elif data_path.suffix == ".csv":
        df = pd.read_csv(data_path)
    else:
        raise ValueError("Supported dataset formats: .pkl, .csv")

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found.")

    return df


def split_feature_groups(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    customer_features = [
        column
        for column in df.columns
        if column != TARGET_COLUMN
        and column not in CUSTOMER_LEAKAGE_RISK_FEATURES
        and (
            column
            in {
                "yearOfBirth",
                "isMale",
                "premier",
            }
            or column.startswith("customerId_level_return_code_")
        )
    ]
    product_features = [
        column
        for column in df.columns
        if column != TARGET_COLUMN
        and column not in PRODUCT_LEAKAGE_RISK_FEATURES
        and (
            column
            in {
                "avgGbpPrice",
                "avgDiscountValue",
            }
            or column.startswith("variantID_level_return_code_")
        )
    ]

    missing_features = (
        set(df.columns)
        - set(customer_features)
        - set(product_features)
        - {TARGET_COLUMN}
        - DIRECT_RETURN_HISTORY_FEATURES
    )
    if missing_features:
        raise ValueError(f"Unassigned feature columns found: {sorted(missing_features)}")

    return customer_features, product_features


def final_base_features(df: pd.DataFrame) -> list[str]:
    return [
        column
        for column in df.columns
        if column != TARGET_COLUMN
        and column not in DIRECT_RETURN_HISTORY_FEATURES
        and column not in RISK_SCORE_FEATURES
    ]


def train_risk_tree(
    train_df: pd.DataFrame,
    features: list[str],
    target: str,
    max_depth: int,
    min_samples_leaf: int,
    random_state: int,
) -> DecisionTreeClassifier:
    tree = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight="balanced",
        random_state=random_state,
    )
    tree.fit(train_df[features], train_df[target])
    return tree


def add_risk_scores(
    df: pd.DataFrame,
    customer_tree: DecisionTreeClassifier,
    product_tree: DecisionTreeClassifier,
    customer_features: list[str],
    product_features: list[str],
) -> pd.DataFrame:
    scored = df.copy()
    scored["customer_risk_score"] = customer_tree.predict_proba(scored[customer_features])[:, 1]
    scored["product_risk_score"] = product_tree.predict_proba(scored[product_features])[:, 1]
    return scored


def save_rules(
    output_dir: Path,
    customer_tree: DecisionTreeClassifier,
    product_tree: DecisionTreeClassifier,
    customer_features: list[str],
    product_features: list[str],
) -> None:
    (output_dir / "customer_decision_tree_rules.txt").write_text(
        export_text(customer_tree, feature_names=customer_features),
        encoding="utf-8",
    )
    (output_dir / "product_decision_tree_rules.txt").write_text(
        export_text(product_tree, feature_names=product_features),
        encoding="utf-8",
    )


def feature_importance_frame(
    tree: DecisionTreeClassifier,
    features: list[str],
) -> pd.DataFrame:
    return (
        pd.DataFrame(
            {
                "feature": features,
                "importance": tree.feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def risk_decile_summary(
    scored_df: pd.DataFrame,
    score_column: str,
    split_name: str,
) -> pd.DataFrame:
    decile_df = scored_df[[TARGET_COLUMN, score_column]].copy()
    decile_df["risk_decile"] = pd.qcut(
        decile_df[score_column].rank(method="first", ascending=False),
        10,
        labels=range(1, 11),
    )
    summary = (
        decile_df.groupby("risk_decile", observed=True)
        .agg(
            orders=(TARGET_COLUMN, "size"),
            actual_return_rate=(TARGET_COLUMN, "mean"),
            avg_risk_score=(score_column, "mean"),
        )
        .reset_index()
    )
    summary.insert(0, "split", split_name)
    return summary


def evaluate_risk_model(
    train_scored: pd.DataFrame,
    test_scored: pd.DataFrame,
    score_column: str,
) -> dict[str, float]:
    return {
        "train_roc_auc": float(
            roc_auc_score(train_scored[TARGET_COLUMN], train_scored[score_column])
        ),
        "test_roc_auc": float(
            roc_auc_score(test_scored[TARGET_COLUMN], test_scored[score_column])
        ),
        "train_pr_auc": float(
            average_precision_score(
                train_scored[TARGET_COLUMN],
                train_scored[score_column],
            )
        ),
        "test_pr_auc": float(
            average_precision_score(
                test_scored[TARGET_COLUMN],
                test_scored[score_column],
            )
        ),
    }


def train_test_decile_comparison(decile_summary: pd.DataFrame) -> pd.DataFrame:
    train = decile_summary[decile_summary["split"] == "train"].set_index("risk_decile")
    test = decile_summary[decile_summary["split"] == "test"].set_index("risk_decile")
    comparison = pd.DataFrame(
        {
            "risk_decile": train.index,
            "train_return_rate": train["actual_return_rate"].values,
            "test_return_rate": test["actual_return_rate"].values,
            "return_rate_gap": (
                test["actual_return_rate"] - train["actual_return_rate"]
            ).values,
            "train_avg_risk_score": train["avg_risk_score"].values,
            "test_avg_risk_score": test["avg_risk_score"].values,
            "avg_risk_score_gap": (
                test["avg_risk_score"] - train["avg_risk_score"]
            ).values,
        }
    )
    return comparison


def leakage_check(
    features: list[str],
    importance_df: pd.DataFrame,
    leakage_risk_features: set[str],
) -> dict[str, object]:
    present_features = sorted(set(features) & leakage_risk_features)
    present_importance = (
        importance_df[importance_df["feature"].isin(present_features)]
        .set_index("feature")["importance"]
        .to_dict()
    )
    return {
        "flagged_features_present": present_features,
        "flagged_feature_importance": {
            feature: float(importance)
            for feature, importance in present_importance.items()
        },
        "flagged_importance_sum": float(sum(present_importance.values())),
        "note": (
            "These features can be valid if computed only from data available before "
            "prediction time. If they were computed using the full dataset or future "
            "returns, they may cause target leakage."
        ),
    }


def save_evaluation_artifacts(
    output_dir: Path,
    customer_tree: DecisionTreeClassifier,
    product_tree: DecisionTreeClassifier,
    customer_features: list[str],
    product_features: list[str],
    train_scored: pd.DataFrame,
    test_scored: pd.DataFrame,
) -> dict[str, object]:
    customer_importance = feature_importance_frame(customer_tree, customer_features)
    product_importance = feature_importance_frame(product_tree, product_features)
    customer_importance.to_csv(output_dir / "customer_feature_importance.csv", index=False)
    product_importance.to_csv(output_dir / "product_feature_importance.csv", index=False)

    customer_deciles = pd.concat(
        [
            risk_decile_summary(train_scored, "customer_risk_score", "train"),
            risk_decile_summary(test_scored, "customer_risk_score", "test"),
        ],
        ignore_index=True,
    )
    product_deciles = pd.concat(
        [
            risk_decile_summary(train_scored, "product_risk_score", "train"),
            risk_decile_summary(test_scored, "product_risk_score", "test"),
        ],
        ignore_index=True,
    )
    customer_deciles.to_csv(
        output_dir / "customer_risk_decile_by_split.csv",
        index=False,
    )
    product_deciles.to_csv(
        output_dir / "product_risk_decile_by_split.csv",
        index=False,
    )
    customer_deciles[customer_deciles["split"] == "test"].drop(columns="split").to_csv(
        output_dir / "customer_risk_decile_summary.csv",
        index=False,
    )
    product_deciles[product_deciles["split"] == "test"].drop(columns="split").to_csv(
        output_dir / "product_risk_decile_summary.csv",
        index=False,
    )
    train_test_decile_comparison(customer_deciles).to_csv(
        output_dir / "customer_train_test_decile_comparison.csv",
        index=False,
    )
    train_test_decile_comparison(product_deciles).to_csv(
        output_dir / "product_train_test_decile_comparison.csv",
        index=False,
    )

    evaluation = {
        "customer_model": evaluate_risk_model(
            train_scored,
            test_scored,
            "customer_risk_score",
        ),
        "product_model": evaluate_risk_model(
            train_scored,
            test_scored,
            "product_risk_score",
        ),
        "leakage_check": {
            "customer_model": leakage_check(
                customer_features,
                customer_importance,
                CUSTOMER_LEAKAGE_RISK_FEATURES,
            ),
            "product_model": leakage_check(
                product_features,
                product_importance,
                PRODUCT_LEAKAGE_RISK_FEATURES,
            ),
        },
    }
    pd.Series(evaluation).to_json(output_dir / "risk_score_evaluation.json", indent=2)
    return evaluation


def sample_for_candidate_models(
    df: pd.DataFrame,
    max_rows: int,
    random_state: int,
) -> pd.DataFrame:
    if max_rows <= 0 or len(df) <= max_rows:
        return df
    sampled_df, _ = train_test_split(
        df,
        train_size=max_rows,
        random_state=random_state,
        stratify=df[TARGET_COLUMN],
    )
    return sampled_df


def build_candidate_models(random_state: int) -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "decision_tree": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    DecisionTreeClassifier(
                        max_depth=8,
                        min_samples_leaf=500,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "xgboost": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=250,
                        max_depth=4,
                        learning_rate=0.06,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        eval_metric="logloss",
                        random_state=random_state,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=200,
                        min_samples_leaf=3,
                        class_weight="balanced_subsample",
                        random_state=random_state,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
        "mlp": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    MLPClassifier(
                        hidden_layer_sizes=(64, 32),
                        max_iter=80,
                        early_stopping=True,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def evaluate_candidate_prediction_models(
    output_dir: Path,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
    random_state: int,
    candidate_train_rows: int,
    candidate_test_rows: int,
) -> pd.DataFrame:
    model_dir = output_dir / CANDIDATE_MODEL_DIR
    model_dir.mkdir(parents=True, exist_ok=True)
    train_sample = sample_for_candidate_models(
        train_df,
        candidate_train_rows,
        random_state,
    )
    test_sample = sample_for_candidate_models(
        test_df,
        candidate_test_rows,
        random_state,
    )
    rows = []
    for model_name, model in build_candidate_models(random_state).items():
        model.fit(train_sample[features], train_sample[TARGET_COLUMN])
        probabilities = model.predict_proba(test_sample[features])[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            test_sample[TARGET_COLUMN],
            predictions,
            labels=[0, 1],
        ).ravel()
        artifact_name = f"original_features__{model_name}.joblib"
        joblib.dump(
            {
                "feature_set": "original_features",
                "model_name": model_name,
                "features": features,
                "target": TARGET_COLUMN,
                "train_rows": len(train_sample),
                "test_rows": len(test_sample),
                "pipeline": model,
            },
            model_dir / artifact_name,
            compress=3,
        )
        rows.append(
            {
                "feature_set": "original_features",
                "model": model_name,
                "artifact_path": str(model_dir / artifact_name),
                "train_rows": len(train_sample),
                "test_rows": len(test_sample),
                "feature_count": len(features),
                "roc_auc": float(
                    roc_auc_score(test_sample[TARGET_COLUMN], probabilities)
                ),
                "pr_auc": float(
                    average_precision_score(
                        test_sample[TARGET_COLUMN],
                        probabilities,
                    )
                ),
                "accuracy": float(
                    accuracy_score(test_sample[TARGET_COLUMN], predictions)
                ),
                "true_negative": int(tn),
                "false_positive": int(fp),
                "false_negative": int(fn),
                "true_positive": int(tp),
                "precision": float(
                    precision_score(
                        test_sample[TARGET_COLUMN],
                        predictions,
                        zero_division=0,
                    )
                ),
                "recall": float(
                    recall_score(
                        test_sample[TARGET_COLUMN],
                        predictions,
                        zero_division=0,
                    )
                ),
                "f1": float(
                    f1_score(
                        test_sample[TARGET_COLUMN],
                        predictions,
                        zero_division=0,
                    )
                ),
            }
        )
        pd.DataFrame(rows).to_csv(
            output_dir / "model_comparison.csv",
            index=False,
        )
    results = pd.DataFrame(rows).sort_values(
        ["roc_auc", "pr_auc"],
        ascending=False,
    )
    results.to_csv(output_dir / "model_comparison.csv", index=False)
    results[
        [
            "model",
            "true_negative",
            "false_positive",
            "false_negative",
            "true_positive",
        ]
    ].to_csv(output_dir / "confusion_matrices.csv", index=False)
    return results


def positive_class_shap_values(shap_values: object) -> np.ndarray:
    if isinstance(shap_values, list):
        return np.asarray(shap_values[1])
    values = np.asarray(shap_values)
    if values.ndim == 3:
        return values[:, :, 1]
    return values


def save_final_model_predictions_and_shap(
    output_dir: Path,
    candidate_results: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
    customer_features: list[str],
    product_features: list[str],
    high_risk_threshold: float,
    shap_max_rows: int,
    random_state: int,
    final_model_name: str = FINAL_MODEL_NAME,
    high_risk_top_share: float = HIGH_RISK_TOP_SHARE,
) -> dict[str, object]:
    import shap

    final_model_rows = candidate_results[
        candidate_results["model"].astype(str) == final_model_name
    ]
    if final_model_rows.empty:
        available_models = sorted(candidate_results["model"].astype(str).unique())
        raise ValueError(
            f"Final model '{final_model_name}' not found. "
            f"Available models: {available_models}"
        )

    final_result = final_model_rows.iloc[0]
    selected_model_name = str(final_result["model"])
    artifact = joblib.load(final_result["artifact_path"])
    pipeline: Pipeline = artifact["pipeline"]

    test_eval = sample_for_candidate_models(
        test_df,
        int(final_result["test_rows"]),
        random_state,
    ).copy()
    probabilities = pipeline.predict_proba(test_eval[features])[:, 1]
    test_eval["final_return_probability"] = probabilities
    if not 0 < high_risk_top_share < 1:
        raise ValueError("high_risk_top_share must be greater than 0 and less than 1.")

    high_risk_count = int(np.ceil(len(test_eval) * high_risk_top_share))
    high_risk_index = test_eval["final_return_probability"].nlargest(
        high_risk_count,
    ).index
    high_risk_cutoff = float(
        test_eval.loc[high_risk_index, "final_return_probability"].min()
    )
    test_eval["risk_group"] = "low_risk"
    test_eval.loc[high_risk_index, "risk_group"] = "high_risk"

    prediction_columns = [
        TARGET_COLUMN,
        "final_return_probability",
        "risk_group",
    ]
    test_eval[prediction_columns + features].to_csv(
        output_dir / "final_model_test_predictions.csv",
        index=True,
        index_label="row_id",
    )
    model_probability_column = f"{selected_model_name}_return_probability"
    test_eval[
        [
            TARGET_COLUMN,
            "final_return_probability",
            "risk_group",
        ]
    ].rename(
        columns={"final_return_probability": model_probability_column}
    ).to_csv(
        output_dir / f"{selected_model_name}_test_predictions.csv",
        index=True,
        index_label="row_id",
    )

    high_risk_df = test_eval[test_eval["risk_group"] == "high_risk"].copy()
    if shap_max_rows > 0 and len(high_risk_df) > shap_max_rows:
        high_risk_df = high_risk_df.sample(
            n=shap_max_rows,
            random_state=random_state,
        ).sort_index()

    if high_risk_df.empty:
        shap_summary = pd.DataFrame(
            columns=[
                "row_id",
                TARGET_COLUMN,
                "final_return_probability",
                "customer_positive_shap",
                "product_positive_shap",
                "total_positive_shap",
            ]
        )
        shap_summary.to_csv(output_dir / "high_risk_shap_summary.csv", index=False)
        return {
            "final_model": selected_model_name,
            "high_risk_top_share": high_risk_top_share,
            "high_risk_probability_cutoff": high_risk_cutoff,
            "high_risk_rows": 0,
            "shap_rows": 0,
        }

    preprocessing_steps = pipeline.steps[:-1]
    estimator = pipeline.steps[-1][1]
    if preprocessing_steps:
        transformed_features = Pipeline(preprocessing_steps).transform(
            high_risk_df[features]
        )
    else:
        transformed_features = high_risk_df[features].to_numpy()

    if selected_model_name == "xgboost":
        import xgboost as xgb

        dmatrix = xgb.DMatrix(transformed_features)
        shap_values = estimator.get_booster().predict(
            dmatrix,
            pred_contribs=True,
        )[:, :-1]
    else:
        explainer = shap.TreeExplainer(estimator)
        shap_values = positive_class_shap_values(
            explainer.shap_values(transformed_features)
        )
    positive_shap = np.maximum(shap_values, 0)

    customer_idx = [features.index(feature) for feature in customer_features]
    product_idx = [features.index(feature) for feature in product_features]

    shap_summary = pd.DataFrame(
        {
            "row_id": high_risk_df.index,
            TARGET_COLUMN: high_risk_df[TARGET_COLUMN].to_numpy(),
            "final_return_probability": high_risk_df[
                "final_return_probability"
            ].to_numpy(),
            "customer_positive_shap": positive_shap[:, customer_idx].sum(axis=1),
            "product_positive_shap": positive_shap[:, product_idx].sum(axis=1),
            "total_positive_shap": positive_shap.sum(axis=1),
        }
    )
    shap_summary.to_csv(output_dir / "high_risk_shap_summary.csv", index=False)

    shap_feature_values = pd.DataFrame(
        positive_shap,
        columns=[f"positive_shap__{feature}" for feature in features],
        index=high_risk_df.index,
    )
    shap_feature_values.index.name = "row_id"
    shap_feature_values.to_csv(output_dir / "high_risk_positive_shap_values.csv")

    return {
        "final_model": selected_model_name,
        "high_risk_top_share": high_risk_top_share,
        "high_risk_probability_cutoff": high_risk_cutoff,
        "high_risk_rows": int((test_eval["risk_group"] == "high_risk").sum()),
        "shap_rows": len(shap_summary),
        "shap_max_rows": shap_max_rows,
    }


def run_step5(
    data_path: Path = DEFAULT_DATA_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    test_size: float = 0.2,
    random_state: int = 42,
    run_candidate_models: bool = True,
    candidate_train_rows: int = 200_000,
    candidate_test_rows: int = 100_000,
    final_model_name: str = FINAL_MODEL_NAME,
    high_risk_top_share: float = HIGH_RISK_TOP_SHARE,
    high_risk_threshold: float = 0.5,
    shap_max_rows: int = 5_000,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    df = load_asos_dataset(data_path)
    features = final_base_features(df)
    customer_features, product_features = split_feature_groups(df)

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[TARGET_COLUMN],
    )

    modeling_df = pd.concat(
        [
            train_df.assign(split="train"),
            test_df.assign(split="test"),
        ],
        axis=0,
    ).sort_index()

    config = Step5Config(
        data_path=str(data_path),
        output_dir=str(output_dir),
        test_size=test_size,
        random_state=random_state,
        run_candidate_models=run_candidate_models,
        candidate_train_rows=candidate_train_rows,
        candidate_test_rows=candidate_test_rows,
        final_model_name=final_model_name,
        high_risk_top_share=high_risk_top_share,
        high_risk_threshold=high_risk_threshold,
        shap_max_rows=shap_max_rows,
    )

    modeling_df.to_pickle(
        output_dir / "original_modeling_dataset.pkl.gz",
        compression="gzip",
    )
    candidate_results = None
    shap_summary = None
    if run_candidate_models:
        candidate_results = evaluate_candidate_prediction_models(
            output_dir,
            train_df,
            test_df,
            features,
            random_state,
            candidate_train_rows,
            candidate_test_rows,
        )
        shap_summary = save_final_model_predictions_and_shap(
            output_dir,
            candidate_results,
            test_df,
            features,
            customer_features,
            product_features,
            high_risk_threshold,
            shap_max_rows,
            random_state,
            final_model_name,
            high_risk_top_share,
        )
    joblib.dump(
        {
            "config": asdict(config),
            "feature_set": "original_features",
            "features": features,
            "target": TARGET_COLUMN,
        },
        output_dir / "model_comparison_artifacts.joblib",
        compress=3,
    )

    summary = {
        "rows": len(df),
        "columns": len(df.columns),
        "target": TARGET_COLUMN,
        "positive_rate": float(df[TARGET_COLUMN].mean()),
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "feature_set": "original_features",
        "feature_count": len(features),
        "models": list(build_candidate_models(random_state).keys()),
        "candidate_models_run": run_candidate_models,
        "selected_final_model": final_model_name,
        "high_risk_definition": f"top_{high_risk_top_share:.0%}_by_predicted_return_probability",
    }
    if candidate_results is not None:
        summary.update(
            {
                "candidate_train_rows": int(candidate_results["train_rows"].iloc[0]),
                "candidate_test_rows": int(candidate_results["test_rows"].iloc[0]),
                "best_model_by_roc_auc": str(candidate_results.iloc[0]["model"]),
                "best_roc_auc": float(candidate_results.iloc[0]["roc_auc"]),
            }
        )
    if shap_summary is not None:
        summary.update(shap_summary)
    pd.Series(summary).to_json(output_dir / "summary.json", indent=2)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run ASOS return prediction model comparison on original features."
        )
    )
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--skip-candidate-models",
        action="store_true",
        help="Only create the train/test modeling dataset and skip model comparison.",
    )
    parser.add_argument(
        "--candidate-train-rows",
        type=int,
        default=200_000,
        help="Rows sampled from train split for model comparison. Use 0 for all rows.",
    )
    parser.add_argument(
        "--candidate-test-rows",
        type=int,
        default=100_000,
        help="Rows sampled from test split for model evaluation. Use 0 for all rows.",
    )
    parser.add_argument(
        "--final-model",
        type=str,
        default=FINAL_MODEL_NAME,
        help="Model used for final row-level predictions and SHAP summaries.",
    )
    parser.add_argument(
        "--high-risk-threshold",
        type=float,
        default=0.5,
        help="Legacy probability threshold kept for reference in the summary.",
    )
    parser.add_argument(
        "--high-risk-top-share",
        type=float,
        default=HIGH_RISK_TOP_SHARE,
        help="Share of rows with the highest predicted return probability flagged as high risk.",
    )
    parser.add_argument(
        "--shap-max-rows",
        type=int,
        default=5_000,
        help="Maximum high-risk rows used for SHAP. Use 0 for all high-risk rows.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_step5(
        data_path=args.data_path,
        output_dir=args.output_dir,
        test_size=args.test_size,
        random_state=args.random_state,
        run_candidate_models=not args.skip_candidate_models,
        candidate_train_rows=args.candidate_train_rows,
        candidate_test_rows=args.candidate_test_rows,
        final_model_name=args.final_model,
        high_risk_top_share=args.high_risk_top_share,
        high_risk_threshold=args.high_risk_threshold,
        shap_max_rows=args.shap_max_rows,
    )
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
