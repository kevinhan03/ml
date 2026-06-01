from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier


TARGET_COLUMN = "isReturned"
DEFAULT_DATA_PATH = Path("data/raw/asos_return_prediction_interpretable.pkl")
DEFAULT_OUTPUT_DIR = Path("results/asos_step5")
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
    max_depth: int
    min_samples_leaf: int
    run_candidate_models: bool
    candidate_train_rows: int
    candidate_test_rows: int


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
        if column != TARGET_COLUMN and column not in DIRECT_RETURN_HISTORY_FEATURES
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
    train_scored: pd.DataFrame,
    test_scored: pd.DataFrame,
    base_features: list[str],
    random_state: int,
    candidate_train_rows: int,
    candidate_test_rows: int,
) -> pd.DataFrame:
    model_dir = output_dir / CANDIDATE_MODEL_DIR
    model_dir.mkdir(parents=True, exist_ok=True)
    train_sample = sample_for_candidate_models(
        train_scored,
        candidate_train_rows,
        random_state,
    )
    test_sample = sample_for_candidate_models(
        test_scored,
        candidate_test_rows,
        random_state,
    )
    feature_sets = {
        "baseline_without_risk_scores": base_features,
        "with_dt_risk_scores": base_features + RISK_SCORE_FEATURES,
    }
    rows = []
    for feature_set_name, features in feature_sets.items():
        for model_name, model in build_candidate_models(random_state).items():
            model.fit(train_sample[features], train_sample[TARGET_COLUMN])
            probabilities = model.predict_proba(test_sample[features])[:, 1]
            predictions = (probabilities >= 0.5).astype(int)
            artifact_name = f"{feature_set_name}__{model_name}.joblib"
            joblib.dump(
                {
                    "feature_set": feature_set_name,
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
                    "feature_set": feature_set_name,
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
    results = pd.DataFrame(rows)
    baseline = results[results["feature_set"] == "baseline_without_risk_scores"]
    baseline = baseline.set_index("model")[["roc_auc", "pr_auc", "f1"]]
    results["roc_auc_lift_vs_baseline"] = results.apply(
        lambda row: row["roc_auc"] - baseline.loc[row["model"], "roc_auc"],
        axis=1,
    )
    results["pr_auc_lift_vs_baseline"] = results.apply(
        lambda row: row["pr_auc"] - baseline.loc[row["model"], "pr_auc"],
        axis=1,
    )
    results["f1_lift_vs_baseline"] = results.apply(
        lambda row: row["f1"] - baseline.loc[row["model"], "f1"],
        axis=1,
    )
    results.to_csv(output_dir / "candidate_model_comparison.csv", index=False)
    return results


def run_step5(
    data_path: Path = DEFAULT_DATA_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    test_size: float = 0.2,
    random_state: int = 42,
    max_depth: int = 4,
    min_samples_leaf: int = 500,
    run_candidate_models: bool = True,
    candidate_train_rows: int = 200_000,
    candidate_test_rows: int = 100_000,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    df = load_asos_dataset(data_path)
    customer_features, product_features = split_feature_groups(df)

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[TARGET_COLUMN],
    )

    customer_tree = train_risk_tree(
        train_df,
        customer_features,
        TARGET_COLUMN,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
    )
    product_tree = train_risk_tree(
        train_df,
        product_features,
        TARGET_COLUMN,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
    )

    train_scored = add_risk_scores(
        train_df,
        customer_tree,
        product_tree,
        customer_features,
        product_features,
    )
    test_scored = add_risk_scores(
        test_df,
        customer_tree,
        product_tree,
        customer_features,
        product_features,
    )
    final_modeling_df = pd.concat(
        [
            train_scored.assign(split="train"),
            test_scored.assign(split="test"),
        ],
        axis=0,
    ).sort_index()

    config = Step5Config(
        data_path=str(data_path),
        output_dir=str(output_dir),
        test_size=test_size,
        random_state=random_state,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        run_candidate_models=run_candidate_models,
        candidate_train_rows=candidate_train_rows,
        candidate_test_rows=candidate_test_rows,
    )

    final_modeling_df.to_pickle(output_dir / "final_modeling_dataset.pkl.gz", compression="gzip")
    save_rules(output_dir, customer_tree, product_tree, customer_features, product_features)
    evaluation = save_evaluation_artifacts(
        output_dir,
        customer_tree,
        product_tree,
        customer_features,
        product_features,
        train_scored,
        test_scored,
    )
    base_features = final_base_features(df)
    candidate_results = None
    if run_candidate_models:
        candidate_results = evaluate_candidate_prediction_models(
            output_dir,
            train_scored,
            test_scored,
            base_features,
            random_state,
            candidate_train_rows,
            candidate_test_rows,
        )
    joblib.dump(
        {
            "config": asdict(config),
            "customer_tree": customer_tree,
            "product_tree": product_tree,
            "customer_features": customer_features,
            "product_features": product_features,
            "excluded_direct_return_history_features": sorted(
                DIRECT_RETURN_HISTORY_FEATURES
            ),
            "final_base_features": base_features,
            "final_features": base_features + RISK_SCORE_FEATURES,
            "target": TARGET_COLUMN,
        },
        output_dir / "risk_score_artifacts.joblib",
        compress=3,
    )

    summary = {
        "rows": len(df),
        "columns": len(df.columns),
        "target": TARGET_COLUMN,
        "positive_rate": float(df[TARGET_COLUMN].mean()),
        "train_rows": len(train_scored),
        "test_rows": len(test_scored),
        "customer_feature_count": len(customer_features),
        "product_feature_count": len(product_features),
        "excluded_direct_return_history_feature_count": len(
            DIRECT_RETURN_HISTORY_FEATURES
        ),
        "final_base_feature_count": len(base_features),
        "final_feature_count": len(base_features) + len(RISK_SCORE_FEATURES),
        "customer_risk_score_train_mean": float(train_scored["customer_risk_score"].mean()),
        "customer_risk_score_test_mean": float(test_scored["customer_risk_score"].mean()),
        "product_risk_score_train_mean": float(train_scored["product_risk_score"].mean()),
        "product_risk_score_test_mean": float(test_scored["product_risk_score"].mean()),
        "customer_risk_score_test_roc_auc": evaluation["customer_model"]["test_roc_auc"],
        "customer_risk_score_test_pr_auc": evaluation["customer_model"]["test_pr_auc"],
        "product_risk_score_test_roc_auc": evaluation["product_model"]["test_roc_auc"],
        "product_risk_score_test_pr_auc": evaluation["product_model"]["test_pr_auc"],
        "candidate_models_run": run_candidate_models,
    }
    if candidate_results is not None:
        summary.update(
            {
                "candidate_train_rows": int(candidate_results["train_rows"].iloc[0]),
                "candidate_test_rows": int(candidate_results["test_rows"].iloc[0]),
            }
        )
    pd.Series(summary).to_json(output_dir / "summary.json", indent=2)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run ASOS return prediction: DT risk scores, final features, "
            "and candidate model comparison."
        )
    )
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--min-samples-leaf", type=int, default=500)
    parser.add_argument(
        "--skip-candidate-models",
        action="store_true",
        help="Only train DT risk score models and skip the four final candidate models.",
    )
    parser.add_argument(
        "--candidate-train-rows",
        type=int,
        default=200_000,
        help="Rows sampled from train split for final candidate models. Use 0 for all rows.",
    )
    parser.add_argument(
        "--candidate-test-rows",
        type=int,
        default=100_000,
        help="Rows sampled from test split for final candidate model evaluation. Use 0 for all rows.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_step5(
        data_path=args.data_path,
        output_dir=args.output_dir,
        test_size=args.test_size,
        random_state=args.random_state,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        run_candidate_models=not args.skip_candidate_models,
        candidate_train_rows=args.candidate_train_rows,
        candidate_test_rows=args.candidate_test_rows,
    )
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
