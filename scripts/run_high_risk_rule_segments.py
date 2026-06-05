from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_RESULT_DIR = Path("results/asos_step5_top40")
BALANCE_RATIO_CUTOFF = 0.7
LABELS = {
    "customer_risk": "\uace0\uac1d\uc704\ud5d8",
    "product_risk": "\uc0c1\ud488\uc704\ud5d8",
    "mixed_risk": "\ubcf5\ud569\uc704\ud5d8",
    "mixed_ambiguous": "\ubcf5\ud569\uc560\ub9e4",
}


def load_rule_inputs(result_dir: Path) -> pd.DataFrame:
    """Merge customer/product SHAP features with row-level prediction outcomes."""
    shap_df = pd.read_csv(result_dir / "high_risk_customer_product_shap.csv")
    prediction_df = pd.read_csv(result_dir / "xgboost_test_predictions.csv")

    required_shap_cols = {
        "row_id",
        "customer_shap",
        "product_shap",
        "total_positive_shap",
        "dominant_side",
    }
    required_prediction_cols = {
        "row_id",
        "isReturned",
        "xgboost_return_probability",
        "risk_group",
    }
    missing_shap = sorted(required_shap_cols - set(shap_df.columns))
    missing_prediction = sorted(required_prediction_cols - set(prediction_df.columns))
    if missing_shap:
        raise ValueError(f"Missing SHAP columns: {missing_shap}")
    if missing_prediction:
        raise ValueError(f"Missing prediction columns: {missing_prediction}")

    high_risk_predictions = prediction_df[
        prediction_df["risk_group"] == "high_risk"
    ][["row_id", "isReturned", "xgboost_return_probability"]].rename(
        columns={"xgboost_return_probability": "final_return_probability"}
    )

    merged = shap_df.merge(
        high_risk_predictions,
        on="row_id",
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(shap_df):
        raise ValueError(
            f"Merged rows ({len(merged)}) do not match SHAP rows ({len(shap_df)})."
        )
    return merged


def assign_segments(df: pd.DataFrame, balance_ratio_cutoff: float) -> pd.DataFrame:
    """Assign four interpretable rule-based segments.

    Rules:
    - Low total_positive_shap: mixed ambiguous
    - High total_positive_shap and balanced customer/product SHAP: mixed risk
    - High total_positive_shap and customer dominant: customer risk
    - High total_positive_shap and product dominant: product risk
    """
    segmented = df.copy()
    segmented["total_shap_median"] = segmented["total_positive_shap"].median()
    denominator = segmented[["customer_shap", "product_shap"]].max(axis=1)
    numerator = segmented[["customer_shap", "product_shap"]].min(axis=1)
    segmented["balance_ratio"] = np.where(denominator > 0, numerator / denominator, 0)
    segmented["segment"] = LABELS["mixed_ambiguous"]

    strong_mask = segmented["total_positive_shap"] >= segmented["total_shap_median"]
    mixed_mask = strong_mask & (segmented["balance_ratio"] >= balance_ratio_cutoff)
    customer_mask = (
        strong_mask
        & ~mixed_mask
        & (segmented["customer_shap"] > segmented["product_shap"])
    )
    product_mask = strong_mask & ~mixed_mask & ~customer_mask

    segmented.loc[mixed_mask, "segment"] = LABELS["mixed_risk"]
    segmented.loc[customer_mask, "segment"] = LABELS["customer_risk"]
    segmented.loc[product_mask, "segment"] = LABELS["product_risk"]
    return segmented


def summarize_segments(df: pd.DataFrame) -> pd.DataFrame:
    """Create segment-level summary statistics."""
    total_rows = len(df)
    summary = (
        df.groupby("segment")
        .agg(
            row_count=("row_id", "size"),
            avg_customer_shap=("customer_shap", "mean"),
            avg_product_shap=("product_shap", "mean"),
            avg_total_positive_shap=("total_positive_shap", "mean"),
            avg_balance_ratio=("balance_ratio", "mean"),
            avg_final_return_probability=("final_return_probability", "mean"),
            actual_return_rate=("isReturned", "mean"),
            customer_dominant_ratio=(
                "dominant_side",
                lambda values: (values == "customer").mean(),
            ),
            product_dominant_ratio=(
                "dominant_side",
                lambda values: (values == "product").mean(),
            ),
        )
        .reset_index()
    )
    summary["ratio"] = summary["row_count"] / total_rows
    order = {
        LABELS["customer_risk"]: 0,
        LABELS["product_risk"]: 1,
        LABELS["mixed_risk"]: 2,
        LABELS["mixed_ambiguous"]: 3,
    }
    summary["segment_order"] = summary["segment"].map(order)
    ordered_cols = [
        "segment",
        "row_count",
        "ratio",
        "avg_customer_shap",
        "avg_product_shap",
        "avg_total_positive_shap",
        "avg_balance_ratio",
        "avg_final_return_probability",
        "actual_return_rate",
        "customer_dominant_ratio",
        "product_dominant_ratio",
    ]
    return (
        summary.sort_values("segment_order")[ordered_cols]
        .reset_index(drop=True)
    )


def interpretation_lines(summary: pd.DataFrame) -> list[str]:
    """Generate concise interpretation lines for reporting."""
    lines = []
    for row in summary.itertuples(index=False):
        lines.append(
            f"{row.segment}: rows={row.row_count}, ratio={row.ratio:.2%}, "
            f"avg_customer_shap={row.avg_customer_shap:.4f}, "
            f"avg_product_shap={row.avg_product_shap:.4f}, "
            f"avg_probability={row.avg_final_return_probability:.4f}, "
            f"actual_return_rate={row.actual_return_rate:.4f}"
        )
    return lines


def run_rule_segments(result_dir: Path, balance_ratio_cutoff: float) -> None:
    merged = load_rule_inputs(result_dir)
    segmented = assign_segments(merged, balance_ratio_cutoff)
    summary = summarize_segments(segmented)

    row_output = result_dir / "high_risk_rule_segmented_rows.csv"
    summary_output = result_dir / "high_risk_rule_segment_summary.csv"
    segmented[
        [
            "row_id",
            "customer_shap",
            "product_shap",
            "total_positive_shap",
            "balance_ratio",
            "dominant_side",
            "final_return_probability",
            "isReturned",
            "segment",
        ]
    ].to_csv(row_output, index=False, encoding="utf-8-sig")
    summary.to_csv(summary_output, index=False, encoding="utf-8-sig")

    print(f"input_rows: {len(segmented)}")
    print(f"total_shap_median: {segmented['total_shap_median'].iloc[0]}")
    print(f"balance_ratio_cutoff: {balance_ratio_cutoff}")
    print("\nSegment summary:")
    print(summary.to_string(index=False))
    print("\nSegment interpretation:")
    for line in interpretation_lines(summary):
        print(f"- {line}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create rule-based high-risk segments from customer/product SHAP."
    )
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    parser.add_argument(
        "--balance-ratio-cutoff",
        type=float,
        default=BALANCE_RATIO_CUTOFF,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_rule_segments(args.result_dir, args.balance_ratio_cutoff)


if __name__ == "__main__":
    main()
