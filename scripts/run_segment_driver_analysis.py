from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_RESULT_DIR = Path("results/asos_step5_top40")
SHAP_PREFIX = "positive_shap__"
SEGMENT_ORDER = {
    "\uace0\uac1d\uc704\ud5d8": 0,
    "\uc0c1\ud488\uc704\ud5d8": 1,
    "\ubcf5\ud569\uc704\ud5d8": 2,
}


def feature_group(feature_name: str) -> str:
    """Return the business feature group for a raw feature name."""
    if feature_name in {"yearOfBirth", "isMale", "premier"}:
        return "customer"
    if feature_name.startswith("customerId_level_return_code_"):
        return "customer"
    if feature_name in {"avgGbpPrice", "avgDiscountValue"}:
        return "product"
    if feature_name.startswith("variantID_level_return_code_"):
        return "product"
    raise ValueError(f"Unknown feature group for: {feature_name}")


def load_inputs(result_dir: Path) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    """Merge three-way rule segments with the 29 feature-level positive SHAP values."""
    segment_path = result_dir / "high_risk_rule_segmented_rows_3way.csv"
    shap_path = result_dir / "high_risk_positive_shap_values.csv"

    segment_df = pd.read_csv(segment_path)
    shap_df = pd.read_csv(shap_path)
    shap_cols = [col for col in shap_df.columns if col.startswith(SHAP_PREFIX)]
    if len(shap_cols) != 29:
        raise ValueError(f"Expected 29 SHAP feature columns, found {len(shap_cols)}.")

    merged = segment_df.merge(shap_df, on="row_id", how="inner", validate="one_to_one")
    if len(merged) != len(segment_df):
        raise ValueError(
            f"Merged rows ({len(merged)}) do not match segment rows ({len(segment_df)})."
        )

    feature_meta = pd.DataFrame(
        {
            "shap_column": shap_cols,
            "feature": [col.removeprefix(SHAP_PREFIX) for col in shap_cols],
        }
    )
    feature_meta["feature_group"] = feature_meta["feature"].map(feature_group)
    return merged, shap_cols, feature_meta


def feature_driver_summary(
    merged: pd.DataFrame,
    shap_cols: list[str],
    feature_meta: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate segment-wise feature SHAP means and high-risk overall lift."""
    overall_mean = merged[shap_cols].mean()
    rows = []

    for segment, segment_df in merged.groupby("segment", sort=False):
        segment_means = segment_df[shap_cols].mean()
        segment_medians = segment_df[shap_cols].median()
        segment_nonzero = (segment_df[shap_cols] > 0).mean()
        total_mean_sum = float(segment_means.sum())

        for shap_col in shap_cols:
            mean_value = float(segment_means[shap_col])
            overall_value = float(overall_mean[shap_col])
            rows.append(
                {
                    "segment": segment,
                    "shap_column": shap_col,
                    "mean_positive_shap": mean_value,
                    "median_positive_shap": float(segment_medians[shap_col]),
                    "nonzero_ratio": float(segment_nonzero[shap_col]),
                    "overall_high_risk_mean": overall_value,
                    "diff_vs_overall": mean_value - overall_value,
                    "lift_vs_overall": (
                        mean_value / overall_value if overall_value > 0 else np.nan
                    ),
                    "share_within_segment_mean_shap": (
                        mean_value / total_mean_sum if total_mean_sum > 0 else np.nan
                    ),
                    "segment_row_count": len(segment_df),
                }
            )

    summary = pd.DataFrame(rows).merge(feature_meta, on="shap_column", how="left")
    summary["rank_by_mean_shap"] = summary.groupby("segment")[
        "mean_positive_shap"
    ].rank(method="first", ascending=False)
    summary["rank_by_lift"] = summary.groupby("segment")["lift_vs_overall"].rank(
        method="first",
        ascending=False,
    )
    summary["segment_order"] = summary["segment"].map(SEGMENT_ORDER)
    ordered_cols = [
        "segment",
        "feature_group",
        "feature",
        "shap_column",
        "mean_positive_shap",
        "median_positive_shap",
        "nonzero_ratio",
        "overall_high_risk_mean",
        "diff_vs_overall",
        "lift_vs_overall",
        "share_within_segment_mean_shap",
        "rank_by_mean_shap",
        "rank_by_lift",
        "segment_row_count",
    ]
    return (
        summary.sort_values(
            ["segment_order", "rank_by_mean_shap"],
            ascending=[True, True],
        )[ordered_cols]
        .reset_index(drop=True)
    )


def group_driver_summary(merged: pd.DataFrame) -> pd.DataFrame:
    """Summarize customer/product contribution by segment."""
    total_rows = len(merged)
    summary = (
        merged.groupby("segment")
        .agg(
            row_count=("row_id", "size"),
            avg_customer_shap=("customer_shap", "mean"),
            avg_product_shap=("product_shap", "mean"),
            avg_total_positive_shap=("total_positive_shap", "mean"),
            avg_final_return_probability=("final_return_probability", "mean"),
            actual_return_rate=("isReturned", "mean"),
        )
        .reset_index()
    )
    summary["ratio"] = summary["row_count"] / total_rows
    summary["customer_shap_share"] = (
        summary["avg_customer_shap"] / summary["avg_total_positive_shap"]
    )
    summary["product_shap_share"] = (
        summary["avg_product_shap"] / summary["avg_total_positive_shap"]
    )
    summary["segment_order"] = summary["segment"].map(SEGMENT_ORDER)
    ordered_cols = [
        "segment",
        "row_count",
        "ratio",
        "avg_customer_shap",
        "avg_product_shap",
        "avg_total_positive_shap",
        "customer_shap_share",
        "product_shap_share",
        "avg_final_return_probability",
        "actual_return_rate",
    ]
    return summary.sort_values("segment_order")[ordered_cols].reset_index(drop=True)


def subtype_rows(
    merged: pd.DataFrame,
    shap_cols: list[str],
    feature_meta: pd.DataFrame,
) -> pd.DataFrame:
    """Assign each row a top-driver subtype based on its largest positive SHAP feature."""
    shap_values = merged[shap_cols]
    top_cols = shap_values.idxmax(axis=1)
    top_values = shap_values.max(axis=1)

    meta = feature_meta.set_index("shap_column")
    subtypes = merged[
        [
            "row_id",
            "segment",
            "customer_shap",
            "product_shap",
            "total_positive_shap",
            "balance_ratio",
            "dominant_side",
            "final_return_probability",
            "isReturned",
        ]
    ].copy()
    subtypes["top_driver_shap_column"] = top_cols.to_numpy()
    subtypes["top_driver_feature"] = [meta.loc[col, "feature"] for col in top_cols]
    subtypes["top_driver_group"] = [
        meta.loc[col, "feature_group"] for col in top_cols
    ]
    subtypes["top_driver_positive_shap"] = top_values.to_numpy()
    return subtypes


def subtype_summary(subtype_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize top-driver subtypes within each segment."""
    total_by_segment = subtype_df.groupby("segment")["row_id"].size()
    summary = (
        subtype_df.groupby(["segment", "top_driver_group", "top_driver_feature"])
        .agg(
            row_count=("row_id", "size"),
            avg_top_driver_positive_shap=("top_driver_positive_shap", "mean"),
            avg_final_return_probability=("final_return_probability", "mean"),
            actual_return_rate=("isReturned", "mean"),
        )
        .reset_index()
    )
    summary["ratio_within_segment"] = summary.apply(
        lambda row: row["row_count"] / total_by_segment.loc[row["segment"]],
        axis=1,
    )
    summary["segment_order"] = summary["segment"].map(SEGMENT_ORDER)
    summary["rank_within_segment"] = summary.groupby("segment")["row_count"].rank(
        method="first",
        ascending=False,
    )
    ordered_cols = [
        "segment",
        "top_driver_group",
        "top_driver_feature",
        "row_count",
        "ratio_within_segment",
        "avg_top_driver_positive_shap",
        "avg_final_return_probability",
        "actual_return_rate",
        "rank_within_segment",
    ]
    return (
        summary.sort_values(
            ["segment_order", "rank_within_segment"],
            ascending=[True, True],
        )[ordered_cols]
        .reset_index(drop=True)
    )


def run_driver_analysis(result_dir: Path, top_n: int) -> None:
    merged, shap_cols, feature_meta = load_inputs(result_dir)

    feature_summary = feature_driver_summary(merged, shap_cols, feature_meta)
    top_drivers = feature_summary[feature_summary["rank_by_mean_shap"] <= top_n]
    group_summary = group_driver_summary(merged)
    row_subtypes = subtype_rows(merged, shap_cols, feature_meta)
    subtype_stats = subtype_summary(row_subtypes)
    top_subtypes = subtype_stats[subtype_stats["rank_within_segment"] <= top_n]

    feature_summary.to_csv(
        result_dir / "high_risk_segment_feature_driver_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    top_drivers.to_csv(
        result_dir / "high_risk_segment_top_drivers.csv",
        index=False,
        encoding="utf-8-sig",
    )
    group_summary.to_csv(
        result_dir / "high_risk_segment_group_driver_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    row_subtypes.to_csv(
        result_dir / "high_risk_segment_driver_subtype_rows.csv",
        index=False,
        encoding="utf-8-sig",
    )
    subtype_stats.to_csv(
        result_dir / "high_risk_segment_driver_subtype_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    top_subtypes.to_csv(
        result_dir / "high_risk_segment_top_driver_subtypes.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(f"input_rows: {len(merged)}")
    print(f"segments: {', '.join(group_summary['segment'].astype(str))}")
    print("\nGroup driver summary:")
    print(group_summary.to_string(index=False))
    print(f"\nTop {top_n} feature drivers by segment:")
    print(
        top_drivers[
            [
                "segment",
                "feature_group",
                "feature",
                "mean_positive_shap",
                "lift_vs_overall",
                "rank_by_mean_shap",
            ]
        ].to_string(index=False)
    )
    print(f"\nTop {top_n} row-level driver subtypes by segment:")
    print(
        top_subtypes[
            [
                "segment",
                "top_driver_group",
                "top_driver_feature",
                "row_count",
                "ratio_within_segment",
                "actual_return_rate",
            ]
        ].to_string(index=False)
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run segment-wise SHAP driver profiling without reclustering."
    )
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    parser.add_argument("--top-n", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_driver_analysis(args.result_dir, args.top_n)


if __name__ == "__main__":
    main()
