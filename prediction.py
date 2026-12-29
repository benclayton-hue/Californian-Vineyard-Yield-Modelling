import pandas as pd
import torch

import config
from training_PCA import BUNDLE_OUT, DATA_FILE, RESULTS_DIR, predict_new_data

# Update this path to your 2024-2026 SEAS5 file (.parquet or .csv)
SEAS5_2024_2026_FILE = config.ROOT_DIR / "data" / "processed" / "seas5_2024_2026.parquet"
OUT_FILE = RESULTS_DIR / "predictions_2024_2026.csv"
CA_OUT_FILE = RESULTS_DIR / "california_total_predictions_2024_2026.csv"

# Set to your county harvested area column name (in hectares) if available in dataset.parquet
AREA_COL = None


def load_table(path):
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def main():
    # 1. Load saved bundle metadata for the exact required feature lists
    bundle = torch.load(BUNDLE_OUT, weights_only=False)
    climate_cols = bundle["climate_cols"]
    soil_cols = bundle["soil_cols"]

    # 2. Load new 2024-2026 SEAS5 data
    new_seas5 = load_table(SEAS5_2024_2026_FILE)

    # 3. Pull static county-level soil features from the historical dataset
    hist_df = pd.read_parquet(DATA_FILE)
    static_soil = hist_df[["county"] + soil_cols].drop_duplicates(subset=["county"])

    # Drop any soil columns if already present in new_seas5 to avoid _x/_y suffixes
    new_seas5 = new_seas5.drop(columns=[c for c in soil_cols if c in new_seas5.columns])
    pred_df = new_seas5.merge(static_soil, on="county", how="left")

    # 4. Sanity checks before inference
    missing_cols = [c for c in climate_cols + soil_cols if c not in pred_df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in 2024-2026 data: {missing_cols}")

    if pred_df[climate_cols + soil_cols].isna().any().any():
        bad_counties = pred_df.loc[pred_df[soil_cols].isna().any(axis=1), "county"].unique()
        raise ValueError(
            f"Found NaNs in feature columns. Check county name matching: {bad_counties}"
        )

    # 5. Generate county-level predictions + baseline/anomaly breakdown
    preds = predict_new_data(pred_df, bundle_path=BUNDLE_OUT)
    baseline = pred_df["county"].map(bundle["county_y_means"]).fillna(bundle["global_y_mean"]).values

    out = pred_df[["county", "year"]].copy()
    out["baseline_yield_t_per_ha"] = baseline
    out["predicted_anomaly_t_per_ha"] = preds - baseline
    out["predicted_yield_t_per_ha"] = preds

    out.to_csv(OUT_FILE, index=False)
    print(f"Saved {len(out)} county predictions ({out['year'].min()}-{out['year'].max()}) to:\n  {OUT_FILE}\n")
    print(out.head(10).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # 6. California-wide summary by year
    if AREA_COL and AREA_COL in hist_df.columns:
        county_area = hist_df.groupby("county")[AREA_COL].mean()
        out["area_ha"] = out["county"].map(county_area)
        out["pred_tonnes"] = out["predicted_yield_t_per_ha"] * out["area_ha"]
        out["base_tonnes"] = out["baseline_yield_t_per_ha"] * out["area_ha"]

        ca_summary = (
            out.groupby("year", as_index=False)
            .agg(
                counties=("county", "nunique"),
                total_area_ha=("area_ha", "sum"),
                baseline_total_tonnes=("base_tonnes", "sum"),
                predicted_total_tonnes=("pred_tonnes", "sum"),
            )
        )
        ca_summary["ca_weighted_yield_t_per_ha"] = (
            ca_summary["predicted_total_tonnes"] / ca_summary["total_area_ha"]
        )
        ca_summary["anomaly_total_tonnes"] = (
            ca_summary["predicted_total_tonnes"] - ca_summary["baseline_total_tonnes"]
        )
    else:
        ca_summary = (
            out.groupby("year", as_index=False)
            .agg(
                counties=("county", "nunique"),
                ca_mean_baseline_t_per_ha=("baseline_yield_t_per_ha", "mean"),
                ca_mean_predicted_t_per_ha=("predicted_yield_t_per_ha", "mean"),
                ca_mean_anomaly_t_per_ha=("predicted_anomaly_t_per_ha", "mean"),
            )
        )

    ca_summary.to_csv(CA_OUT_FILE, index=False)
    print("\n=== California Statewide Summary (2024-2026) ===")
    print(ca_summary.to_string(index=False, float_format=lambda x: f"{x:,.4f}"))
    print(f"\nSaved California summary to:\n  {CA_OUT_FILE}")


if __name__ == "__main__":
    main()