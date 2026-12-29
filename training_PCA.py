import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

import config

# Paths
DATA_FILE = config.ROOT_DIR / "data" / "processed" / "dataset.parquet"
RESULTS_DIR = config.ROOT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PRED_OUT = RESULTS_DIR / "loyo_pca_mlp_predictions.csv"
BUNDLE_OUT = RESULTS_DIR / "final_pca_mlp_bundle.pt"

SEED = 42
MLP_SEEDS = [42, 7, 13, 21, 99, 123, 256, 512, 777, 1024]

# Candidate (climate_PCs, soil_PCs) configurations to benchmark in 14-fold LOYO-CV
PCA_CONFIGS = [
    (4, 2),
    (6, 2),
    (8, 2),
    (6, 0),  # Climate PCs only (ablation test for soil)
]


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split all 54 covariates into SEAS5 climate columns (36) and static USDA soil columns (18)."""
    exclude = {"county", "year", "yield_t_per_ha"}
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    soil_cols = sorted([c for c in numeric_cols if c.startswith("soil_")])
    climate_cols = sorted([c for c in numeric_cols if c not in exclude and not c.startswith("soil_")])
    return climate_cols, soil_cols


class SmallYieldMLP(nn.Module):
    def __init__(self, in_features: int, hidden_size: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit_mlp_single(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int,
    hidden_size: int = 16,
    weight_decay: float = 5e-2,
    epochs: int = 200,
    lr: float = 1e-3,
) -> tuple[SmallYieldMLP, StandardScaler]:
    set_seed(seed)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_train, dtype=torch.float32)

    model = SmallYieldMLP(X_tr.shape[1], hidden_size=hidden_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = loss_fn(model(X_tr_t), y_tr_t)
        loss.backward()
        optimizer.step()

    model.eval()
    return model, scaler


def predict_mlp_single(model: SmallYieldMLP, scaler: StandardScaler, X_test: np.ndarray) -> np.ndarray:
    X_te_t = torch.tensor(scaler.transform(X_test), dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        return model(X_te_t).numpy()


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, base_pred: np.ndarray) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    anom_r2 = float(r2_score(y_true - base_pred, y_pred - base_pred))
    return {"RMSE": rmse, "R2": r2, "Anomaly_R2": anom_r2}


def run_loyo_pca_cv(
    df: pd.DataFrame,
    climate_cols: list[str],
    soil_cols: list[str],
    k_clim: int,
    k_soil: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Phase 1: Strict 14-fold LOYO-CV with in-fold demeaning, scaling, and exact SVD PCA."""
    years = sorted(df["year"].unique())
    y_true = df["yield_t_per_ha"].values
    base_pred = np.full(len(df), np.nan)
    mlp_pred = np.full(len(df), np.nan)

    for test_year in years:
        train_mask = df["year"] != test_year
        test_mask = df["year"] == test_year

        train_df = df[train_mask]
        test_df = df[test_mask]

        # 1. County baseline yield (strictly from the 13 training years)
        county_y_means = train_df.groupby("county")["yield_t_per_ha"].mean()
        train_base = train_df["county"].map(county_y_means).values
        test_base = test_df["county"].map(county_y_means).values
        y_train_anom = train_df["yield_t_per_ha"].values - train_base
        base_pred[test_mask.values] = test_base

        # 2. County climate anomalies (strictly from the 13 training years)
        county_x_means = train_df.groupby("county")[climate_cols].mean()
        X_tr_clim = train_df[climate_cols].values - county_x_means.loc[train_df["county"]].values
        X_te_clim = test_df[climate_cols].values - county_x_means.loc[test_df["county"]].values

        # 3. In-fold Climate PCA (fit on 13 train years, project test year)
        clim_scaler = StandardScaler()
        clim_pca = PCA(n_components=k_clim, svd_solver="full")
        X_tr_clim_pc = clim_pca.fit_transform(clim_scaler.fit_transform(X_tr_clim))
        X_te_clim_pc = clim_pca.transform(clim_scaler.transform(X_te_clim))

        # 4. In-fold Soil PCA (raw static soil, not demeaned)
        if k_soil > 0:
            soil_scaler = StandardScaler()
            soil_pca = PCA(n_components=k_soil, svd_solver="full")
            X_tr_soil_pc = soil_pca.fit_transform(soil_scaler.fit_transform(train_df[soil_cols].values))
            X_te_soil_pc = soil_pca.transform(soil_scaler.transform(test_df[soil_cols].values))
            X_tr_feats = np.hstack([X_tr_clim_pc, X_tr_soil_pc])
            X_te_feats = np.hstack([X_te_clim_pc, X_te_soil_pc])
        else:
            X_tr_feats = X_tr_clim_pc
            X_te_feats = X_te_clim_pc

        # 5. Fresh 10-Seed MLP Ensemble for this fold (200 epochs each)
        fold_preds = []
        for s in MLP_SEEDS:
            model, mlp_scaler = fit_mlp_single(X_tr_feats, y_train_anom, seed=s)
            anom_hat = predict_mlp_single(model, mlp_scaler, X_te_feats)
            fold_preds.append(test_base + anom_hat)

        mlp_pred[test_mask.values] = np.mean(fold_preds, axis=0)

    metrics = evaluate_predictions(y_true, mlp_pred, base_pred)
    return mlp_pred, base_pred, metrics


def fit_and_save_final_bundle(
    df: pd.DataFrame,
    climate_cols: list[str],
    soil_cols: list[str],
    k_clim: int,
    k_soil: int,
    out_path: Path,
):
    """Phase 2: Fit one final deployable PCA + 10-Seed MLP bundle on ALL 14 historical years."""
    # 14-year county baselines (saved for inference on unseen test data)
    county_y_means = df.groupby("county")["yield_t_per_ha"].mean()
    global_y_mean = float(df["yield_t_per_ha"].mean())
    y_anom = df["yield_t_per_ha"].values - df["county"].map(county_y_means).values

    county_x_means = df.groupby("county")[climate_cols].mean()
    global_x_means = df[climate_cols].mean()
    X_clim = df[climate_cols].values - county_x_means.loc[df["county"]].values

    # Final frozen PCAs on all 14 years
    clim_scaler = StandardScaler()
    clim_pca = PCA(n_components=k_clim, svd_solver="full")
    X_clim_pc = clim_pca.fit_transform(clim_scaler.fit_transform(X_clim))

    soil_scaler, soil_pca = None, None
    if k_soil > 0:
        soil_scaler = StandardScaler()
        soil_pca = PCA(n_components=k_soil, svd_solver="full")
        X_soil_pc = soil_pca.fit_transform(soil_scaler.fit_transform(df[soil_cols].values))
        X_feats = np.hstack([X_clim_pc, X_soil_pc])
    else:
        X_feats = X_clim_pc

    # Final 10-seed MLP ensemble (10 independent weight sets, averaged at prediction time)
    models_state = []
    mlp_scalers = []
    for s in MLP_SEEDS:
        model, mlp_scaler = fit_mlp_single(X_feats, y_anom, seed=s)
        models_state.append(model.state_dict())
        mlp_scalers.append(mlp_scaler)

    bundle = {
        "climate_cols": climate_cols,
        "soil_cols": soil_cols,
        "k_clim": k_clim,
        "k_soil": k_soil,
        "in_features": X_feats.shape[1],
        "county_y_means": county_y_means.to_dict(),
        "global_y_mean": global_y_mean,
        "county_x_means": county_x_means,
        "global_x_means": global_x_means,
        "clim_scaler": clim_scaler,
        "clim_pca": clim_pca,
        "soil_scaler": soil_scaler,
        "soil_pca": soil_pca,
        "models_state": models_state,
        "mlp_scalers": mlp_scalers,
    }
    torch.save(bundle, out_path)

    print(f"\nSaved final deployable bundle ({k_clim} Climate PCs + {k_soil} Soil PCs) to:\n  {out_path}")
    print(f"Climate PCA explained variance: {clim_pca.explained_variance_ratio_.sum():.1%}")
    if soil_pca is not None:
        print(f"Soil PCA explained variance:    {soil_pca.explained_variance_ratio_.sum():.1%}")


def predict_new_data(new_df: pd.DataFrame, bundle_path: Path = BUNDLE_OUT) -> np.ndarray:
    """Load the saved bundle and predict yield_t_per_ha on unseen test data."""
    bundle = torch.load(bundle_path, weights_only=False)
    climate_cols = bundle["climate_cols"]
    soil_cols = bundle["soil_cols"]

    # Demean climate using saved 14-year county baselines (fallback to global mean if unseen county)
    base_y = new_df["county"].map(bundle["county_y_means"]).fillna(bundle["global_y_mean"]).values
    county_x_ref = bundle["county_x_means"].reindex(new_df["county"]).fillna(bundle["global_x_means"]).values
    X_clim_anom = new_df[climate_cols].values - county_x_ref

    X_clim_pc = bundle["clim_pca"].transform(bundle["clim_scaler"].transform(X_clim_anom))
    if bundle["k_soil"] > 0:
        X_soil_pc = bundle["soil_pca"].transform(bundle["soil_scaler"].transform(new_df[soil_cols].values))
        X_feats = np.hstack([X_clim_pc, X_soil_pc])
    else:
        X_feats = X_clim_pc

    preds = []
    for state_dict, mlp_scaler in zip(bundle["models_state"], bundle["mlp_scalers"]):
        model = SmallYieldMLP(bundle["in_features"])
        model.load_state_dict(state_dict)
        preds.append(base_y + predict_mlp_single(model, mlp_scaler, X_feats))

    return np.mean(preds, axis=0)


def main():
    df = pd.read_parquet(DATA_FILE)
    climate_cols, soil_cols = get_feature_columns(df)
    years = sorted(df["year"].unique())
    print(
        f"Loaded {DATA_FILE.name}: {df.shape[0]} rows, "
        f"{len(climate_cols)} climate + {len(soil_cols)} soil covariates, {len(years)} years\n"
    )

    results = []
    best_rmse = float("inf")
    best_cfg = None
    best_preds = None
    base_pred = None

    for k_clim, k_soil in PCA_CONFIGS:
        preds, base, metrics = run_loyo_pca_cv(df, climate_cols, soil_cols, k_clim, k_soil)
        base_pred = base
        results.append({"Config": f"{k_clim} Clim PCs + {k_soil} Soil PCs", **metrics})
        if metrics["RMSE"] < best_rmse:
            best_rmse = metrics["RMSE"]
            best_cfg = (k_clim, k_soil)
            best_preds = preds

    base_metrics = evaluate_predictions(df["yield_t_per_ha"].values, base_pred, base_pred)
    results.insert(0, {"Config": "County-Mean Baseline", **base_metrics})

    print("=== PCA + MLP (10 Seeds) (LOO-CV) ===")
    print(pd.DataFrame(results).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Save out-of-sample CV predictions for the winning config
    out_df = df[["county", "year", "yield_t_per_ha"]].copy()
    out_df["pred_county_mean"] = base_pred
    out_df["pred_pca_mlp"] = best_preds
    out_df.to_csv(PRED_OUT, index=False)
    print(f"\nSaved winning CV predictions ({best_cfg[0]} Clim + {best_cfg[1]} Soil) to:\n  {PRED_OUT}")

    # Refit & save final deployable model on all 14 historical years
    fit_and_save_final_bundle(df, climate_cols, soil_cols, best_cfg[0], best_cfg[1], BUNDLE_OUT)


if __name__ == "__main__":
    main()