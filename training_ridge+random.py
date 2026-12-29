import random
from collections import Counter
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module=r"sklearn\.utils\.parallel")

# Paths
DATA_FILE = config.ROOT_DIR / "data" / "processed" / "dataset.parquet"
RESULTS_DIR = config.ROOT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PRED_OUT = RESULTS_DIR / "loyo_nested_cv_predictions.csv"

SEED = 42
MLP_SEEDS = [42, 7, 13, 21, 99, 123, 256, 512, 777, 1024]

SEAS5_VARS = {
    "t2m": "2m Temp",
    "tp": "Precip",
    "tprate": "Precip Rate",
    "msdsrf": "Solar Radiation",
    "ssrd": "Solar Radiation",
}

# Hyperparameter search grids (used strictly inside inner GroupKFold CV)
RIDGE_GRID = {"model__alpha": np.logspace(-1, 5, 30)}
RF_GRID = {
    "max_depth": [2, 3, 5],
    "min_samples_leaf": [5, 10, 15, 20],
}
MLP_HIDDEN_GRID = [8, 16, 32]
MLP_WD_GRID = [1e-2, 5e-2, 1e-1]
MLP_EPOCH_CHECKPOINTS = [100, 200, 300]


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_seasonal_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Aggregate monthly SEAS5 means into Spring (m1-m3) and Summer (m4-m6) averages."""
    out = df[["county", "year", "yield_t_per_ha"]].copy()
    seasonal_cols = []

    prefixes = sorted({
        c.split("_")[0]
        for c in df.columns
        if c.endswith("_mean") and not c.startswith("soil_") and len(c.split("_")) == 3
    })

    for var in prefixes:
        label = SEAS5_VARS.get(var, var)
        spring_cols = [f"{var}_m{i}_mean" for i in (1, 2, 3) if f"{var}_m{i}_mean" in df.columns]
        summer_cols = [f"{var}_m{i}_mean" for i in (4, 5, 6) if f"{var}_m{i}_mean" in df.columns]

        if spring_cols:
            col_name = f"SEAS5 {label} - Spring (Feb-Apr) Anomaly"
            out[col_name] = df[spring_cols].mean(axis=1)
            seasonal_cols.append(col_name)

        if summer_cols:
            col_name = f"SEAS5 {label} - Summer (May-Jul) Anomaly"
            out[col_name] = df[summer_cols].mean(axis=1)
            seasonal_cols.append(col_name)

    return out, seasonal_cols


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


def train_and_predict_mlp_single(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    seed: int,
    hidden_size: int = 16,
    weight_decay: float = 5e-2,
    epochs: int = 200,
    lr: float = 1e-3,
) -> np.ndarray:
    set_seed(seed)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_te = scaler.transform(X_test)

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_train, dtype=torch.float32)
    X_te_t = torch.tensor(X_te, dtype=torch.float32)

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
    with torch.no_grad():
        return model(X_te_t).numpy()


def tune_mlp_inner_cv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    lr: float = 1e-3,
) -> tuple[int, float, int]:
    """Select (hidden_size, weight_decay, epochs) using inner GroupKFold CV by year."""
    gkf = GroupKFold(n_splits=n_splits)
    splits = list(gkf.split(X_train, y_train, groups))
    max_epochs = max(MLP_EPOCH_CHECKPOINTS)

    best_score = float("inf")
    best_cfg = (16, 5e-2, 200)

    for hidden_size in MLP_HIDDEN_GRID:
        for wd in MLP_WD_GRID:
            ckpt_mses = {ep: [] for ep in MLP_EPOCH_CHECKPOINTS}

            for tr_idx, val_idx in splits:
                set_seed(SEED)
                scaler = StandardScaler()
                X_tr = scaler.fit_transform(X_train[tr_idx])
                X_val = scaler.transform(X_train[val_idx])

                X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
                y_tr_t = torch.tensor(y_train[tr_idx], dtype=torch.float32)
                X_val_t = torch.tensor(X_val, dtype=torch.float32)
                y_val_np = y_train[val_idx]

                model = SmallYieldMLP(X_tr.shape[1], hidden_size=hidden_size)
                optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
                loss_fn = nn.MSELoss()

                for ep in range(1, max_epochs + 1):
                    model.train()
                    optimizer.zero_grad()
                    loss = loss_fn(model(X_tr_t), y_tr_t)
                    loss.backward()
                    optimizer.step()

                    if ep in ckpt_mses:
                        model.eval()
                        with torch.no_grad():
                            val_pred = model(X_val_t).numpy()
                        ckpt_mses[ep].append(mean_squared_error(y_val_np, val_pred))

            for ep, mses in ckpt_mses.items():
                avg_mse = float(np.mean(mses))
                if avg_mse < best_score:
                    best_score = avg_mse
                    best_cfg = (hidden_size, wd, ep)

    return best_cfg


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, base_pred: np.ndarray) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    anom_r2 = float(r2_score(y_true - base_pred, y_pred - base_pred))
    return {"RMSE": rmse, "R2": r2, "Anomaly_R2": anom_r2}


def main():
    raw_df = pd.read_parquet(DATA_FILE)
    df, feature_cols = build_seasonal_features(raw_df)
    years = sorted(df["year"].unique())

    print(f"Loaded {DATA_FILE.name}: {df.shape[0]} rows, {len(feature_cols)} seasonal features, {len(years)} years")
    print("Mode: Nested CV (Outer LOYO-CV + Inner 5-Fold GroupKFold by Year)\n")

    preds_df = df[["county", "year", "yield_t_per_ha"]].copy()
    for m in ["pred_county_mean", "pred_ridge", "pred_rf", "pred_mlp"]:
        preds_df[m] = np.nan

    ridge_coefs = []
    rf_importances = []
    chosen_ridge_alphas = []
    chosen_rf_params = []
    chosen_mlp_params = []

    inner_cv = GroupKFold(n_splits=5)

    for test_year in years:
        train_mask = df["year"] != test_year
        test_mask = df["year"] == test_year

        train_df = df[train_mask]
        test_df = df[test_mask]
        train_groups = train_df["year"].values

        # 1. County baseline yield (strictly from the 13 training years)
        county_y_means = train_df.groupby("county")["yield_t_per_ha"].mean()
        train_base = train_df["county"].map(county_y_means).values
        test_base = test_df["county"].map(county_y_means).values
        y_train_anom = train_df["yield_t_per_ha"].values - train_base

        # 2. County climate anomalies (strictly from the 13 training years)
        county_x_means = train_df.groupby("county")[feature_cols].mean()
        X_train_anom = (
            train_df[feature_cols].values
            - county_x_means.loc[train_df["county"]].values
        )
        X_test_anom = (
            test_df[feature_cols].values
            - county_x_means.loc[test_df["county"]].values
        )

        # Baseline: predicts anomaly = 0
        preds_df.loc[test_mask, "pred_county_mean"] = test_base

        # 3. Ridge Regression (Nested GroupKFold CV)
        ridge_pipe = Pipeline([("scaler", StandardScaler()), ("model", Ridge())])
        ridge_gs = GridSearchCV(
            ridge_pipe,
            RIDGE_GRID,
            cv=inner_cv,
            scoring="neg_mean_squared_error",
            n_jobs=-1,
        )
        ridge_gs.fit(X_train_anom, y_train_anom, groups=train_groups)
        preds_df.loc[test_mask, "pred_ridge"] = test_base + ridge_gs.predict(X_test_anom)
        ridge_coefs.append(ridge_gs.best_estimator_.named_steps["model"].coef_)
        chosen_ridge_alphas.append(round(float(ridge_gs.best_params_["model__alpha"]), 2))

        # 4. Random Forest (Nested GroupKFold CV)
        rf_gs = GridSearchCV(
            RandomForestRegressor(n_estimators=150, random_state=SEED, n_jobs=-1),
            RF_GRID,
            cv=inner_cv,
            scoring="neg_mean_squared_error",
            n_jobs=-1,
        )
        rf_gs.fit(X_train_anom, y_train_anom, groups=train_groups)
        preds_df.loc[test_mask, "pred_rf"] = test_base + rf_gs.predict(X_test_anom)
        rf_importances.append(rf_gs.best_estimator_.feature_importances_)
        chosen_rf_params.append((rf_gs.best_params_["max_depth"], rf_gs.best_params_["min_samples_leaf"]))

        # 5. PyTorch MLP (Nested GroupKFold CV -> 10-Seed Ensemble with winning config)
        best_h, best_wd, best_ep = tune_mlp_inner_cv(X_train_anom, y_train_anom, train_groups, n_splits=5)
        chosen_mlp_params.append((best_h, best_wd, best_ep))

        fold_seed_preds = [
            test_base + train_and_predict_mlp_single(
                X_train_anom,
                y_train_anom,
                X_test_anom,
                seed=s,
                hidden_size=best_h,
                weight_decay=best_wd,
                epochs=best_ep,
            )
            for s in MLP_SEEDS
        ]
        preds_df.loc[test_mask, "pred_mlp"] = np.mean(fold_seed_preds, axis=0)

        print(
            f"Fold {test_year} | "
            f"Ridge alpha={chosen_ridge_alphas[-1]} | "
            f"RF (depth={rf_gs.best_params_['max_depth']}, leaf={rf_gs.best_params_['min_samples_leaf']}) | "
            f"MLP (h={best_h}, wd={best_wd}, ep={best_ep})"
        )

    # Overall LOYO-CV Metrics
    print("\n=== LOO-CV Results ===")
    summary_rows = []
    model_map = {
        "County-Mean Baseline": "pred_county_mean",
        "Ridge Regression": "pred_ridge",
        "Random Forest": "pred_rf",
        "MLP (10 Seeds)": "pred_mlp",
    }
    y_true = preds_df["yield_t_per_ha"].values
    base_pred = preds_df["pred_county_mean"].values

    for name, col in model_map.items():
        metrics = evaluate_predictions(y_true, preds_df[col].values, base_pred)
        summary_rows.append({"Model": name, **metrics})

    summary_df = pd.DataFrame(summary_rows)
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Most frequently selected hyperparameters across the 14 outer folds
    #print("\n=== Most Frequently Selected Hyperparameters (14 Folds) ===")
    #print(f"Ridge alpha (median):          {np.median(chosen_ridge_alphas):.2f}")
    #print(f"RF (max_depth, min_leaf):      {Counter(chosen_rf_params).most_common(3)}")
    #print(f"MLP (hidden, wd, epochs):      {Counter(chosen_mlp_params).most_common(3)}")

    # Feature Weights / Importances
    mean_ridge = pd.Series(np.mean(ridge_coefs, axis=0), index=feature_cols)
    mean_rf = pd.Series(np.mean(rf_importances, axis=0), index=feature_cols)

    print("\n=== Ridge Features (Avg Standardized Coef on Yield Anomaly) ===")
    print(mean_ridge.reindex(mean_ridge.abs().sort_values(ascending=False).index).to_string(float_format=lambda x: f"{x:+.4f}"))

    print("\n=== Random Forest Features (Avg Importance on Yield Anomaly) ===")
    print(mean_rf.sort_values(ascending=False).to_string(float_format=lambda x: f"{x:.4f}"))

    preds_df.to_csv(PRED_OUT, index=False)
    print(f"\nSaved out-of-sample predictions to {PRED_OUT}")


if __name__ == "__main__":
    main()