# take your raw files, spatially align the SEAS5 grid cells to your 31 counties, 
# compute the ensemble mean and standard deviation per forecast month (of the members that are run in the physics model), summarize 
# the static soil rasters, and merge everything with your grape yield


import numpy as np
import pandas as pd
import xarray as xr
import config

# Paths
CALI_DIR = config.RAW_DIR / "calicropyield"
SEAS5_FILE = config.RAW_DIR / "seas5" / "seas5_ca_init02_2008_2022.nc"
PROCESSED_DIR = config.ROOT_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = PROCESSED_DIR / "dataset.parquet"

# Approximate (lat, lon) centroids for the 31 balanced grape-growing counties
COUNTY_CENTROIDS = {
    "Alameda": (37.65, -121.91),
    "Amador": (38.45, -120.65),
    "Calaveras": (38.20, -120.55),
    "Contra Costa": (37.92, -121.95),
    "Fresno": (36.75, -119.65),
    "Kern": (35.34, -118.73),
    "Kings": (36.07, -119.81),
    "Lake": (39.10, -122.75),
    "Madera": (37.21, -119.76),
    "Marin": (38.07, -122.74),
    "Mendocino": (39.44, -123.39),
    "Merced": (37.19, -120.72),
    "Monterey": (36.24, -121.31),
    "Napa": (38.50, -122.33),
    "Placer": (39.06, -120.72),
    "Riverside": (33.74, -115.99),
    "Sacramento": (38.45, -121.34),
    "San Benito": (36.61, -121.07),
    "San Bernardino": (34.84, -116.18),
    "San Diego": (33.03, -116.74),
    "San Joaquin": (37.93, -121.27),
    "San Luis Obispo": (35.39, -120.45),
    "Santa Barbara": (34.67, -120.03),
    "Santa Clara": (37.23, -121.69),
    "Santa Cruz": (37.06, -122.01),
    "Solano": (38.27, -121.94),
    "Sonoma": (38.52, -122.92),
    "Stanislaus": (37.56, -120.99),
    "Tehama": (40.13, -122.23),
    "Tulare": (36.22, -118.80),
    "Yolo": (38.68, -121.90),
}


def load_yields() -> pd.DataFrame:
    """Load and filter grape yields for the 31 balanced counties."""
    path = CALI_DIR / "yield" / "county_crop_yield.parquet"
    df = pd.read_parquet(path)
    df = df[
        (df["crop"] == config.CROP_NAME) & (df["county"].isin(config.COUNTIES))
    ].copy()
    df["year"] = df["year"].astype(int)
    return df[["county", "year", "yield_t_per_ha"]].reset_index(drop=True)


def extract_soil_features() -> pd.DataFrame:
    """Compute spatial mean for each static soil variable per county."""
    rows = []
    for county in config.COUNTIES:
        folder_name = county.replace(" ", "")
        soil_path = CALI_DIR / "counties" / folder_name / "data" / "soil" / "2020" / f"{folder_name}_soil.nc"

        row = {"county": county}
        if not soil_path.exists():
            print(f"[WARN] Missing soil file for {county}: {soil_path}")
            rows.append(row)
            continue

        with xr.open_dataset(soil_path) as ds:
            for var in ds.data_vars:
                vals = ds[var].values
                if np.issubdtype(vals.dtype, np.number):
                    row[f"soil_{var}_mean"] = float(np.nanmean(vals))
        rows.append(row)

    soil_df = pd.DataFrame(rows)

    # Impute Marin's 5 missing static soil covariates using adjacent Sonoma County
    sonoma_vals = soil_df.loc[soil_df["county"] == "Sonoma"].iloc[0]
    marin_mask = soil_df["county"] == "Marin"
    for col in soil_df.columns:
        if col != "county" and soil_df.loc[marin_mask, col].isna().any():
            soil_df.loc[marin_mask, col] = sonoma_vals[col]

    return soil_df


def extract_seas5_features() -> pd.DataFrame:
    """Align SEAS5 grid to county centroids and compute ensemble mean & std per lead month."""
    ds = xr.open_dataset(SEAS5_FILE)

    # Auto-detect dimension names (handles old & new Copernicus CDS NetCDF schemas)
    lat_dim = "latitude" if "latitude" in ds.dims else "lat"
    lon_dim = "longitude" if "longitude" in ds.dims else "lon"
    ens_dim = next((d for d in ["number", "member", "realization"] if d in ds.dims), None)
    time_dim = next((d for d in ["forecast_reference_time", "time", "init_time"] if d in ds.dims), None)
    lead_dim = next((d for d in ["forecastMonth", "step", "leadtime_month"] if d in ds.dims), None)

    print(f"SEAS5 dims detected -> time: {time_dim}, lead: {lead_dim}, ens: {ens_dim}")

    # Handle 0..360 vs -180..180 longitudes
    lon_360 = float(ds[lon_dim].max()) > 180.0

    # Collapse ensemble dimension into mean and std
    if ens_dim:
        ds_mean = ds.mean(dim=ens_dim)
        ds_std = ds.std(dim=ens_dim)
    else:
        ds_mean = ds
        ds_std = None

    years = pd.to_datetime(ds[time_dim].values).year
    rows = []

    for county, (lat, lon) in COUNTY_CENTROIDS.items():
        target_lon = lon % 360 if lon_360 else lon
        pt_mean = ds_mean.sel({lat_dim: lat, lon_dim: target_lon}, method="nearest")
        pt_std = ds_std.sel({lat_dim: lat, lon_dim: target_lon}, method="nearest") if ds_std is not None else None

        for t_idx, yr in enumerate(years):
            row = {"county": county, "year": int(yr)}
            for var in ds.data_vars:
                # Skip non-climate metadata variables if present
                if time_dim not in ds[var].dims:
                    continue

                if lead_dim and lead_dim in ds[var].dims:
                    for l_idx in range(ds.sizes[lead_dim]):
                        lead_num = l_idx + 1
                        row[f"{var}_m{lead_num}_mean"] = float(
                            pt_mean[var].isel({time_dim: t_idx, lead_dim: l_idx}).values
                        )
                        if pt_std is not None:
                            row[f"{var}_m{lead_num}_std"] = float(
                                pt_std[var].isel({time_dim: t_idx, lead_dim: l_idx}).values
                            )
                else:
                    row[f"{var}_mean"] = float(pt_mean[var].isel({time_dim: t_idx}).values)
                    if pt_std is not None:
                        row[f"{var}_std"] = float(pt_std[var].isel({time_dim: t_idx}).values)

            rows.append(row)

    ds.close()
    return pd.DataFrame(rows)


def main():

    # Extracting grape yields
    yields_df = load_yields()
    print(f"   Yields shape: {yields_df.shape}")

    # Extracting soil features
    soil_df = extract_soil_features()
    print(f"   Soil shape: {soil_df.shape}")

    # Extracting SEAS features
    seas5_df = extract_seas5_features()
    print(f"   SEAS5 shape: {seas5_df.shape}")

    # Merging into dataset
    df = yields_df.merge(soil_df, on="county", how="left")
    df = df.merge(seas5_df, on=["county", "year"], how="inner")

    df.to_parquet(OUT_FILE, index=False)
    print(f"\nSaved {OUT_FILE} -> shape: {df.shape}")
    print(f"Missing values: {df.isna().sum().sum()}")


if __name__ == "__main__":
    main()
