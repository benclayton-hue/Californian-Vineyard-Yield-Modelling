import pandas as pd
import xarray as xr

import config
from build_features import COUNTY_CENTROIDS

IN_FILE = config.ROOT_DIR / "data" / "raw" / "seas5_2024_2026.nc"
OUT_FILE = config.ROOT_DIR / "data" / "processed" / "seas5_2024_2026.parquet"
OUT_FILE.parent.mkdir(parents=True, exist_ok=True)


def extract_seas5_features(nc_path) -> pd.DataFrame:
    """Align SEAS5 grid to county centroids and compute ensemble mean & std per lead month."""
    ds = xr.open_dataset(nc_path)

    lat_dim = "latitude" if "latitude" in ds.dims else "lat"
    lon_dim = "longitude" if "longitude" in ds.dims else "lon"
    ens_dim = next((d for d in ["number", "member", "realization"] if d in ds.dims), None)
    time_dim = next((d for d in ["forecast_reference_time", "time", "init_time"] if d in ds.dims), None)
    lead_dim = next((d for d in ["forecastMonth", "step", "leadtime_month"] if d in ds.dims), None)

    print(f"SEAS5 dims detected -> time: {time_dim}, lead: {lead_dim}, ens: {ens_dim}")

    lon_360 = float(ds[lon_dim].max()) > 180.0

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
    seas5_df = extract_seas5_features(IN_FILE)
    seas5_df.to_parquet(OUT_FILE, index=False)
    print(f"Saved {OUT_FILE} -> shape: {seas5_df.shape}")
    print(f"Years: {sorted(seas5_df['year'].unique())}")
    print(f"Missing values: {seas5_df.isna().sum().sum()}")


if __name__ == "__main__":
    main()