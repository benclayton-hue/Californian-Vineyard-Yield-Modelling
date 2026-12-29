## Drawing the raw data

import os
import cdsapi
from calicropyield import CalCropYieldClient
import config

# Subfolders for raw data
CALI_DIR = config.RAW_DIR / "calicropyield"
SEAS5_DIR = config.RAW_DIR / "seas5"
CALI_DIR.mkdir(parents=True, exist_ok=True)
SEAS5_DIR.mkdir(parents=True, exist_ok=True)


def download_calicropyield(counties=config.COUNTIES):
    """Download county-level yield CSVs and static soil NetCDFs."""
    print(f"Downloading calicropyield data for: {counties}")
    client = CalCropYieldClient(cache_dir=str(CALI_DIR))

    # Omit crop_types on the first run so we can inspect exact grape labels in 01_eda.ipynb
    yield_paths = client.download_yield(
        county_names=counties,
        years=config.YEARS,
    )
    soil_paths = client.download_soil(county_names=counties)

    print(f"Done: {len(yield_paths)} yield files, {len(soil_paths)} soil files.")


def download_seas5(init_month="02"):
    """
    Download ECMWF SEAS5 monthly hindcasts clipped to California.
    init_month='02' initializes the forecast in February (leadtimes 1-6 = Mar-Aug).
    """
    out_file = SEAS5_DIR / f"seas5_ca_init{init_month}_2008_2022.nc"
    if out_file.exists():
        print(f"SEAS5 file already exists at {out_file}, skipping download.")
        return

    print(f"Requesting ECMWF SEAS5 hindcasts (init month {init_month}) from Copernicus CDS...")
    
    # Point cdsapi to the .cdsapirc file inside AMATH_462_FP
    os.environ["CDSAPI_RC"] = str(config.ROOT_DIR / ".cdsapirc")
    c = cdsapi.Client()

    c.retrieve(
        "seasonal-monthly-single-levels",
        {
            "originating_centre": "ecmwf",
            "system": "51",
            "variable": [
                "2m_temperature",
                "total_precipitation",
                "surface_solar_radiation_downwards",
            ],
            "product_type": ["monthly_mean"],
            "year": [str(y) for y in config.YEARS],
            "month": [init_month],
            "leadtime_month": ["1", "2", "3", "4", "5", "6"],
            "area": config.CA_BBOX,  # [North, West, South, East]
            "data_format": "netcdf",
        },
        str(out_file),
    )
    print(f"Saved SEAS5 hindcasts to {out_file}")


if __name__ == "__main__":
    download_calicropyield()
    download_seas5(init_month="02")