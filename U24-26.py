import os
import cdsapi
import config

os.environ["CDSAPI_RC"] = str(config.ROOT_DIR / ".cdsapirc")

OUT_FILE = config.ROOT_DIR / "data" / "raw" / "seas5_2024_2026.nc"
OUT_FILE.parent.mkdir(parents=True, exist_ok=True)

client = cdsapi.Client()

request = {
    "originating_centre": "ecmwf",
    "system": "51",
    "variable": [
        "2m_temperature",
        "total_precipitation",
        "surface_solar_radiation_downwards",
    ],
    "product_type": ["monthly_mean"],
    "year": ["2024", "2025", "2026"],
    "month": ["02"],  # Match your training init month (e.g., "01" for Jan -> Feb-Jul lead months)
    "leadtime_month": ["1", "2", "3", "4", "5", "6"],
    "data_format": "netcdf",
    "area": [42.5, -125.0, 32.0, -114.0],  # California [North, West, South, East]
}

print(f"Requesting SEAS5 2024-2026 data -> {OUT_FILE}")
client.retrieve("seasonal-monthly-single-levels", request, str(OUT_FILE))
print("Download complete.")