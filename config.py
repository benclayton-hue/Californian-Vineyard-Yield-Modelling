# Config file

from pathlib import Path

# Project directories (all inside AMATH_462_FP/)
ROOT_DIR = Path(__file__).resolve().parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

# Benchmark years (2012 is missing in the dataset)
YEARS = [y for y in range(2008, 2023) if y != 2012]


CROP_NAME = "GRAPES"

# All Counties with all 14 years of grape yield data
COUNTIES = [
    "Alameda", "Amador", "Calaveras", "Contra Costa", "Fresno",
    "Kern", "Kings", "Lake", "Madera", "Marin",
    "Mendocino", "Merced", "Monterey", "Napa", "Placer",
    "Riverside", "Sacramento", "San Benito", "San Bernardino", "San Diego",
    "San Joaquin", "San Luis Obispo", "Santa Barbara", "Santa Clara", "Santa Cruz",
    "Solano", "Sonoma", "Stanislaus", "Tehama", "Tulare", "Yolo",
]
# California bounding box for ECMWF SEAS5 [North, West, South, East]
CA_BBOX = [42, -125, 32, -114]

