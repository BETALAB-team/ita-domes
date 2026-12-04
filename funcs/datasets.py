import os
from pathlib import Path


def dataset_directory():
    configured = os.environ.get("ITA_DOMES_DATASETS")
    if configured:
        return Path(configured).expanduser().resolve()
    checkout = Path(__file__).resolve().parents[1]
    return (checkout if (checkout / ".git").exists() else Path.cwd()) / "datasets"


def survey_path(year):
    filename = f"istat_microdata_{year}.csv"
    path = dataset_directory() / filename
    if not path.is_file():
        fallback = (
            Path(__file__).resolve().parents[1] / "resources" / "istat_data" / filename
        )
        if fallback.is_file() and "ITA_DOMES_DATASETS" not in os.environ:
            return fallback
        raise FileNotFoundError(f"Provide the {year} ISTAT survey at {path}.")
    return path
