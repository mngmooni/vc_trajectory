"""All file locations used by the project, as absolute paths.

Raw data is downloaded from a public Google Drive share link (so anyone can reproduce),
and every output (processed tables, scores, figures, checkpoints) is written under the
user's own Drive folder so it survives Colab runtime resets.

Each path can be overridden with an environment variable of the same name
(used only for running the pipeline outside Colab).
"""
import os
from pathlib import Path

# Public share link of crunchbase.zip (Kaggle "Startup Investments", Crunchbase 2013 snapshot)
CRUNCHBASE_ZIP_DRIVE_FILE_ID = "1UbOEfmQW7qmKir0y7irJujAdb9HASiBB"


def _path_from_env(variable_name: str, default: str) -> Path:
    return Path(os.environ.get(variable_name, default))


# Raw data lives on the Colab local disk (fast, re-downloaded each session)
RAW_ZIP_PATH = _path_from_env("VCTRAJ_RAW_ZIP_PATH", "/content/data/crunchbase.zip")
RAW_DATA_DIR = _path_from_env("VCTRAJ_RAW_DATA_DIR", "/content/data/crunchbase")

# Everything we produce lives on Google Drive
# Separate folder from the earlier run (MyDrive/vc_trajectory), whose results stay untouched
PROJECT_OUTPUT_DIR = _path_from_env("VCTRAJ_PROJECT_OUTPUT_DIR", "/content/drive/MyDrive/vc_trajectory_v2")
PROCESSED_DIR = PROJECT_OUTPUT_DIR / "artifacts" / "processed"
SCORES_DIR = PROJECT_OUTPUT_DIR / "artifacts" / "scores"
RESULTS_DIR = PROJECT_OUTPUT_DIR / "artifacts" / "results"
FIGURES_DIR = PROJECT_OUTPUT_DIR / "artifacts" / "figures"
CHECKPOINTS_DIR = PROJECT_OUTPUT_DIR / "checkpoints"


def ensure_output_directories() -> None:
    for directory in [PROCESSED_DIR, SCORES_DIR, RESULTS_DIR, FIGURES_DIR, CHECKPOINTS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def download_and_extract_raw_data(force_download: bool = False) -> Path:
    """Download crunchbase.zip from the public Drive link and unzip it to RAW_DATA_DIR."""
    import zipfile

    required_files = ["objects.csv", "funding_rounds.csv", "acquisitions.csv", "ipos.csv", "investments.csv",
                      "relationships.csv"]
    if not force_download and all((RAW_DATA_DIR / name).exists() for name in required_files):
        print(f"Raw data already extracted at {RAW_DATA_DIR}")
        return RAW_DATA_DIR

    RAW_ZIP_PATH.parent.mkdir(parents=True, exist_ok=True)
    if force_download or not RAW_ZIP_PATH.exists():
        import gdown
        gdown.download(id=CRUNCHBASE_ZIP_DRIVE_FILE_ID, output=str(RAW_ZIP_PATH), quiet=False)

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(RAW_ZIP_PATH) as archive:
        archive.extractall(RAW_DATA_DIR)

    # some zips contain a single top-level folder; flatten it
    for name in required_files:
        if not (RAW_DATA_DIR / name).exists():
            matches = list(RAW_DATA_DIR.rglob(name))
            if matches:
                matches[0].rename(RAW_DATA_DIR / name)
    missing = [name for name in required_files if not (RAW_DATA_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing files after extraction: {missing}")
    print(f"Extracted raw data to {RAW_DATA_DIR}")
    return RAW_DATA_DIR
