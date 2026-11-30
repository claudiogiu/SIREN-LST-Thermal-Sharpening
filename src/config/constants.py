import os
from pathlib import Path
from typing import Optional

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
CONFIG_TOML_PATH: Path = PROJECT_ROOT / "config.toml"
FIGURES_DIR: Path = PROJECT_ROOT / "figures"
MODELS_DIR: Path = PROJECT_ROOT / "models"

DATA_DIR: Path = (
    Path(os.getenv("DATA_DIR"))
    if os.getenv("DATA_DIR")
    else PROJECT_ROOT / "data"
)
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
LOG_LEVEL: Optional[str] = os.getenv("LOG_LEVEL") or None
