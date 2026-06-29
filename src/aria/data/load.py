import pandas as pd
import yaml
from pathlib import Path


def load_config(config_path: str = "configs/config.yaml") -> dict:
    """Load YAML configuration file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def load_raw(config: dict) -> pd.DataFrame:
    """Load raw IBM HR dataset."""
    df = pd.read_csv(config["data"]["raw_path"])
    df.columns = df.columns.str.lstrip('﻿')  # strip BOM
    return df


def load_processed(config: dict) -> pd.DataFrame:
    """Load the preprocessed dataset from disk."""
    return pd.read_csv(config["data"]["processed_path"])
