import logging
from pathlib import Path
from typing import Any, Dict

import yaml


logger = logging.getLogger(__name__)


class ConfigManager:
    def __init__(self, config_path: str = None):
        self.config = {}
        self.config_path = config_path or self._find_config()

        if self.config_path:
            self.load_config(self.config_path)
        else:
            logger.warning("No config file found, using defaults")
            self._set_defaults()

        self._setup_directories()

    def _find_config(self) -> str:
        search_paths = [
            Path(__file__).parent.parent / "config" / "config.yaml",
            Path.cwd() / "config" / "config.yaml",
            Path.cwd() / "config.yaml",
        ]

        for path in search_paths:
            if path.exists():
                logger.info(f"Found config at {path}")
                return str(path)

        return None

    def load_config(self, config_path: str) -> None:
        try:
            with open(config_path, "r") as f:
                self.config = yaml.safe_load(f)
            logger.info(f"Configuration loaded from {config_path}")
        except Exception as e:
            logger.error(f"Failed to load config from {config_path}: {e}")
            self._set_defaults()

    def _set_defaults(self) -> None:
        self.config = {
            "data": {
                "satd_oracle": "data/SATD_Oracle.pkl",
                "non_ml_oracle": "data/Non_ML_Oracle.pkl",
                "ml_comments_satd": "data/new_ml_comments-SATD.csv",
                "non_ml_comments_satd": "data/RQ1_NON_comments_SATD.csv",
            },
            "output": {
                "plots_dir": "plots",
                "results_dir": "output",
                "logs_dir": "logs",
            },
        }

    def _setup_directories(self) -> None:
        output_config = self.config.get("output", {})

        for key, path in output_config.items():
            if key.endswith("_dir"):
                Path(path).mkdir(parents=True, exist_ok=True)

    def get(self, key: str, default: Any = None) -> Any:
        keys = key.split(".")
        value = self.config

        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
                if value is None:
                    return default
            else:
                return default

        return value if value is not None else default

    def get_data_path(self, key: str) -> Path:
        relative_path = self.get(f"data.{key}")
        if relative_path is None:
            raise ValueError(f"Data path '{key}' not found in configuration")

        return Path(relative_path).expanduser()

    def get_output_path(self, filename: str, subdir: str = None) -> Path:
        output_dir = Path(self.get("output.results_dir", "output"))

        if subdir:
            output_dir = output_dir / subdir

        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir / filename

    def __repr__(self) -> str:
        return f"ConfigManager(loaded_from='{self.config_path}')"


_config_instance = None


def get_config(config_path: str = None) -> ConfigManager:
    global _config_instance

    if _config_instance is None:
        _config_instance = ConfigManager(config_path)

    return _config_instance
