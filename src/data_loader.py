"""CSV read and write helpers for the retail sales pipeline."""

import logging
from pathlib import Path

import pandas as pd

from src.config import Config

logger = logging.getLogger(__name__)


class DataLoader:
    """Load raw sales CSVs and write processed datasets."""

    @staticmethod
    def load_raw_data(filepath: str | Path | None = None) -> pd.DataFrame:
        """Load raw sales records from a CSV file."""
        target = Path(filepath) if filepath is not None else Path(Config.RAW_DATA_FILE)

        try:
            logger.info("Loading raw data | file=%s", target.name)
            df = pd.read_csv(target, encoding="utf-8")
            logger.info(
                "Loaded %s | shape=(%d, %d)",
                target.name,
                len(df),
                len(df.columns),
            )
            return df
        except FileNotFoundError:
            logger.error("Data file not found | path=%s", target)
            raise
        except pd.errors.EmptyDataError:
            logger.error("Data file is empty | path=%s", target)
            raise
        except Exception as exc:
            logger.error("Failed to load data | path=%s | error=%s", target, exc)
            raise

    @staticmethod
    def save_processed_data(
        df: pd.DataFrame,
        filepath: str | Path | None = None,
    ) -> bool:
        """Save processed records to CSV without the index."""
        if df is None or df.empty:
            logger.warning("Skipped saving empty dataset")
            return False

        target = (
            Path(filepath)
            if filepath is not None
            else Path(Config.PROCESSED_DATA_FILE)
        )

        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(target, index=False, encoding="utf-8")
            logger.info("Saved %s | rows=%d", target.name, len(df))
            return True
        except Exception as exc:
            logger.error("Failed to save data | path=%s | error=%s", target, exc)
            return False
