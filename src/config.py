"""Project paths, thresholds, and logging defaults."""

from pathlib import Path
from typing import ClassVar


class Config:
    """Central settings for the retail sales pipeline."""

    PROJECT_ROOT: ClassVar[Path] = Path(__file__).resolve().parent.parent
    DATA_DIR: ClassVar[Path] = PROJECT_ROOT / "data"
    RAW_DATA_DIR: ClassVar[Path] = DATA_DIR / "raw"
    PROCESSED_DATA_DIR: ClassVar[Path] = DATA_DIR / "processed"

    OUTPUT_DIR: ClassVar[Path] = PROJECT_ROOT / "output"
    OUTPUT_DATA_DIR: ClassVar[Path] = OUTPUT_DIR / "data"
    VISUALIZATIONS_DIR: ClassVar[Path] = OUTPUT_DIR / "visualizations"
    REPORTS_DIR: ClassVar[Path] = OUTPUT_DIR / "reports"
    LOGS_DIR: ClassVar[Path] = PROJECT_ROOT / "logs"

    RAW_DATA_FILE: ClassVar[Path] = RAW_DATA_DIR / "retail_sales_data.csv"
    PROCESSED_DATA_FILE: ClassVar[Path] = PROCESSED_DATA_DIR / "processed_sales.csv"
    LOG_FILE: ClassVar[str] = "pipeline.log"

    MIN_SALES_THRESHOLD: ClassVar[int] = 100
    HIGH_VALUE_CUSTOMER_SPEND: ClassVar[int] = 5000
    PROFIT_MARGIN_TARGET: ClassVar[float] = 0.30

    PLOT_DPI: ClassVar[int] = 150
    PLOT_STYLE: ClassVar[str] = "seaborn-v0_8-whitegrid"
    COLORS: ClassVar[tuple[str, ...]] = (
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
    )

    LOG_FORMAT: ClassVar[str] = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    LOG_DATE_FORMAT: ClassVar[str] = "%Y-%m-%d %H:%M:%S"

    @classmethod
    def create_directories(cls) -> None:
        """Create required data, output, and log folders."""
        directories: tuple[Path, ...] = (
            cls.RAW_DATA_DIR,
            cls.PROCESSED_DATA_DIR,
            cls.OUTPUT_DATA_DIR,
            cls.VISUALIZATIONS_DIR,
            cls.REPORTS_DIR,
            cls.LOGS_DIR,
        )
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)


LOGS_DIR: Path = Config.LOGS_DIR
LOG_FILE: str = Config.LOG_FILE
