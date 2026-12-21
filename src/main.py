"""Pipeline orchestrator for the retail sales analytics workflow."""

from collections.abc import Callable
from functools import wraps
import logging
import time
from typing import ParamSpec, TypeVar

from src.analytics_engine import AnalyticsEngine
from src.config import Config
from src.data_loader import DataLoader
from src.data_processor import DataProcessor
from src.visualizer import Visualizer

P = ParamSpec("P")
R = TypeVar("R")

logger = logging.getLogger(__name__)


def log_stage(stage_name: str) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Wrap a stage function with start/finish timing logs."""

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            start = time.perf_counter()
            logger.info("Stage started: %s", stage_name)
            try:
                return func(*args, **kwargs)
            finally:
                logger.info(
                    "Stage finished: %s (%.1f sec)",
                    stage_name,
                    time.perf_counter() - start,
                )

        return wrapper

    return decorator


class RetailAnalyticsPipeline:
    """Coordinate loading, processing, analysis, charts, and reporting."""

    def __init__(self) -> None:
        Config.create_directories()
        logger.info("Pipeline initialized")

    @log_stage("Load raw data")
    def _load_stage(self):
        return DataLoader.load_raw_data()

    @log_stage("Process sales data")
    def _process_stage(self, df):
        processor = DataProcessor(df)
        df_clean = (
            processor.clean_data()
            .add_features()
            .get_processed_data()
        )
        if not processor.validate_data():
            logger.warning("Validation warnings detected; continuing")
        DataLoader.save_processed_data(df_clean)
        return df_clean

    @log_stage("Generate insights")
    def _analyze_stage(self, df_clean) -> AnalyticsEngine:
        engine = AnalyticsEngine(df_clean)
        engine.analyze_sales_by_category()
        engine.analyze_monthly_trends()
        engine.analyze_customer_segments()
        engine.analyze_profitability()
        return engine

    @log_stage("Build visualizations")
    def _visualize_stage(self, df_clean) -> None:
        viz = Visualizer(df_clean)
        viz.plot_sales_by_category()
        viz.plot_monthly_trends()
        viz.plot_customer_analysis()
        viz.plot_profit_analysis()

    @log_stage("Export summary report")
    def _report_stage(self, engine: AnalyticsEngine) -> str:
        report = engine.get_summary_report()
        report_file = Config.REPORTS_DIR / "analysis_report.txt"
        report_file.write_text(report, encoding="utf-8")
        logger.info("Saved %s", report_file.name)
        return report

    def run(self) -> bool:
        """Run all pipeline stages in order."""
        pipeline_start = time.perf_counter()

        try:
            df = self._load_stage()
            df_clean = self._process_stage(df)
            engine = self._analyze_stage(df_clean)
            self._visualize_stage(df_clean)
            report = self._report_stage(engine)

            for line in report.splitlines():
                if line.strip():
                    logger.info(line)

            logger.info(
                "Pipeline finished (%.1f sec)",
                time.perf_counter() - pipeline_start,
            )
            return True

        except Exception as exc:
            logger.error("Pipeline failed: %s", exc, exc_info=True)
            return False


def main() -> bool:
    """CLI entry point."""
    return RetailAnalyticsPipeline().run()


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
