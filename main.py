"""Entry point for the retail sales analytics pipeline."""

import sys

from src.utils import setup_logger
from src.main import main


def run() -> int:
    """Initialize logging and execute the pipeline."""
    setup_logger()
    return 0 if main() else 1


if __name__ == "__main__":
    sys.exit(run())
