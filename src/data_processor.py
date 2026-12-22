"""Cleaning, feature engineering, and validation for retail sales data."""

import logging
from typing import Self

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS: tuple[str, ...] = ("Product", "Category", "Quantity", "Price")


class DataProcessor:
    """Clean sales records, derive metrics, and run basic checks."""

    def __init__(self, df: pd.DataFrame) -> None:
        if df is None or df.empty:
            raise ValueError("Input DataFrame is empty or None")
        self.df: pd.DataFrame = df.copy()
        self.original_count: int = len(df)
        logger.info("Processing %d records", self.original_count)

    def clean_data(self) -> Self:
        """Drop duplicates and missing rows, and normalize Date."""
        before_dedup = len(self.df)
        self.df = self.df.drop_duplicates()
        removed_dupes = before_dedup - len(self.df)
        if removed_dupes:
            logger.info("Duplicate rows removed: %d", removed_dupes)

        before_dropna = len(self.df)
        subset_cols = [col for col in REQUIRED_COLUMNS if col in self.df.columns]
        self.df = self.df.dropna(subset=subset_cols or None)
        removed_nulls = before_dropna - len(self.df)
        if removed_nulls:
            logger.info("Rows with missing values removed: %d", removed_nulls)

        if "Date" in self.df.columns:
            self.df["Date"] = pd.to_datetime(self.df["Date"], errors="coerce")
            invalid_dates = int(self.df["Date"].isna().sum())
            if invalid_dates:
                logger.warning("Invalid dates dropped: %d", invalid_dates)
                self.df = self.df.dropna(subset=["Date"])

        logger.info("Data cleaned | rows=%d", len(self.df))
        return self

    def add_features(self) -> Self:
        """Add Revenue, Profit, Profit_Margin, Month, and Year."""
        if self.df.empty:
            logger.warning("Skipping feature engineering on empty DataFrame")
            return self

        if {"Quantity", "Price"}.issubset(self.df.columns):
            self.df["Revenue"] = self.df["Quantity"] * self.df["Price"]

        if {"Revenue", "Cost", "Quantity"}.issubset(self.df.columns):
            self.df["Total_Cost"] = self.df["Cost"] * self.df["Quantity"]
            self.df["Profit"] = self.df["Revenue"] - self.df["Total_Cost"]
            revenue = self.df["Revenue"].replace(0, np.nan)
            margin = (self.df["Profit"] / revenue) * 100
            self.df["Profit_Margin"] = margin.round(2).fillna(0.0)

        if "Date" in self.df.columns:
            self.df["Month"] = self.df["Date"].dt.to_period("M")
            self.df["Year"] = self.df["Date"].dt.year

        logger.info("Features added | rows=%d", len(self.df))
        return self

    def validate_data(self) -> bool:
        """Check required columns and flag negative numeric values."""
        missing = [col for col in REQUIRED_COLUMNS if col not in self.df.columns]
        if missing:
            logger.warning("Missing required columns: %s", missing)
            return False

        is_valid = True
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if col == "Profit":
                continue
            neg_count = int((self.df[col] < 0).sum())
            if neg_count:
                logger.warning(
                    "Negative values found | column=%s | rows=%d",
                    col,
                    neg_count,
                )
                is_valid = False

        if is_valid:
            logger.info("Data validation passed | rows=%d", len(self.df))
        return is_valid

    def get_processed_data(self) -> pd.DataFrame:
        """Return a copy of the processed DataFrame."""
        return self.df.copy()
