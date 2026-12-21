"""Aggregations, segmentation, and summary reporting for retail sales."""

import logging
from typing import Any

import numpy as np
import pandas as pd

from src.config import Config

logger = logging.getLogger(__name__)


class AnalyticsEngine:
    """Compute category, monthly, customer, and profit metrics."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.df: pd.DataFrame = df.copy() if df is not None else pd.DataFrame()
        self.insights: dict[str, Any] = {}
        logger.info("AnalyticsEngine initialized | rows=%d", len(self.df))

    def analyze_sales_by_category(self) -> pd.DataFrame:
        """Aggregate revenue, profit, and volume by category."""
        if self.df.empty or "Category" not in self.df.columns:
            return pd.DataFrame()

        agg_spec: dict[str, tuple[str, str]] = {}
        if "Revenue" in self.df.columns:
            agg_spec["Revenue"] = ("Revenue", "sum")
            agg_spec["Avg_Revenue"] = ("Revenue", "mean")
            agg_spec["Orders"] = ("Revenue", "count")
        if "Profit" in self.df.columns:
            agg_spec["Profit"] = ("Profit", "sum")
        if "Quantity" in self.df.columns:
            agg_spec["Quantity"] = ("Quantity", "sum")

        if not agg_spec:
            return pd.DataFrame()

        category_analysis = (
            self.df.groupby("Category", observed=False)
            .agg(**agg_spec)
            .round(2)
        )
        self.insights["sales_by_category"] = category_analysis
        logger.info(
            "Category analysis complete | categories=%d",
            len(category_analysis),
        )
        return category_analysis

    def analyze_monthly_trends(self) -> pd.DataFrame:
        """Aggregate sales metrics by period."""
        if self.df.empty or "Month" not in self.df.columns:
            return pd.DataFrame()

        agg_spec: dict[str, tuple[str, str]] = {}
        if "Revenue" in self.df.columns:
            agg_spec["Revenue"] = ("Revenue", "sum")
            agg_spec["Avg_Revenue"] = ("Revenue", "mean")
            agg_spec["Orders"] = ("Revenue", "count")
        if "Profit" in self.df.columns:
            agg_spec["Profit"] = ("Profit", "sum")
        if "Quantity" in self.df.columns:
            agg_spec["Quantity"] = ("Quantity", "sum")

        if not agg_spec:
            return pd.DataFrame()

        monthly_trend = (
            self.df.groupby("Month", observed=False)
            .agg(**agg_spec)
            .round(2)
            .sort_index()
        )
        self.insights["monthly_trends"] = monthly_trend
        logger.info(
            "Monthly trend analysis complete | periods=%d",
            len(monthly_trend),
        )
        return monthly_trend

    def analyze_customer_segments(self) -> pd.DataFrame:
        """Group customers into spend tiers."""
        if self.df.empty or "Customer" not in self.df.columns:
            return pd.DataFrame()

        agg_spec: dict[str, tuple[str, str]] = {}
        if "Revenue" in self.df.columns:
            agg_spec["Revenue"] = ("Revenue", "sum")
        if "Quantity" in self.df.columns:
            agg_spec["Quantity"] = ("Quantity", "sum")
        if "Product" in self.df.columns:
            agg_spec["Purchases"] = ("Product", "count")

        if not agg_spec:
            return pd.DataFrame()

        customer_spend = (
            self.df.groupby("Customer", observed=False)
            .agg(**agg_spec)
            .round(2)
        )

        if "Revenue" in customer_spend.columns:
            high_threshold = float(Config.HIGH_VALUE_CUSTOMER_SPEND)
            mid_threshold = min(1000.0, high_threshold)
            customer_spend["Segment"] = pd.cut(
                customer_spend["Revenue"],
                bins=[-np.inf, mid_threshold, high_threshold, np.inf],
                labels=["Low Value", "Medium Value", "High Value"],
            )

        self.insights["customer_segments"] = customer_spend
        logger.info(
            "Customer segmentation complete | customers=%d",
            len(customer_spend),
        )
        return customer_spend

    def analyze_profitability(self) -> dict[str, Any]:
        """Summarize total revenue, profit, margin, and top products."""
        if self.df.empty or "Revenue" not in self.df.columns:
            return {}

        total_revenue = float(self.df["Revenue"].sum())
        total_profit = (
            float(self.df["Profit"].sum())
            if "Profit" in self.df.columns
            else 0.0
        )
        avg_margin = (
            float(self.df["Profit_Margin"].mean())
            if "Profit_Margin" in self.df.columns
            else 0.0
        )

        top_products: list[dict[str, Any]] = []
        metric_col = "Profit" if "Profit" in self.df.columns else "Revenue"
        if "Product" in self.df.columns:
            grouped = (
                self.df.groupby("Product", observed=False)[metric_col]
                .sum()
                .nlargest(5)
                .reset_index()
            )
            top_products = grouped.to_dict(orient="records")

        profit_analysis: dict[str, Any] = {
            "total_revenue": round(total_revenue, 2),
            "total_profit": round(total_profit, 2),
            "avg_profit_margin": round(avg_margin, 2),
            "high_profit_products": top_products,
        }
        self.insights["profitability"] = profit_analysis
        logger.info(
            "Profitability analysis complete | revenue=%.2f | profit=%.2f",
            total_revenue,
            total_profit,
        )
        return profit_analysis

    def get_summary_report(self) -> str:
        """Build a plain-text summary report."""
        if self.df.empty:
            return "Retail Sales Summary Report\nNo records available."

        total_revenue = (
            float(self.df["Revenue"].sum())
            if "Revenue" in self.df.columns
            else 0.0
        )
        total_profit = (
            float(self.df["Profit"].sum())
            if "Profit" in self.df.columns
            else 0.0
        )
        avg_margin = (
            float(self.df["Profit_Margin"].mean())
            if "Profit_Margin" in self.df.columns
            else 0.0
        )

        lines: list[str] = [
            "Retail Sales Analytics - Summary Report",
            "-" * 44,
            f"Records       : {len(self.df):,}",
            f"Total Revenue : PKR {total_revenue:,.2f}",
            f"Total Profit  : PKR {total_profit:,.2f}",
            f"Avg Margin    : {avg_margin:.2f}%",
        ]

        if {"Product", "Revenue"}.issubset(self.df.columns):
            has_profit = "Profit" in self.df.columns
            grouped = self.df.groupby("Product", observed=False, as_index=False)
            top_products = (
                grouped.agg(Revenue=("Revenue", "sum"), Profit=("Profit", "sum"))
                if has_profit
                else grouped.agg(Revenue=("Revenue", "sum"))
            ).sort_values("Revenue", ascending=False).head(5)

            lines.extend(["", "Top 5 Products (Revenue)"])
            for _, row in top_products.iterrows():
                if has_profit:
                    lines.append(
                        f"  - {row['Product']}: PKR {row['Revenue']:,.0f} "
                        f"(Profit: PKR {row['Profit']:,.0f})"
                    )
                else:
                    lines.append(f"  - {row['Product']}: PKR {row['Revenue']:,.0f}")

        if {"Category", "Revenue"}.issubset(self.df.columns):
            category_rev = (
                self.df.groupby("Category", observed=False)["Revenue"]
                .sum()
                .sort_values(ascending=False)
            )
            lines.extend(["", "Category Revenue"])
            for category, revenue in category_rev.items():
                lines.append(f"  - {category}: PKR {revenue:,.0f}")

        lines.append("-" * 44)
        return "\n".join(lines)
