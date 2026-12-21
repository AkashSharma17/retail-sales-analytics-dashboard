"""Matplotlib charts for retail sales, trends, customers, and margins."""

import logging
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd
import seaborn as sns

from src.config import Config

logger = logging.getLogger(__name__)


def format_pkr(value: float, _pos: int | None = None) -> str:
    """Format PKR amounts with compact K/M/B suffixes."""
    amount = float(value)
    sign = "-" if amount < 0 else ""
    magnitude = abs(amount)

    if magnitude >= 1_000_000_000:
        return f"{sign}Rs. {magnitude / 1_000_000_000:.2f}B"
    if magnitude >= 1_000_000:
        return f"{sign}Rs. {magnitude / 1_000_000:.2f}M"
    if magnitude >= 1_000:
        return f"{sign}Rs. {magnitude / 1_000:.2f}K"
    return f"{sign}Rs. {magnitude:,.2f}"


class Visualizer:
    """Generate and save pipeline charts."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.df: pd.DataFrame = df.copy() if df is not None else pd.DataFrame()
        sns.set_style("whitegrid")

        # Set font options after seaborn style so they are not reset.
        mpl.rcParams["font.family"] = "DejaVu Sans"
        plt.rcParams["axes.unicode_minus"] = False
        plt.rcParams["figure.dpi"] = Config.PLOT_DPI

        logger.info("Visualizer initialized | rows=%d", len(self.df))

    def _color(self, index: int) -> str:
        colors = Config.COLORS
        return colors[index % len(colors)] if colors else "#1f77b4"

    def _save_and_close(self, filepath: Path) -> None:
        filepath.parent.mkdir(parents=True, exist_ok=True)
        plt.tight_layout()
        plt.savefig(filepath, dpi=Config.PLOT_DPI, bbox_inches="tight")
        logger.info("Saved %s", filepath.name)
        plt.close()

    def plot_sales_by_category(self) -> None:
        """Create total revenue bar chart by category."""
        if self.df.empty or not {"Category", "Revenue"}.issubset(self.df.columns):
            return

        category_sales = (
            self.df.groupby("Category", observed=False)["Revenue"]
            .sum()
            .sort_values(ascending=False)
        )
        if category_sales.empty:
            return

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        bars = ax.bar(
            range(len(category_sales)),
            category_sales.values,
            color=self._color(0),
            alpha=0.85,
        )
        ax.set_title("Total Revenue by Category", fontsize=14, fontweight="bold")
        ax.set_xlabel("Category", fontsize=12)
        ax.set_ylabel("Revenue (PKR)", fontsize=12)
        ax.set_xticks(range(len(category_sales)))
        ax.set_xticklabels(category_sales.index, rotation=45, ha="right")
        ax.yaxis.set_major_formatter(FuncFormatter(format_pkr))

        max_val = float(category_sales.max())
        pad = max_val * 0.02 if max_val else 0.0
        for bar, value in zip(bars, category_sales.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + pad,
                format_pkr(value),
                ha="center",
                va="bottom",
                fontsize=9,
            )

        self._save_and_close(Config.VISUALIZATIONS_DIR / "sales_by_category.png")

    def plot_monthly_trends(self) -> None:
        """Create monthly revenue trend chart."""
        if self.df.empty or not {"Month", "Revenue"}.issubset(self.df.columns):
            return

        monthly_data = (
            self.df.groupby("Month", observed=False)["Revenue"]
            .sum()
            .sort_index()
        )
        if monthly_data.empty:
            return

        fig, ax = plt.subplots(figsize=(14, 6))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        positions = range(len(monthly_data))
        color = self._color(1)
        ax.plot(
            positions,
            monthly_data.values,
            marker="o",
            linewidth=2,
            markersize=7,
            color=color,
        )
        ax.fill_between(positions, monthly_data.values, alpha=0.25, color=color)

        ax.set_title("Monthly Revenue Trends", fontsize=14, fontweight="bold")
        ax.set_xlabel("Month", fontsize=12)
        ax.set_ylabel("Revenue (PKR)", fontsize=12)
        ax.set_xticks(list(positions))
        ax.set_xticklabels([str(m) for m in monthly_data.index], rotation=45, ha="right")
        ax.yaxis.set_major_formatter(FuncFormatter(format_pkr))
        ax.grid(True, alpha=0.3)

        self._save_and_close(Config.VISUALIZATIONS_DIR / "monthly_trends.png")

    def plot_customer_analysis(self) -> None:
        """Create horizontal bar chart for top 10 customers by revenue."""
        if self.df.empty or not {"Customer", "Revenue"}.issubset(self.df.columns):
            return

        customer_data = (
            self.df.groupby("Customer", observed=False)["Revenue"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
            .iloc[::-1]
        )
        if customer_data.empty:
            return

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        bars = ax.barh(
            range(len(customer_data)),
            customer_data.values,
            color=self._color(2),
            alpha=0.85,
        )
        ax.set_title("Top 10 Customers by Revenue", fontsize=14, fontweight="bold")
        ax.set_xlabel("Revenue (PKR)", fontsize=12)
        ax.set_ylabel("Customer", fontsize=12)
        ax.set_yticks(range(len(customer_data)))
        ax.set_yticklabels(customer_data.index)
        ax.xaxis.set_major_formatter(FuncFormatter(format_pkr))

        max_val = float(customer_data.max())
        pad = max_val * 0.015 if max_val else 0.0
        for bar, value in zip(bars, customer_data.values):
            ax.text(
                value + pad,
                bar.get_y() + bar.get_height() / 2,
                format_pkr(value),
                va="center",
                fontsize=9,
            )

        self._save_and_close(Config.VISUALIZATIONS_DIR / "customer_analysis.png")

    def plot_profit_analysis(self) -> None:
        """Create profit margin histogram."""
        if self.df.empty or "Profit_Margin" not in self.df.columns:
            return

        margins = self.df["Profit_Margin"].dropna()
        if margins.empty:
            return

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.hist(
            margins,
            bins=30,
            color=self._color(3),
            alpha=0.75,
            edgecolor="black",
        )
        ax.set_title("Profit Margin Distribution", fontsize=14, fontweight="bold")
        ax.set_xlabel("Profit Margin (%)", fontsize=12)
        ax.set_ylabel("Records", fontsize=12)

        mean_margin = float(margins.mean())
        ax.axvline(
            mean_margin,
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"Mean: {mean_margin:.2f}%",
        )
        ax.legend()
        ax.grid(True, alpha=0.3)

        self._save_and_close(Config.VISUALIZATIONS_DIR / "profit_analysis.png")
