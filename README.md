# Retail Sales Analytics Dashboard

Modular Python pipeline for cleaning, enriching, analyzing, and visualizing retail sales records (`retail_sales_5000.csv`), with console/file logging and a text summary report.

## Overview

Automates the core retail analytics workflow:

- Revenue and profit breakdown by category
- Monthly sales trends
- Customer spend segmentation (Low, Medium, High)
- Profit margin distribution and top products

## Stack

| Tool | Role |
|------|------|
| Python 3.10+ | Runtime |
| Pandas | Data manipulation and aggregations |
| NumPy | Numerical helpers |
| Matplotlib | Chart rendering |
| Seaborn | Chart styling |

## Quick Start

```bash
git clone <your-repo-url>
cd retail-sales-analytics-dashboard

python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows

pip install -r requirements.txt
