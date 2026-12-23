# Retail Sales Analytics Dashboard

A Python and Tableau project that turns 4,988 retail orders from 2024–2025 into a clear picture of sales, profit and customer spending.

## Dashboard

[View the live dashboard](https://public.tableau.com/views/RetailSalesPerformance_17979579770380/Retail_Sales_Overview)

![Revenue view](dashboard/revenue-view.png)
![Profit view](dashboard/profit-view.png)

## Key numbers

| Orders | Revenue | Profit | Profit margin |
|--------|---------|--------|---------------|
| 4,988 | PKR 246.1M | PKR 110.1M | 44.7% |

- Electronics brings in the most revenue, about 44% of the total.
- Stationery is the smallest category but has the highest margin, 46.9%.

## What it does

- Cleans the raw sales data and calculates revenue, profit and margin
- Breaks down revenue and profit by category
- Tracks monthly sales trends
- Groups customers into low, medium and high spenders
- Shows top products and how profit margins are spread
- Saves a short text summary and logs each run

## Built with

Python, Pandas, NumPy, Matplotlib, Seaborn and Tableau Public

## Run it yourself

You'll need Python 3.10 or newer.

```bash
git clone https://github.com/AkashSharma17/retail-sales-analytics-dashboard.git
cd retail-sales-analytics-dashboard

python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt
python3 main.py
```

The raw data is in `data/raw/retail_sales_data.csv`, and the processed file is saved to `data/processed/processed_sales.csv`.
