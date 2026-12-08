from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks" / "01_eda.ipynb"

notebook = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell("""# Rovika Technologies
# Enterprise AI Customer Intelligence & Operations Platform

## Exploratory Data Analysis (EDA)

**Objective:** Analyse customer, sales and support-ticket data to identify data-quality issues, business trends and useful patterns.

**Data provenance:** These are synthetic datasets generated for this technical assessment. They are not real customer records.

**Datasets:**
- Customers
- Sales transactions
- Support tickets
- Customer sales summary
"""))

cells.append(nbf.v4.new_markdown_cell("## 1. Import libraries and configure paths"))

cells.append(nbf.v4.new_code_cell("""from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent

DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports" / "eda"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["figure.figsize"] = (10, 5)
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["axes.labelsize"] = 11
plt.rcParams["figure.dpi"] = 110

print("Project root:", ROOT)
print("Processed data folder:", DATA_DIR)
print("EDA report folder:", REPORT_DIR)
"""))

cells.append(nbf.v4.new_markdown_cell("## 2. Load datasets"))

cells.append(nbf.v4.new_code_cell("""customers = pd.read_csv(DATA_DIR / "customers.csv")
sales = pd.read_excel(DATA_DIR / "sales_transactions.xlsx")
tickets = pd.read_json(DATA_DIR / "support_tickets.json")
customer_sales = pd.read_csv(DATA_DIR / "customer_sales_summary.csv")

datasets = {
    "Customers": customers,
    "Sales transactions": sales,
    "Support tickets": tickets,
    "Customer sales summary": customer_sales,
}

for name, dataframe in datasets.items():
    print(f"{name}: {dataframe.shape[0]:,} rows x {dataframe.shape[1]} columns")
"""))

cells.append(nbf.v4.new_markdown_cell("## 3. Data structure and types"))

cells.append(nbf.v4.new_code_cell("""for name, dataframe in datasets.items():
    print()
    print(f"--- {name} ---")
    display(dataframe.head())

    print("Data types:")
    display(dataframe.dtypes.to_frame("data_type"))
"""))

cells.append(nbf.v4.new_markdown_cell("## 4. Data quality assessment"))

cells.append(nbf.v4.new_code_cell("""quality_rows = []

for name, dataframe in datasets.items():
    quality_rows.append({
        "dataset": name,
        "rows": len(dataframe),
        "columns": len(dataframe.columns),
        "missing_cells": int(dataframe.isna().sum().sum()),
        "duplicate_rows": int(dataframe.duplicated().sum()),
    })

quality_report = pd.DataFrame(quality_rows)

display(quality_report)

quality_report.to_csv(
    REPORT_DIR / "data_quality_report.csv",
    index=False
)
"""))

cells.append(nbf.v4.new_markdown_cell("## 5. Descriptive statistics"))

cells.append(nbf.v4.new_code_cell("""for name, dataframe in datasets.items():
    numeric_columns = dataframe.select_dtypes(
        include=np.number
    ).columns.tolist()

    print()
    print(f"--- {name}: numerical summary ---")

    if numeric_columns:
        display(dataframe[numeric_columns].describe().T)
    else:
        print("No numerical columns found.")

print()
print("Customer categorical summaries")

categorical_columns = customers.select_dtypes(
    include=["object", "category"]
).columns.tolist()

for column in categorical_columns:
    print()
    print(column)
    display(customers[column].value_counts(dropna=False).head(10))
"""))

cells.append(nbf.v4.new_markdown_cell("## 6. Customer analysis"))

cells.append(nbf.v4.new_code_cell("""customers["signup_date"] = pd.to_datetime(
    customers["signup_date"], errors="coerce"
)

customers["last_activity_date"] = pd.to_datetime(
    customers["last_activity_date"], errors="coerce"
)

customers["renewal_date"] = pd.to_datetime(
    customers["renewal_date"], errors="coerce"
)

customer_churn = (
    customers["churned"]
    .astype(str)
    .str.strip()
    .str.lower()
    .isin(["true", "1", "yes"])
)

churn_rate = customer_churn.mean() * 100
average_monthly_fee = customers["monthly_fee"].mean()
average_usage = customers["usage_hours_30d"].mean()

print(f"Customer count: {len(customers):,}")
print(f"Churned customers: {customer_churn.sum():,}")
print(f"Customer churn rate: {churn_rate:.2f}%")
print(f"Average monthly fee: {average_monthly_fee:,.2f}")
print(f"Average usage hours (30 days): {average_usage:.2f}")

print()
print("Customers by plan")

display(
    customers["plan_type"]
    .value_counts(dropna=False)
    .to_frame("customer_count")
)

print()
print("Churn by plan")

churn_by_plan = (
    customers.assign(churn_flag=customer_churn)
    .groupby("plan_type")["churn_flag"]
    .agg(["count", "sum", "mean"])
)

churn_by_plan["churn_rate_pct"] = churn_by_plan["mean"] * 100

display(churn_by_plan)
"""))

cells.append(nbf.v4.new_markdown_cell("## 7. Sales analysis"))

cells.append(nbf.v4.new_code_cell("""sales["transaction_date"] = pd.to_datetime(
    sales["transaction_date"], errors="coerce"
)

total_revenue = sales["total_amount"].sum()
total_transactions = sales["transaction_id"].nunique()
average_transaction_value = sales["total_amount"].mean()

print(f"Total sales records: {len(sales):,}")
print(f"Unique transactions: {total_transactions:,}")
print(f"Total revenue: {total_revenue:,.2f}")
print(f"Average transaction value: {average_transaction_value:,.2f}")

print()
print("Payment status distribution")

display(
    sales["payment_status"]
    .value_counts(dropna=False)
    .to_frame("count")
)

print()
print("Revenue by payment status")

revenue_by_payment = (
    sales.groupby("payment_status")["total_amount"]
    .agg(["count", "sum", "mean"])
)

display(revenue_by_payment)
"""))

cells.append(nbf.v4.new_markdown_cell("## 8. Support-ticket analysis"))

cells.append(nbf.v4.new_code_cell("""tickets["created_at"] = pd.to_datetime(
    tickets["created_at"], errors="coerce"
)

print(f"Total tickets: {len(tickets):,}")
print(
    f"Average resolution hours: "
    f"{tickets['resolution_hours'].mean():.2f}"
)

print()
print("Tickets by category")

display(
    tickets["category"]
    .value_counts(dropna=False)
    .to_frame("ticket_count")
)

print()
print("Tickets by priority")

display(
    tickets["priority"]
    .value_counts(dropna=False)
    .to_frame("ticket_count")
)

print()
print("Tickets by sentiment")

display(
    tickets["sentiment"]
    .value_counts(dropna=False)
    .to_frame("ticket_count")
)

print()
print("Average resolution time by priority")

resolution_by_priority = (
    tickets.groupby("priority")["resolution_hours"]
    .agg(["count", "mean", "median"])
)

display(resolution_by_priority)
"""))

cells.append(nbf.v4.new_markdown_cell("## 9. Customer and sales integration"))

cells.append(nbf.v4.new_code_cell("""customer_analysis = customers.merge(
    customer_sales,
    on="customer_id",
    how="left",
    validate="one_to_one"
)

customer_analysis["total_revenue"] = (
    customer_analysis["total_revenue"].fillna(0)
)

print("Integrated customer records:", len(customer_analysis))

print(
    "Customers with sales:",
    customer_analysis["transaction_count"].notna().sum()
)

print(
    "Customers without sales:",
    customer_analysis["transaction_count"].isna().sum()
)

display(customer_analysis.head())
"""))

cells.append(nbf.v4.new_markdown_cell("""## 10. Visual analysis

The following charts cover the required chart types:

1. Line chart – monthly revenue trend
2. Bar chart – support tickets by category
3. Histogram – customer monthly fee distribution
4. Scatter plot – customer usage versus revenue
5. Box plot – revenue distribution by subscription plan
"""))

cells.append(nbf.v4.new_code_cell("""# Chart 1: Monthly revenue trend (Line chart)

monthly_sales = (
    sales.dropna(subset=["transaction_date"])
    .set_index("transaction_date")["total_amount"]
    .resample("MS")
    .sum()
)

plt.figure()
plt.plot(
    monthly_sales.index,
    monthly_sales.values,
    marker="o"
)

plt.title("Monthly Sales Revenue Trend")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(REPORT_DIR / "01_monthly_revenue_trend.png")
plt.show()
"""))

cells.append(nbf.v4.new_code_cell("""# Chart 2: Tickets by category (Bar chart)

ticket_category_counts = tickets["category"].value_counts()

plt.figure()
ticket_category_counts.plot(kind="bar")

plt.title("Support Tickets by Category")
plt.xlabel("Ticket Category")
plt.ylabel("Number of Tickets")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()

plt.savefig(REPORT_DIR / "02_tickets_by_category.png")
plt.show()
"""))

cells.append(nbf.v4.new_code_cell("""# Chart 3: Monthly fee distribution (Histogram)

monthly_fees = customers["monthly_fee"].dropna()

plt.figure()
plt.hist(
    monthly_fees,
    bins=20,
    edgecolor="black"
)

plt.title("Customer Monthly Fee Distribution")
plt.xlabel("Monthly Fee")
plt.ylabel("Number of Customers")
plt.tight_layout()

plt.savefig(REPORT_DIR / "03_monthly_fee_distribution.png")
plt.show()
"""))

cells.append(nbf.v4.new_code_cell("""# Chart 4: Usage versus revenue (Scatter plot)

scatter_data = customer_analysis.dropna(
    subset=["usage_hours_30d", "total_revenue"]
)

plt.figure()
plt.scatter(
    scatter_data["usage_hours_30d"],
    scatter_data["total_revenue"],
    alpha=0.6
)

plt.title("Customer Usage Hours vs Total Revenue")
plt.xlabel("Usage Hours in Last 30 Days")
plt.ylabel("Total Revenue")
plt.tight_layout()

plt.savefig(REPORT_DIR / "04_usage_vs_revenue.png")
plt.show()
"""))

cells.append(nbf.v4.new_code_cell("""# Chart 5: Revenue by subscription plan (Box plot)

grouped_plans = list(
    customer_analysis.groupby("plan_type")
)

box_data = [
    group["total_revenue"].dropna().values
    for _, group in grouped_plans
]

plan_labels = [
    str(plan)
    for plan, _ in grouped_plans
]

plt.figure()
plt.boxplot(
    box_data,
    tick_labels=plan_labels
)

plt.title("Customer Revenue Distribution by Subscription Plan")
plt.xlabel("Subscription Plan")
plt.ylabel("Total Revenue")
plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig(REPORT_DIR / "05_revenue_by_plan.png")
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("## 11. Correlation analysis"))

cells.append(nbf.v4.new_code_cell("""correlation_columns = [
    "monthly_fee",
    "seats_purchased",
    "seats_active",
    "usage_hours_30d",
    "payment_delays_90d",
    "support_tickets_90d",
]

correlation_matrix = customers[
    correlation_columns
].corr(numeric_only=True)

display(correlation_matrix)

plt.figure(figsize=(9, 6))

image = plt.imshow(
    correlation_matrix,
    cmap="coolwarm",
    aspect="auto",
    vmin=-1,
    vmax=1
)

plt.colorbar(image, label="Correlation")

plt.xticks(
    range(len(correlation_columns)),
    correlation_columns,
    rotation=45,
    ha="right"
)

plt.yticks(
    range(len(correlation_columns)),
    correlation_columns
)

plt.title("Customer Feature Correlation Matrix")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "06_customer_correlation_matrix.png"
)

plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("## 12. Exploratory summary report"))

cells.append(nbf.v4.new_code_cell("""summary_lines = [
    "# Rovika Technologies - EDA Summary",
    "",
    "## Data provenance",
    "All datasets are synthetic and generated for this technical assessment.",
    "",
    "## Dataset overview",
]

for name, dataframe in datasets.items():
    summary_lines.append(
        f"- {name}: {len(dataframe):,} rows and "
        f"{len(dataframe.columns)} columns."
    )

summary_lines.extend([
    "",
    "## Data quality",
    (
        f"- Total missing cells across the four datasets: "
        f"{quality_report['missing_cells'].sum():,}."
    ),
    (
        f"- Total duplicate rows across the four datasets: "
        f"{quality_report['duplicate_rows'].sum():,}."
    ),
    "",
    "## Customer insights",
    f"- Customer churn rate: {churn_rate:.2f}%.",
    f"- Average monthly fee: {average_monthly_fee:,.2f}.",
    f"- Average usage hours in the last 30 days: {average_usage:.2f}.",
    "",
    "## Sales insights",
    f"- Total sales revenue: {total_revenue:,.2f}.",
    f"- Unique transactions: {total_transactions:,}.",
    (
        f"- Average transaction value: "
        f"{average_transaction_value:,.2f}."
    ),
    "",
    "## Support insights",
    f"- Total support tickets: {len(tickets):,}.",
    (
        f"- Average resolution time: "
        f"{tickets['resolution_hours'].mean():.2f} hours."
    ),
    "",
    "## Notes",
    "- These are exploratory observations, not causal conclusions.",
    "- Further validation is required before predictive modelling.",
    "- Churn modelling must use only information available at prediction time.",
])

summary_text = "\\n".join(summary_lines)

print(summary_text)

(REPORT_DIR / "eda_summary_report.md").write_text(
    summary_text,
    encoding="utf-8"
)

print()
print("EDA summary report saved.")
"""))

cells.append(nbf.v4.new_markdown_cell("""## 13. Export notebook to Python script

After executing and reviewing the notebook, run this command from the project root:

`jupyter nbconvert --to script notebooks/01_eda.ipynb --output 01_eda --output-dir scripts`

The exported script will be saved as `scripts/01_eda.py`.
"""))

notebook.cells = cells

notebook.metadata = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "name": "python",
        "version": "3.12.9",
    },
}

nbf.validate(notebook)

NOTEBOOK_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

nbf.write(notebook, NOTEBOOK_PATH)

print(f"Notebook created: {NOTEBOOK_PATH}")
print(f"Total cells: {len(notebook.cells)}")