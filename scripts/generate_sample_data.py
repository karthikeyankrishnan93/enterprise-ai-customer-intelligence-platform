"""Generate sample customer, product, sales and support data."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

RANDOM_SEED = 42
CUSTOMER_COUNT = 500
PRODUCT_COUNT = 25
SALES_COUNT = 2500
TICKET_COUNT = 800

rng = np.random.default_rng(RANDOM_SEED)

def create_products() -> pd.DataFrame:
    """Create the product catalogue."""

    categories = [
        "Analytics",
        "Automation",
        "Security",
        "Integration",
        "Productivity",
    ]

    products = []

    for index in range(1, PRODUCT_COUNT + 1):
        products.append(
            {
                "product_id": f"PROD{index:03d}",
                "product_name": f"Rovika Product {index:02d}",
                "category": categories[(index - 1) % len(categories)],
                "unit_price": round(
                    float(rng.uniform(50, 1500)), 2
                ),
                "is_active": bool(rng.choice([True, False], p=[0.9, 0.1])),
            }
        )

    return pd.DataFrame(products)

def create_customers() -> pd.DataFrame:
    """Create customer records with a synthetic churn label."""

    industries = [
        "Manufacturing",
        "Healthcare",
        "Retail",
        "Information Technology",
        "Logistics",
        "Education",
        "Finance",
        "Telecommunications",
    ]

    regions = ["North", "South", "East", "West"]

    plans = {
        "Starter": 99,
        "Professional": 299,
        "Business": 699,
        "Enterprise": 1499,
    }

    contract_types = ["Monthly", "Quarterly", "Annual"]

    customers = []

    for index in range(1, CUSTOMER_COUNT + 1):
        signup_date = (
            pd.Timestamp("2023-01-01")
            + pd.Timedelta(days=int(rng.integers(0, 1000)))
        )

        inactivity_days = min(
            int(rng.integers(0, 181)),
            (pd.Timestamp("2026-10-31") - signup_date).days,
        )

        last_activity_date = (
            pd.Timestamp("2026-10-31")
            - pd.Timedelta(days=inactivity_days)
        )

        plan = str(rng.choice(list(plans.keys())))
        monthly_fee = plans[plan]

        employee_count = int(rng.integers(10, 5000))
        seats_purchased = int(rng.integers(5, 301))
        seats_active = int(
            rng.integers(1, seats_purchased + 1)
        )

        usage_hours = round(
            float(rng.uniform(2, 180)), 2
        )

        payment_delays = int(rng.integers(0, 7))
        support_tickets = int(rng.integers(0, 11))

        churn_score = (
            -2.5
            + (payment_delays * 0.35)
            + (support_tickets * 0.12)
            + (inactivity_days * 0.012)
            - (usage_hours * 0.025)
        )

        churn_probability = 1 / (
            1 + np.exp(-churn_score)
        )

        churned = int(
            rng.random() < churn_probability
        )

        customers.append(
            {
                "customer_id": f"CUST{index:04d}",
                "company_name": f"Business Client {index:04d}",
                "industry": str(rng.choice(industries)),
                "region": str(rng.choice(regions)),
                "country": "India",
                "signup_date": signup_date.strftime("%Y-%m-%d"),
                "plan_type": plan,
                "contract_type": str(
                    rng.choice(contract_types)
                ),
                "employee_count": employee_count,
                "monthly_fee": monthly_fee,
                "seats_purchased": seats_purchased,
                "seats_active": seats_active,
                "usage_hours_30d": usage_hours,
                "payment_delays_90d": payment_delays,
                "support_tickets_90d": support_tickets,
                "last_activity_date": (
                    last_activity_date.strftime("%Y-%m-%d")
                ),
                "renewal_date": (
                    signup_date + pd.DateOffset(months=12)
                ).strftime("%Y-%m-%d"),
                "churned": churned,
            }
        )

    return pd.DataFrame(customers)

def create_sales(
    customers: pd.DataFrame,
    products: pd.DataFrame,
) -> pd.DataFrame:
    """Create sales transactions linked to customers and products."""

    sales = []

    for index in range(1, SALES_COUNT + 1):
        customer = customers.iloc[
            int(rng.integers(0, len(customers)))
        ]

        product = products.iloc[
            int(rng.integers(0, len(products)))
        ]

        signup_date = pd.to_datetime(
            customer["signup_date"]
        )

        start_date = max(
            signup_date,
            pd.Timestamp("2024-01-01"),
        )

        end_date = pd.Timestamp("2026-10-31")

        date_range_days = max(
            1, (end_date - start_date).days
        )

        transaction_date = (
            start_date
            + pd.Timedelta(
                days=int(rng.integers(0, date_range_days + 1))
            )
        )

        quantity = int(rng.integers(1, 21))
        unit_price = float(product["unit_price"])
        discount = round(
            float(rng.uniform(0, 0.25)), 2
        )

        total_amount = round(
            quantity * unit_price * (1 - discount), 2
        )

        sales.append(
            {
                "transaction_id": f"TXN{index:06d}",
                "customer_id": customer["customer_id"],
                "product_id": product["product_id"],
                "transaction_date": (
                    transaction_date.strftime("%Y-%m-%d")
                ),
                "quantity": quantity,
                "unit_price": unit_price,
                "discount_pct": discount,
                "total_amount": total_amount,
                "payment_status": str(
                    rng.choice(
                        ["Paid", "Pending", "Failed"],
                        p=[0.82, 0.13, 0.05],
                    )
                ),
            }
        )

    return pd.DataFrame(sales)

def create_support_tickets(
    customers: pd.DataFrame,
) -> list[dict]:
    """Create labelled support tickets for NLP tasks."""

    categories = {
        "Technical": [
            "The application is showing an unexpected error.",
            "The dashboard is not loading correctly.",
            "We are experiencing a system integration issue.",
        ],
        "Billing": [
            "There is an issue with our latest invoice.",
            "We need clarification about the subscription charge.",
            "Our payment status has not been updated.",
        ],
        "Account": [
            "We cannot access our company account.",
            "Please help us update account permissions.",
            "Our account settings need correction.",
        ],
        "Feature Request": [
            "We would like an additional reporting feature.",
            "Please consider adding a custom dashboard.",
            "We need an option to automate this workflow.",
        ],
        "General": [
            "We need information about your services.",
            "Please help us understand this feature.",
            "We have a general product-related question.",
        ],
    }

    tickets = []

    for index in range(1, TICKET_COUNT + 1):
        customer = customers.iloc[
            int(rng.integers(0, len(customers)))
        ]

        category = str(rng.choice(list(categories.keys())))

        priority = str(
            rng.choice(
                ["Low", "Medium", "High", "Critical"],
                p=[0.2, 0.4, 0.3, 0.1],
            )
        )

        sentiment = str(
            rng.choice(
                ["Positive", "Neutral", "Negative"],
                p=[0.2, 0.4, 0.4],
            )
        )

        intent = str(
            rng.choice(
                [
                    "Complaint",
                    "Question",
                    "Request",
                    "Incident",
                ]
            )
        )

        signup_date = pd.to_datetime(
            customer["signup_date"]
        )

        start_date = max(
            signup_date,
            pd.Timestamp("2024-01-01"),
        )

        end_date = pd.Timestamp("2026-10-31")

        date_range_days = max(
            1, (end_date - start_date).days
        )

        created_at = (
            start_date
            + pd.Timedelta(
                days=int(rng.integers(0, date_range_days + 1))
            )
        )

        description = str(
            rng.choice(categories[category])
        )

        resolution_hours = round(
            float(rng.uniform(0.5, 96)), 2
        )

        tickets.append(
            {
                "ticket_id": f"TKT{index:05d}",
                "customer_id": customer["customer_id"],
                "created_at": created_at.isoformat(),
                "subject": f"{category} support request",
                "description": description,
                "category": category,
                "priority": priority,
                "sentiment": sentiment,
                "intent": intent,
                "status": str(
                    rng.choice(
                        ["Open", "In Progress", "Resolved"],
                        p=[0.15, 0.25, 0.60],
                    )
                ),
                "resolution_hours": resolution_hours,
            }
        )

    return tickets

def add_data_quality_issues(
    customers: pd.DataFrame,
    sales: pd.DataFrame,
    tickets: list[dict],
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """
    Add controlled raw-data issues for cleaning exercises.

    These issues are intentional and must be handled
    in the later data-cleaning module.
    """

    customers = customers.copy()
    sales = sales.copy()
    tickets = [dict(ticket) for ticket in tickets]

    customers.loc[5, "industry"] = None
    customers.loc[12, "region"] = None

    customers.loc[20, "employee_count"] = "unknown"

    customers.loc[25, "signup_date"] = "not-a-date"

    customers = pd.concat(
        [customers, customers.iloc[[0]]],
        ignore_index=True,
    )

    sales.loc[10, "discount_pct"] = np.nan

    sales.loc[15, "quantity"] = "unknown"

    sales.loc[20, "transaction_date"] = "invalid-date"

    sales = pd.concat(
        [sales, sales.iloc[[0]]],
        ignore_index=True,
    )

    tickets[10]["priority"] = None

    tickets.append(dict(tickets[0]))

    return customers, sales, tickets

def main() -> None:
    """Generate all raw business datasets."""

    RAW_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Generating Rovika synthetic datasets...")

    products = create_products()
    customers = create_customers()
    sales = create_sales(customers, products)
    tickets = create_support_tickets(customers)

    customers, sales, tickets = add_data_quality_issues(
        customers,
        sales,
        tickets,
    )

    customers.to_csv(
        RAW_DATA_DIR / "customers.csv",
        index=False,
    )

    products.to_csv(
        RAW_DATA_DIR / "products.csv",
        index=False,
    )

    sales.to_excel(
        RAW_DATA_DIR / "sales_transactions.xlsx",
        index=False,
        sheet_name="Transactions",
    )

    with open(
        RAW_DATA_DIR / "support_tickets.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            tickets,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\nDATASET GENERATION COMPLETED")
    print("--------------------------------")
    print(f"Customers: {len(customers)}")
    print(f"Products: {len(products)}")
    print(f"Sales transactions: {len(sales)}")
    print(f"Support tickets: {len(tickets)}")
    print(f"\nOutput folder: {RAW_DATA_DIR}")
    print("\nGenerated files:")

    for file_path in sorted(RAW_DATA_DIR.iterdir()):
        if file_path.is_file():
            print(
                f"{file_path.name} "
                f"({file_path.stat().st_size:,} bytes)"
            )

if __name__ == "__main__":
    main()