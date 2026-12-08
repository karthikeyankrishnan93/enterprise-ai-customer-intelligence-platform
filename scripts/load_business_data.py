from pathlib import Path
from decimal import Decimal
import asyncio
import pandas as pd

from sqlalchemy import select, func
from rovika.database.database import AsyncSessionLocal
from rovika.database.models import Customer, Product, SalesTransaction


BASE = Path("data/processed")


def clean(value):
    if pd.isna(value):
        return None
    return value


def as_date(value):
    value = clean(value)
    return pd.to_datetime(value, errors="raise").date() if value is not None else None


def as_decimal(value):
    value = clean(value)
    return Decimal(str(value)) if value is not None else None


def as_bool(value, default=False):
    value = clean(value)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


async def main():
    customers_df = pd.read_csv(BASE / "customers.csv")
    products_df = pd.read_csv(BASE / "products.csv")
    sales_df = pd.read_excel(BASE / "sales_transactions.xlsx")

    customer_rows = []
    for row in customers_df.to_dict("records"):
        customer_rows.append({
            "customer_id": str(row["customer_id"]),
            "company_name": str(row["company_name"]),
            "industry": clean(row.get("industry")),
            "region": clean(row.get("region")),
            "country": clean(row.get("country")),
            "signup_date": as_date(row.get("signup_date")),
            "plan_type": clean(row.get("plan_type")),
            "contract_type": clean(row.get("contract_type")),
            "employee_count": clean(row.get("employee_count")),
            "monthly_fee": as_decimal(row.get("monthly_fee")),
            "seats_purchased": clean(row.get("seats_purchased")),
            "seats_active": clean(row.get("seats_active")),
            "usage_hours_30d": as_decimal(row.get("usage_hours_30d")),
            "payment_delays_90d": clean(row.get("payment_delays_90d")),
            "support_tickets_90d": clean(row.get("support_tickets_90d")),
            "last_activity_date": as_date(row.get("last_activity_date")),
            "renewal_date": as_date(row.get("renewal_date")),
            "churned": as_bool(row.get("churned"), False),
        })

    product_rows = []
    for row in products_df.to_dict("records"):
        product_rows.append({
            "product_id": str(row["product_id"]),
            "product_name": str(row["product_name"]),
            "category": clean(row.get("category")),
            "unit_price": as_decimal(row["unit_price"]),
            "is_active": as_bool(row.get("is_active"), True),
        })

    sales_rows = []
    for row in sales_df.to_dict("records"):
        sales_rows.append({
            "transaction_id": str(row["transaction_id"]),
            "customer_id": str(row["customer_id"]),
            "product_id": str(row["product_id"]),
            "transaction_date": as_date(row["transaction_date"]),
            "quantity": int(row["quantity"]),
            "unit_price": as_decimal(row["unit_price"]),
            "discount_pct": as_decimal(row.get("discount_pct")) or Decimal("0"),
            "total_amount": as_decimal(row["total_amount"]),
            "payment_status": clean(row.get("payment_status")),
        })

    customer_ids = {r["customer_id"] for r in customer_rows}
    product_ids = {r["product_id"] for r in product_rows}

    invalid_customers = [
        r["transaction_id"] for r in sales_rows
        if r["customer_id"] not in customer_ids
    ]
    invalid_products = [
        r["transaction_id"] for r in sales_rows
        if r["product_id"] not in product_ids
    ]
    invalid_discounts = [
        r["transaction_id"] for r in sales_rows
        if not Decimal("0") <= r["discount_pct"] <= Decimal("1")
    ]

    if invalid_customers or invalid_products or invalid_discounts:
        raise ValueError(
            "Pre-insert validation failed: "
            f"missing customers={len(invalid_customers)}, "
            f"missing products={len(invalid_products)}, "
            f"invalid discounts={len(invalid_discounts)}"
        )

    async with AsyncSessionLocal() as session:
        async with session.begin():
            existing_products = set((await session.scalars(
                select(Product.product_id)
            )).all())

            existing_customers = set((await session.scalars(
                select(Customer.customer_id)
            )).all())

            existing_sales = set((await session.scalars(
                select(SalesTransaction.transaction_id)
            )).all())

            new_products = [
                Product(**r) for r in product_rows
                if r["product_id"] not in existing_products
            ]
            session.add_all(new_products)
            await session.flush()

            new_customers = [
                Customer(**r) for r in customer_rows
                if r["customer_id"] not in existing_customers
            ]
            session.add_all(new_customers)
            await session.flush()

            new_sales = [
                SalesTransaction(**r) for r in sales_rows
                if r["transaction_id"] not in existing_sales
            ]
            session.add_all(new_sales)
            await session.flush()

            print("Inserted products:", len(new_products))
            print("Inserted customers:", len(new_customers))
            print("Inserted sales:", len(new_sales))

    async with AsyncSessionLocal() as session:
        print("\n=== DATABASE COUNTS AFTER LOAD ===")
        for model in (Product, Customer, SalesTransaction):
            count = await session.scalar(
                select(func.count()).select_from(model)
            )
            print(f"{model.__tablename__}: {count}")


if __name__ == "__main__":
    asyncio.run(main())

