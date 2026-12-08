"""Temporary async PostgreSQL connectivity smoke test.

This test uses Windows SelectorEventLoop for Psycopg async compatibility.
"""

import asyncio

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from rovika.database.database import engine

async def main() -> None:
    """Verify asynchronous PostgreSQL connectivity."""

    try:
        async with engine.connect() as connection:
            result = await connection.execute(
                text(
                    """
                    SELECT
                        current_database(),
                        current_user,
                        version()
                    """
                )
            )

            database_name, database_user, version = result.one()

            print("\n========== DATABASE CONNECTION TEST ==========")
            print("ASYNC DATABASE CONNECTION: SUCCESS")
            print(f"DATABASE: {database_name}")
            print(f"DATABASE USER: {database_user}")
            print(f"POSTGRES VERSION: {version.split(',')[0]}")
            print("===============================================\n")

    except SQLAlchemyError as error:
        print("\n========== DATABASE CONNECTION TEST ==========")
        print("ASYNC DATABASE CONNECTION: FAILED")
        print(f"ERROR TYPE: {type(error).__name__}")
        print(f"ERROR DETAILS: {error}")
        print("===============================================\n")

    finally:
        await engine.dispose()

if __name__ == "__main__":
    asyncio.run(
        main(),
        loop_factory=asyncio.SelectorEventLoop,
    )