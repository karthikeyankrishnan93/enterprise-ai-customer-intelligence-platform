import asyncio
from sqlalchemy import text
from rovika.database.database import engine

async def main():
    try:
        async with engine.connect() as connection:
            result = await connection.execute(
                text("""
                    SELECT tablename
                    FROM pg_tables
                    WHERE schemaname = 'public'
                    ORDER BY tablename
                """)
            )

            print("\n========== DATABASE TABLES ==========")

            tables = result.fetchall()

            for table in tables:
                print(table[0])

            print(f"\nTOTAL TABLES: {len(tables)}")

    finally:
        await engine.dispose()

if __name__ == "__main__":
    asyncio.run(main(), loop_factory=asyncio.SelectorEventLoop)
