import asyncio
from sqlalchemy import text
from src.rovika.database.database import engine


async def main():
    try:
        async with engine.connect() as connection:
            result = await connection.execute(text("SELECT version()"))
            print("POSTGRESQL CONNECTION: SUCCESS")
            print("DATABASE:", result.scalar()[:100])

    except Exception as exc:
        print("POSTGRESQL CONNECTION: FAILED")
        print("ERROR:", str(exc))

    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())