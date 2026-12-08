import asyncio
import logging
from rovika.core.config import get_settings
from rovika.document_analysis.llm_client import (
    GroqLLMClient,
    LLMClientError,
)

logging.basicConfig(level=logging.INFO)

async def main():
    settings = get_settings()

    client = GroqLLMClient(
        api_key=settings.groq_api_key.get_secret_value(),
        model=settings.groq_model,
    )

    try:
        response = await client.generate(
            system_prompt=(
                "You are a helpful assistant. "
                "Return valid JSON only."
            ),
            user_prompt='Return this JSON: {"status": "connected"}',
            temperature=0.2,
            top_p=0.9,
            max_tokens=100,
        )

        print("Groq API response:", response)
        print("Groq API connection test completed.")

    except LLMClientError as exc:
        print("Groq API test failed:", str(exc))

    finally:
        await client.close()

if __name__ == "__main__":
    asyncio.run(main())