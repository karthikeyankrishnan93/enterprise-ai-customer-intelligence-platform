"""Enrich customer records with country information."""

import logging
import pandas as pd
import requests

logger = logging.getLogger(__name__)

COUNTRY_API_URL = "https://api.worldbank.org/v2/country"

class CountryEnricher:
    """Retrieve country details from the World Bank API."""

    def __init__(self, timeout: int = 10):
        if timeout <= 0:
            raise ValueError("Timeout must be greater than zero.")

        self.timeout = timeout
        self.session = requests.Session()
        self.cache = {}

    def fetch_country_details(self, country: str) -> dict:
        """Fetch country details by matching its name."""
        if not isinstance(country, str) or not country.strip():
            raise ValueError("Country name cannot be empty.")

        country = country.strip()

        if country in self.cache:
            return self.cache[country].copy()

        try:
            response = self.session.get(
                COUNTRY_API_URL,
                params={
                    "format": "json",
                    "per_page": 400,
                },
                timeout=self.timeout,
            )

            response.raise_for_status()
            payload = response.json()

            if (
                not isinstance(payload, list)
                or len(payload) < 2
                or not isinstance(payload[1], list)
            ):
                raise ValueError("Invalid World Bank API response.")

            records = payload[1]

            record = next(
                (
                    item
                    for item in records
                    if isinstance(item, dict)
                    and item.get("name", "").casefold()
                    == country.casefold()
                ),
                None,
            )

            if record is None:
                raise ValueError(
                    f"No country details found for: {country}"
                )

            region = record.get("region") or {}
            income_level = record.get("incomeLevel") or {}
            lending_type = record.get("lendingType") or {}

            details = {
                "country_api_name": record.get("name"),
                "capital": record.get("capitalCity"),
                "country_region": region.get("value"),
                "country_income_level": income_level.get("value"),
                "country_lending_type": lending_type.get("value"),
                "country_latitude": record.get("latitude"),
                "country_longitude": record.get("longitude"),
            }

            self.cache[country] = details

            logger.info(
                "Retrieved country details for %s",
                country,
            )

            return details.copy()

        except requests.exceptions.Timeout:
            logger.exception(
                "World Bank API request timed out for %s",
                country,
            )
            raise

        except requests.exceptions.HTTPError:
            logger.exception(
                "World Bank API returned an HTTP error for %s",
                country,
            )
            raise

        except requests.exceptions.RequestException:
            logger.exception(
                "World Bank API request failed for %s",
                country,
            )
            raise

        except (ValueError, KeyError, TypeError):
            logger.exception(
                "Invalid World Bank API response for %s",
                country,
            )
            raise

    def enrich_customers(
        self,
        customers: pd.DataFrame,
    ) -> pd.DataFrame:
        """Add country information to customer records."""
        if "country" not in customers.columns:
            raise ValueError(
                "Customer dataset must contain a country column."
            )

        enriched = customers.copy()
        country_details = {}

        countries = enriched["country"].dropna().unique()

        for country in countries:
            country_details[country] = (
                self.fetch_country_details(country)
            )

        columns = [
            "country_api_name",
            "capital",
            "country_region",
            "country_income_level",
            "country_lending_type",
            "country_latitude",
            "country_longitude",
        ]

        for column in columns:
            enriched[column] = enriched["country"].map(
                lambda country: (
                    country_details.get(country, {}).get(column)
                    if pd.notna(country)
                    else None
                )
            )

        return enriched

    def close(self) -> None:
        """Close the HTTP session."""
        self.session.close()