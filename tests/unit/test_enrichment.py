"""Unit tests for World Bank country data enrichment."""

from unittest.mock import Mock
import pandas as pd
import pytest
import requests
from rovika.ingestion.enrichment import CountryEnricher

@pytest.fixture
def enricher():
    instance = CountryEnricher(timeout=5)
    yield instance
    instance.close()

@pytest.fixture
def india_api_response():
    return [
        {"page": 1, "pages": 1, "per_page": "50", "total": 1},
        [
            {
                "id": "IND",
                "iso2Code": "IN",
                "name": "India",
                "region": {"value": "South Asia"},
                "incomeLevel": {"value": "Lower middle income"},
                "lendingType": {"value": "IBRD"},
                "capitalCity": "New Delhi",
                "longitude": "77.225",
                "latitude": "28.6353",
            }
        ],
    ]

def test_invalid_timeout():
    with pytest.raises(ValueError, match="Timeout"):
        CountryEnricher(timeout=0)

def test_empty_country_name_raises_error(enricher):
    with pytest.raises(ValueError, match="cannot be empty"):
        enricher.fetch_country_details("")

def test_fetch_country_details_success(
    enricher,
    india_api_response,
):
    response = Mock()
    response.json.return_value = india_api_response
    response.raise_for_status.return_value = None

    enricher.session.get = Mock(return_value=response)

    result = enricher.fetch_country_details("India")

    assert result["country_api_name"] == "India"
    assert result["capital"] == "New Delhi"
    assert result["country_region"] == "South Asia"
    assert result["country_income_level"] == "Lower middle income"
    assert result["country_lending_type"] == "IBRD"
    assert result["country_latitude"] == "28.6353"
    assert result["country_longitude"] == "77.225"

    enricher.session.get.assert_called_once()

def test_fetch_country_details_uses_cache(
    enricher,
    india_api_response,
):
    response = Mock()
    response.json.return_value = india_api_response
    response.raise_for_status.return_value = None

    enricher.session.get = Mock(return_value=response)

    first_result = enricher.fetch_country_details("India")
    second_result = enricher.fetch_country_details("India")

    assert first_result == second_result
    enricher.session.get.assert_called_once()

def test_cached_result_is_independent_copy(
    enricher,
    india_api_response,
):
    response = Mock()
    response.json.return_value = india_api_response
    response.raise_for_status.return_value = None

    enricher.session.get = Mock(return_value=response)

    first_result = enricher.fetch_country_details("India")
    first_result["capital"] = "Modified"

    second_result = enricher.fetch_country_details("India")

    assert second_result["capital"] == "New Delhi"

def test_country_not_found(
    enricher,
    india_api_response,
):
    response = Mock()
    response.json.return_value = india_api_response
    response.raise_for_status.return_value = None

    enricher.session.get = Mock(return_value=response)

    with pytest.raises(
        ValueError,
        match="No country details found",
    ):
        enricher.fetch_country_details("Japan")

def test_invalid_api_response(enricher):
    response = Mock()
    response.json.return_value = {"invalid": "response"}
    response.raise_for_status.return_value = None

    enricher.session.get = Mock(return_value=response)

    with pytest.raises(
        ValueError,
        match="Invalid World Bank API response",
    ):
        enricher.fetch_country_details("India")

def test_api_timeout(enricher):
    enricher.session.get = Mock(
        side_effect=requests.exceptions.Timeout(
            "Request timed out"
        )
    )

    with pytest.raises(requests.exceptions.Timeout):
        enricher.fetch_country_details("India")

def test_api_http_error(enricher):
    response = Mock()
    response.raise_for_status.side_effect = (
        requests.exceptions.HTTPError("404 Not Found")
    )

    enricher.session.get = Mock(return_value=response)

    with pytest.raises(requests.exceptions.HTTPError):
        enricher.fetch_country_details("India")

def test_api_connection_error(enricher):
    enricher.session.get = Mock(
        side_effect=requests.exceptions.ConnectionError(
            "Connection failed"
        )
    )

    with pytest.raises(requests.exceptions.ConnectionError):
        enricher.fetch_country_details("India")

def test_enrich_customers_dataframe(
    enricher,
    india_api_response,
):
    response = Mock()
    response.json.return_value = india_api_response
    response.raise_for_status.return_value = None

    enricher.session.get = Mock(return_value=response)

    customers = pd.DataFrame({
        "customer_id": [1, 2, 3],
        "company_name": ["Alpha", "Beta", "Gamma"],
        "country": ["India", "India", "India"],
    })

    result = enricher.enrich_customers(customers)

    assert len(result) == 3
    assert result["capital"].eq("New Delhi").all()
    assert result["country_region"].eq("South Asia").all()
    assert result["country_api_name"].eq("India").all()

    response.raise_for_status.assert_called_once()
    enricher.session.get.assert_called_once()

def test_enrich_customers_with_missing_country(enricher):
    customers = pd.DataFrame({
        "customer_id": [1],
        "company_name": ["Alpha"],
    })

    with pytest.raises(
        ValueError,
        match="country column",
    ):
        enricher.enrich_customers(customers)

def test_enrich_customers_preserves_missing_country(
    enricher,
    india_api_response,
):
    response = Mock()
    response.json.return_value = india_api_response
    response.raise_for_status.return_value = None

    enricher.session.get = Mock(return_value=response)

    customers = pd.DataFrame({
        "customer_id": [1, 2],
        "country": ["India", None],
    })

    result = enricher.enrich_customers(customers)

    assert result.loc[0, "capital"] == "New Delhi"
    assert pd.isna(result.loc[1, "capital"])
    assert len(result) == 2