from __future__ import annotations
import json
import logging
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = PROJECT_ROOT / "data" / "nlp" / "dataset_schema.json"
OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "nlp"
    / "raw"
    / "support_tickets_nlp.json"
)

RANDOM_SEED = 42
RECORD_COUNT = 5000

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

FIRST_NAMES = [
    "Arun", "Priya", "Karthik", "Meena", "Rahul",
    "Divya", "Suresh", "Anitha", "Vikram", "Kavitha",
]

LAST_NAMES = [
    "Kumar", "Sharma", "Ravi", "Iyer", "Patel",
    "Reddy", "Nair", "Singh", "Das", "Menon",
]

TICKET_TEMPLATES: dict[str, list[dict[str, Any]]] = {
    "Technical": [
        {
            "text": "The application crashes with error code E503 whenever I open the dashboard.",
            "intent": "Incident",
            "sentiment": "Negative",
            "priority": "High",
        },
        {
            "text": "Our API integration has stopped responding since yesterday. Please investigate.",
            "intent": "Incident",
            "sentiment": "Negative",
            "priority": "Critical",
        },
        {
            "text": "Could you explain how to configure the application integration?",
            "intent": "Question",
            "sentiment": "Neutral",
            "priority": "Low",
        },
        {
            "text": "The reporting page loads very slowly and interrupts our daily work.",
            "intent": "Complaint",
            "sentiment": "Negative",
            "priority": "High",
        },
        {
            "text": "Please help us configure the system connection for our new workspace.",
            "intent": "Request",
            "sentiment": "Neutral",
            "priority": "Medium",
        },
    ],
    "Billing": [
        {
            "text": "We were charged an additional amount of INR 4500 on our latest invoice. Please investigate.",
            "intent": "Complaint",
            "sentiment": "Negative",
            "priority": "High",
        },
        {
            "text": "Please explain the subscription renewal charge of INR 2500.",
            "intent": "Question",
            "sentiment": "Neutral",
            "priority": "Medium",
        },
        {
            "text": "Our payment of INR 12000 is still showing as pending. This is urgent.",
            "intent": "Incident",
            "sentiment": "Negative",
            "priority": "Critical",
        },
        {
            "text": "Please send a copy of the invoice for our accounting records.",
            "intent": "Request",
            "sentiment": "Neutral",
            "priority": "Low",
        },
        {
            "text": "Thank you for correcting the previous invoice. The billing issue is resolved.",
            "intent": "Complaint",
            "sentiment": "Positive",
            "priority": "Low",
        },
    ],
    "Account": [
        {
            "text": "I cannot log in to our company account even after resetting my password.",
            "intent": "Incident",
            "sentiment": "Negative",
            "priority": "High",
        },
        {
            "text": "Please update the account permissions for our finance team.",
            "intent": "Request",
            "sentiment": "Neutral",
            "priority": "Medium",
        },
        {
            "text": "Why has my administrator access been removed?",
            "intent": "Question",
            "sentiment": "Negative",
            "priority": "Medium",
        },
        {
            "text": "Our account was locked unexpectedly and our employees cannot access it.",
            "intent": "Incident",
            "sentiment": "Negative",
            "priority": "Critical",
        },
        {
            "text": "The account settings are confusing and the profile changes are not saving.",
            "intent": "Complaint",
            "sentiment": "Negative",
            "priority": "High",
        },
    ],
    "Feature Request": [
        {
            "text": "We would like a custom dashboard with additional sales reporting options.",
            "intent": "Request",
            "sentiment": "Positive",
            "priority": "Low",
        },
        {
            "text": "Can you add an automated export feature for monthly reports?",
            "intent": "Question",
            "sentiment": "Neutral",
            "priority": "Low",
        },
        {
            "text": "Please consider adding bulk user management to the platform.",
            "intent": "Request",
            "sentiment": "Positive",
            "priority": "Medium",
        },
        {
            "text": "We need scheduled report delivery because manual reporting takes too long.",
            "intent": "Request",
            "sentiment": "Negative",
            "priority": "Medium",
        },
        {
            "text": "Does the product support custom workflow automation?",
            "intent": "Question",
            "sentiment": "Neutral",
            "priority": "Low",
        },
    ],
    "General": [
        {
            "text": "Could you share information about the services included in our plan?",
            "intent": "Question",
            "sentiment": "Neutral",
            "priority": "Low",
        },
        {
            "text": "Please arrange a product demonstration for our team.",
            "intent": "Request",
            "sentiment": "Positive",
            "priority": "Medium",
        },
        {
            "text": "We have contacted support several times but have not received a response.",
            "intent": "Complaint",
            "sentiment": "Negative",
            "priority": "High",
        },
        {
            "text": "Thank you for the helpful explanation provided by your support team.",
            "intent": "Question",
            "sentiment": "Positive",
            "priority": "Low",
        },
        {
            "text": "We need clarification about the services available to enterprise customers.",
            "intent": "Question",
            "sentiment": "Neutral",
            "priority": "Medium",
        },
    ],
}

def load_schema() -> dict[str, Any]:
    """Load and validate the dataset schema."""

    if not SCHEMA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset schema not found: {SCHEMA_PATH}"
        )

    with SCHEMA_PATH.open("r", encoding="utf-8") as file:
        schema = json.load(file)

    if schema.get("target_record_count") != RECORD_COUNT:
        raise ValueError(
            "RECORD_COUNT must match target_record_count in dataset_schema.json"
        )

    if schema.get("synthetic_data") is not True:
        raise ValueError(
            "Dataset schema must explicitly identify synthetic data."
        )

    return schema

def random_date(rng: random.Random) -> str:
    """Generate a date within the supported dataset period."""

    start = date(2024, 1, 1)
    end = date(2026, 10, 31)

    days = (end - start).days
    selected = start + timedelta(days=rng.randint(0, days))

    return selected.isoformat()

def build_ticket_text(
    template: dict[str, Any],
    customer_name: str,
    ticket_date: str,
    amount: str,
) -> str:
    """Add realistic customer context without changing the label meaning."""

    text = template["text"]

    return (
        f"My name is {customer_name}. "
        f"{text} "
        f"Please review this before {ticket_date}. "
        f"The related account amount is INR {amount}."
    )


def annotate_entities(text: str) -> list[dict[str, Any]]:
    """Generate character-level PERSON, DATE and MONEY annotations."""

    entities: list[dict[str, Any]] = []

    person_start = text.find("My name is ") + len("My name is ")
    person_end = text.find(".", person_start)

    if person_start >= len("My name is ") and person_end > person_start:
        entities.append(
            {
                "entity_type": "PERSON",
                "value": text[person_start:person_end],
                "start": person_start,
                "end": person_end,
            }
        )

    date_marker = "before "
    date_start = text.rfind(date_marker)

    if date_start >= 0:
        date_start += len(date_marker)
        date_end = text.find(".", date_start)

        if date_end > date_start:
            entities.append(
                {
                    "entity_type": "DATE",
                    "value": text[date_start:date_end],
                    "start": date_start,
                    "end": date_end,
                }
            )

    money_marker = "INR "
    money_start = text.rfind(money_marker)

    if money_start >= 0:
        money_start += len(money_marker)
        money_end = text.find(".", money_start)

        if money_end == -1:
            money_end = len(text)

        entities.append(
            {
                "entity_type": "MONEY",
                "value": text[money_start:money_end],
                "start": money_start,
                "end": money_end,
            }
        )

    return entities

def validate_ticket(ticket: dict[str, Any]) -> None:
    """Validate mandatory fields and entity character offsets."""

    required_fields = [
        "ticket_id",
        "ticket_text",
        "category",
        "priority",
        "sentiment",
        "intent",
        "entities",
    ]

    for field in required_fields:
        if field not in ticket or ticket[field] is None:
            raise ValueError(
                f"Missing required field: {field}"
            )

    text = ticket["ticket_text"]

    if not text.strip():
        raise ValueError("Ticket text cannot be empty.")

    for entity in ticket["entities"]:
        start = entity["start"]
        end = entity["end"]

        if not (0 <= start < end <= len(text)):
            raise ValueError(
                f"Invalid entity offsets in {ticket['ticket_id']}"
            )

        if text[start:end] != entity["value"]:
            raise ValueError(
                f"Entity text mismatch in {ticket['ticket_id']}"
            )

def generate_dataset() -> list[dict[str, Any]]:
    """Generate reproducible synthetic support tickets."""

    rng = random.Random(RANDOM_SEED)
    schema = load_schema()

    categories = schema["fields"]["category"]

    tickets: list[dict[str, Any]] = []

    for index in range(1, RECORD_COUNT + 1):
        category = categories[(index - 1) % len(categories)]

        template = rng.choice(TICKET_TEMPLATES[category])

        customer_name = (
            f"{rng.choice(FIRST_NAMES)} "
            f"{rng.choice(LAST_NAMES)}"
        )

        ticket_date = random_date(rng)
        amount = str(rng.choice([1200, 2500, 4500, 7500, 12000]))

        ticket_text = build_ticket_text(
            template=template,
            customer_name=customer_name,
            ticket_date=ticket_date,
            amount=amount,
        )

        ticket = {
            "ticket_id": f"NLPTKT{index:06d}",
            "ticket_text": ticket_text,
            "category": category,
            "priority": template["priority"],
            "sentiment": template["sentiment"],
            "intent": template["intent"],
            "entities": annotate_entities(ticket_text),
        }

        validate_ticket(ticket)
        tickets.append(ticket)

    ticket_ids = [ticket["ticket_id"] for ticket in tickets]

    if len(ticket_ids) != len(set(ticket_ids)):
        raise ValueError("Duplicate ticket IDs detected.")

    if len(tickets) != RECORD_COUNT:
        raise ValueError("Generated record count does not match target.")

    return tickets

def save_dataset(tickets: list[dict[str, Any]]) -> None:
    """Save generated tickets as UTF-8 JSON."""

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = OUTPUT_PATH.with_suffix(".tmp")

    try:
        with temporary_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                tickets,
                file,
                indent=2,
                ensure_ascii=False,
            )

        temporary_path.replace(OUTPUT_PATH)

    except OSError:
        if temporary_path.exists():
            temporary_path.unlink()
        raise

def main() -> None:
    """Run dataset generation."""

    try:
        logger.info("Starting NLP dataset generation.")

        tickets = generate_dataset()
        save_dataset(tickets)

        logger.info("Dataset generation completed.")
        logger.info("Total records: %s", len(tickets))
        logger.info("Output file: %s", OUTPUT_PATH)

    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        logger.exception("NLP dataset generation failed.")
        raise

if __name__ == "__main__":
    main()