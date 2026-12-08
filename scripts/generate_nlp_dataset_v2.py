from __future__ import annotations
import json
import logging
import random
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SCHEMA_PATH = PROJECT_ROOT / "data/nlp/dataset_schema.json"
OUTPUT_PATH = PROJECT_ROOT / "data/nlp/raw/support_tickets_nlp_v2.json"
REPORT_PATH = PROJECT_ROOT / "reports/nlp/dataset_v2_generation_report.json"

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
    "Ramesh", "Sneha", "Vijay", "Lakshmi", "Deepak",
    "Nisha", "Manoj", "Revathi", "Ajay", "Pooja",
]

LAST_NAMES = [
    "Kumar", "Sharma", "Ravi", "Iyer", "Patel",
    "Reddy", "Nair", "Singh", "Das", "Menon",
    "Krishnan", "Gupta", "Joshi", "Pillai", "Verma",
]

OPENINGS = [
    "Hello support team,",
    "I need assistance with the following issue.",
    "I am contacting your team regarding a problem.",
    "Could you please look into this matter?",
    "We would appreciate your help with this issue.",
    "I would like to report the following concern.",
    "Please review the situation described below.",
    "I am reaching out because we need support.",
]

CLOSINGS = [
    "Please let me know how this can be resolved.",
    "I would appreciate an update from your team.",
    "Kindly advise us on the next steps.",
    "Please investigate and share your findings.",
    "Thank you for your assistance.",
    "We hope to receive a response soon.",
    "Please help us resolve this matter.",
    "Your guidance would be appreciated.",
]

DATE_CONTEXTS = [
    "The issue was first noticed on",
    "We observed this problem on",
    "This started on",
    "The relevant date is",
]

MONEY_CONTEXTS = [
    "The amount involved is INR",
    "The transaction value is INR",
    "The related charge is INR",
    "The amount under review is INR",
]

SCENARIOS: dict[str, list[dict[str, Any]]] = {
    "Technical": [
        {
            "intent": "Incident",
            "sentiment": "Negative",
            "priority": "High",
            "phrases": [
                "the application closes unexpectedly when I open the dashboard",
                "the system displays an error while processing our daily report",
                "our application stops responding during normal usage",
                "the dashboard becomes unavailable after we sign in",
                "the software fails whenever we open the reporting section",
            ],
        },
        {
            "intent": "Incident",
            "sentiment": "Negative",
            "priority": "Critical",
            "phrases": [
                "our production API connection has stopped responding and business operations are blocked",
                "the entire system is unavailable and our employees cannot continue their work",
                "all integration requests are failing and our service is currently disrupted",
                "the application is down for every user in our organization",
                "our main business workflow has stopped because the platform is unavailable",
            ],
        },
        {
            "intent": "Complaint",
            "sentiment": "Negative",
            "priority": "High",
            "phrases": [
                "the reporting page takes several minutes to load and affects our work",
                "we repeatedly experience slow performance during normal business hours",
                "the application response time has become unacceptable",
                "the system frequently freezes while we process records",
                "we are disappointed with the repeated performance problems",
            ],
        },
        {
            "intent": "Question",
            "sentiment": "Neutral",
            "priority": "Low",
            "phrases": [
                "how can we configure the API connection for our workspace",
                "which settings are required to connect an external application",
                "could you explain the supported integration process",
                "where can we find the technical configuration guide",
                "does the platform support integration with external systems",
            ],
        },
        {
            "intent": "Request",
            "sentiment": "Neutral",
            "priority": "Medium",
            "phrases": [
                "please help us configure a new system connection",
                "we need assistance setting up the application for our team",
                "please guide us through the technical configuration",
                "we would like support with connecting our reporting service",
                "kindly help us update the integration settings",
            ],
        },
    ],
    "Billing": [
        {
            "intent": "Complaint",
            "sentiment": "Negative",
            "priority": "High",
            "phrases": [
                "we received an invoice containing an additional charge that we did not expect",
                "the latest bill includes a fee that was not part of our agreement",
                "we were charged twice for the same subscription period",
                "the invoice total does not match the agreed subscription price",
                "our account has an unexplained billing charge",
            ],
        },
        {
            "intent": "Question",
            "sentiment": "Neutral",
            "priority": "Low",
            "phrases": [
                "could you explain how the subscription renewal amount was calculated",
                "what services are included in the latest invoice",
                "why does the monthly bill differ from the previous month",
                "can you clarify the taxes included in our invoice",
                "where can we find the detailed breakdown of subscription charges",
            ],
        },
        {
            "intent": "Incident",
            "sentiment": "Negative",
            "priority": "Critical",
            "phrases": [
                "our payment was deducted but the account still shows an unpaid balance",
                "the payment gateway processed the transaction but our subscription remains inactive",
                "the billing system is not recording successful payments",
                "our service access has been suspended despite completing the payment",
                "the payment status is stuck and our business access is blocked",
            ],
        },
        {
            "intent": "Request",
            "sentiment": "Neutral",
            "priority": "Medium",
            "phrases": [
                "please send a corrected invoice for the previous billing period",
                "we need a copy of the payment receipt for our records",
                "kindly update the billing address on our account",
                "please provide a detailed statement of our subscription charges",
                "we request an invoice correction for our finance department",
            ],
        },
        {
            "intent": "Complaint",
            "sentiment": "Positive",
            "priority": "Low",
            "phrases": [
                "thank you for correcting the previous invoice and resolving our concern",
                "the billing adjustment is now correct and we appreciate your help",
                "we are satisfied with the explanation provided about the subscription charge",
                "the refund has been processed successfully and the issue is resolved",
                "thank you for helping us understand the billing statement",
            ],
        },
    ],
    "Account": [
        {
            "intent": "Incident",
            "sentiment": "Negative",
            "priority": "High",
            "phrases": [
                "I cannot sign in even after resetting my account password",
                "our administrator account is not accepting valid login credentials",
                "the account login page keeps rejecting our access request",
                "our team members are unable to access their accounts",
                "the account authentication process fails repeatedly",
            ],
        },
        {
            "intent": "Request",
            "sentiment": "Neutral",
            "priority": "Medium",
            "phrases": [
                "please update the access permissions for our finance team",
                "we need to add a new administrator to our organization account",
                "kindly change the registered email address",
                "please help us update the user access settings",
                "we would like to modify the permissions assigned to our employees",
            ],
        },
        {
            "intent": "Question",
            "sentiment": "Negative",
            "priority": "Medium",
            "phrases": [
                "why was administrator access removed from my account",
                "could you explain why our account permissions have changed",
                "why am I unable to view the account settings",
                "who changed the access permissions for our organization",
                "why is our account showing an unexpected access restriction",
            ],
        },
        {
            "intent": "Incident",
            "sentiment": "Negative",
            "priority": "Critical",
            "phrases": [
                "our company account has been locked and all employees have lost access",
                "the organization account is inaccessible during an important business operation",
                "all administrator accounts are locked unexpectedly",
                "our account access has stopped working across the organization",
                "the account security system has blocked every authorized user",
            ],
        },
        {
            "intent": "Complaint",
            "sentiment": "Negative",
            "priority": "High",
            "phrases": [
                "the account settings are difficult to use and changes are not being saved",
                "we have repeatedly updated our profile but the old details keep appearing",
                "the account management page is confusing and unreliable",
                "our profile information is not updating correctly",
                "we are unhappy with the repeated problems in account management",
            ],
        },
    ],
    "Feature Request": [
        {
            "intent": "Request",
            "sentiment": "Positive",
            "priority": "Low",
            "phrases": [
                "we would like a dashboard with customizable sales reports",
                "please consider adding additional reporting filters",
                "our team would benefit from a personalized analytics dashboard",
                "we would appreciate more options for visualizing business data",
                "please introduce configurable reports for enterprise users",
            ],
        },
        {
            "intent": "Question",
            "sentiment": "Neutral",
            "priority": "Low",
            "phrases": [
                "does the platform support automatic report exports",
                "is it possible to schedule reports for delivery",
                "can users configure automated data exports",
                "does your product provide workflow automation options",
                "how can we schedule recurring reports",
            ],
        },
        {
            "intent": "Request",
            "sentiment": "Positive",
            "priority": "Medium",
            "phrases": [
                "please add bulk user management to simplify administration",
                "we would like an option to update multiple records together",
                "kindly consider adding a bulk upload capability",
                "our team needs a faster way to manage several users",
                "we request an additional feature for managing multiple accounts",
            ],
        },
        {
            "intent": "Request",
            "sentiment": "Negative",
            "priority": "Medium",
            "phrases": [
                "manual report preparation takes too much time and we need scheduled delivery",
                "the absence of automated notifications is affecting our daily workflow",
                "we are struggling with repetitive manual exports and need automation",
                "our team loses time because recurring tasks cannot be automated",
                "please introduce automation because the current process is inefficient",
            ],
        },
        {
            "intent": "Question",
            "sentiment": "Neutral",
            "priority": "Low",
            "phrases": [
                "can enterprise users create their own workflow rules",
                "is custom dashboard configuration available in our subscription",
                "what options are available for customizing reports",
                "can we request additional features for our organization",
                "does the product allow user-defined workflow settings",
            ],
        },
    ],
    "General": [
        {
            "intent": "Question",
            "sentiment": "Neutral",
            "priority": "Low",
            "phrases": [
                "could you explain the services included in our current plan",
                "where can we find information about your enterprise services",
                "what support options are available to customers",
                "could you share details about the available subscription plans",
                "we would like more information about your services",
            ],
        },
        {
            "intent": "Request",
            "sentiment": "Positive",
            "priority": "Medium",
            "phrases": [
                "please arrange a product demonstration for our employees",
                "we would like to schedule an introductory session",
                "kindly arrange a meeting to explain the platform",
                "our team would appreciate a guided product walkthrough",
                "please organize an information session for our organization",
            ],
        },
        {
            "intent": "Complaint",
            "sentiment": "Negative",
            "priority": "High",
            "phrases": [
                "we contacted the support team several times but have not received a response",
                "our previous enquiry remains unanswered despite repeated follow-ups",
                "we are disappointed with the delay in receiving customer support",
                "the communication from the support team has been inadequate",
                "we have been waiting for an update for several days",
            ],
        },
        {
            "intent": "Question",
            "sentiment": "Positive",
            "priority": "Low",
            "phrases": [
                "thank you for the helpful explanation about the available services",
                "your team provided useful information about the product",
                "we appreciate the clarification and would like to know more",
                "the earlier guidance was helpful and we have one more question",
                "thank you for explaining the available service options",
            ],
        },
        {
            "intent": "Question",
            "sentiment": "Neutral",
            "priority": "Medium",
            "phrases": [
                "could you clarify which services are available to enterprise customers",
                "we need information about the support coverage in our agreement",
                "what are the service arrangements for our organization",
                "please explain the process for contacting the appropriate team",
                "could you clarify the available customer support channels",
            ],
        },
    ],
}

class TicketTextBuilder:
    """Build ticket text while tracking exact entity offsets."""

    def __init__(self) -> None:
        self.parts: list[str] = []
        self.entities: list[dict[str, Any]] = []
        self.current_length = 0

    def add_text(self, value: str) -> None:
        if not value:
            return

        if self.parts:
            self.current_length += 1

        self.parts.append(value)
        self.current_length += len(value)

    def add_entity(
        self,
        value: str,
        entity_type: str,
    ) -> None:
        if not value:
            raise ValueError("Entity value cannot be empty.")

        if self.parts:
            self.current_length += 1

        start = self.current_length

        self.parts.append(value)

        self.current_length += len(value)
        end = self.current_length

        self.entities.append(
            {
                "entity_type": entity_type,
                "value": value,
                "start": start,
                "end": end,
            }
        )

    def build(self) -> tuple[str, list[dict[str, Any]]]:
        text = " ".join(self.parts)

        if len(text) != self.current_length:
            raise ValueError(
                "Ticket builder length calculation failed."
            )

        return text, self.entities

def load_schema() -> dict[str, Any]:
    """Load and validate the dataset schema."""

    if not SCHEMA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset schema not found: {SCHEMA_PATH}"
        )

    with SCHEMA_PATH.open("r", encoding="utf-8") as file:
        schema = json.load(file)

    if schema.get("synthetic_data") is not True:
        raise ValueError(
            "Schema must identify synthetic data."
        )

    if schema.get("target_record_count") != RECORD_COUNT:
        raise ValueError(
            "Record count does not match dataset schema."
        )

    if set(schema["fields"]["category"]) != set(SCENARIOS):
        raise ValueError(
            "Scenario categories do not match dataset schema."
        )

    return schema

def random_date(rng: random.Random) -> str:
    """Generate a date within the dataset date range."""

    start = date(2024, 1, 1)
    end = date(2026, 10, 31)

    days = (end - start).days

    return (
        start + timedelta(days=rng.randint(0, days))
    ).isoformat()

def build_ticket(
    rng: random.Random,
    scenario: dict[str, Any],
) -> tuple[str, list[dict[str, Any]]]:
    """Build varied ticket text and NER annotations."""

    builder = TicketTextBuilder()

    builder.add_text(rng.choice(OPENINGS))

    if rng.random() < 0.75:
        builder.add_text("My name is")

        person = (
            f"{rng.choice(FIRST_NAMES)} "
            f"{rng.choice(LAST_NAMES)}"
        )

        builder.add_entity(person, "PERSON")

        builder.add_text(
            "and I am contacting you about our account."
        )

    builder.add_text(
        rng.choice(
            [
                "The main concern is that",
                "We are experiencing a situation where",
                "Our team has noticed that",
                "I would like to report that",
                "The problem we need help with is that",
                "Recently, we found that",
            ]
        )
    )

    builder.add_text(
        rng.choice(scenario["phrases"]) + "."
    )

    if rng.random() < 0.70:
        builder.add_text(rng.choice(DATE_CONTEXTS))

        builder.add_entity(
            random_date(rng),
            "DATE",
        )

        builder.add_text(".")

    if rng.random() < 0.55:
        builder.add_text(rng.choice(MONEY_CONTEXTS))

        amount = str(
            rng.choice(
                [750, 1200, 2500, 4500, 7500, 12000, 25000]
            )
        )

        builder.add_entity(amount, "MONEY")
        builder.add_text(".")

    builder.add_text(rng.choice(CLOSINGS))

    return builder.build()

def validate_ticket(ticket: dict[str, Any]) -> None:
    """Validate ticket fields and exact entity offsets."""

    required_fields = {
        "ticket_id",
        "ticket_text",
        "category",
        "priority",
        "sentiment",
        "intent",
        "entities",
    }

    missing = required_fields - set(ticket)

    if missing:
        raise ValueError(
            f"Missing fields in {ticket.get('ticket_id')}: {missing}"
        )

    text = ticket["ticket_text"]

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Ticket text cannot be empty.")

    if not isinstance(ticket["entities"], list):
        raise ValueError("Entities must be a list.")

    for entity in ticket["entities"]:
        start = entity["start"]
        end = entity["end"]
        value = entity["value"]

        if not (0 <= start < end <= len(text)):
            raise ValueError(
                f"Invalid entity offsets: {ticket['ticket_id']}"
            )

        if text[start:end] != value:
            raise ValueError(
                f"Entity offset mismatch: {ticket['ticket_id']}"
            )

def generate_dataset() -> list[dict[str, Any]]:
    """Generate reproducible synthetic support tickets."""

    rng = random.Random(RANDOM_SEED)
    schema = load_schema()

    categories = schema["fields"]["category"]
    tickets: list[dict[str, Any]] = []

    for index in range(1, RECORD_COUNT + 1):
        category = categories[(index - 1) % len(categories)]

        scenario = rng.choice(SCENARIOS[category])

        ticket_text, entities = build_ticket(
            rng=rng,
            scenario=scenario,
        )

        ticket = {
            "ticket_id": f"NLPTKT2{index:06d}",
            "ticket_text": ticket_text,
            "category": category,
            "priority": scenario["priority"],
            "sentiment": scenario["sentiment"],
            "intent": scenario["intent"],
            "entities": entities,
        }

        validate_ticket(ticket)
        tickets.append(ticket)

    return tickets

def build_report(
    tickets: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build the dataset generation report."""

    entity_counts: Counter[str] = Counter()

    for ticket in tickets:
        for entity in ticket["entities"]:
            entity_counts[entity["entity_type"]] += 1

    text_counts = Counter(
        ticket["ticket_text"]
        for ticket in tickets
    )

    return {
        "dataset_name": "rovika_support_ticket_nlp",
        "version": "2.0",
        "synthetic_data": True,
        "random_seed": RANDOM_SEED,
        "record_count": len(tickets),
        "unique_ticket_ids": len(
            {ticket["ticket_id"] for ticket in tickets}
        ),
        "unique_ticket_texts": len(text_counts),
        "duplicate_ticket_text_count": sum(
            count - 1
            for count in text_counts.values()
            if count > 1
        ),
        "category_distribution": dict(
            Counter(ticket["category"] for ticket in tickets)
        ),
        "priority_distribution": dict(
            Counter(ticket["priority"] for ticket in tickets)
        ),
        "sentiment_distribution": dict(
            Counter(ticket["sentiment"] for ticket in tickets)
        ),
        "intent_distribution": dict(
            Counter(ticket["intent"] for ticket in tickets)
        ),
        "entity_counts": dict(entity_counts),
        "label_source": (
            "Scenario metadata associated with ticket language; "
            "synthetic labels, not independently human annotated."
        ),
    }

def save_json_atomically(
    path: Path,
    data: Any,
) -> None:
    """Write JSON safely using a temporary file."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    try:
        with temporary_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                data,
                file,
                indent=2,
                ensure_ascii=False,
            )

        temporary_path.replace(path)

    except OSError:
        if temporary_path.exists():
            temporary_path.unlink()
        raise

def main() -> None:
    """Generate and save Version 2 dataset and report."""

    try:
        logger.info(
            "Starting NLP dataset Version 2 generation."
        )

        tickets = generate_dataset()
        report = build_report(tickets)

        if report["record_count"] != RECORD_COUNT:
            raise ValueError(
                "Unexpected dataset record count."
            )

        if report["unique_ticket_ids"] != RECORD_COUNT:
            raise ValueError(
                "Duplicate ticket IDs detected."
            )

        save_json_atomically(OUTPUT_PATH, tickets)
        save_json_atomically(REPORT_PATH, report)

        logger.info(
            "Version 2 dataset generation completed."
        )

        logger.info(
            "Total records: %s",
            report["record_count"],
        )

        logger.info(
            "Unique ticket texts: %s",
            report["unique_ticket_texts"],
        )

        logger.info(
            "Duplicate ticket texts: %s",
            report["duplicate_ticket_text_count"],
        )

        logger.info(
            "Entity counts: %s",
            report["entity_counts"],
        )

        logger.info("Dataset: %s", OUTPUT_PATH)
        logger.info("Report: %s", REPORT_PATH)

    except (
        OSError,
        ValueError,
        KeyError,
        json.JSONDecodeError,
    ):
        logger.exception(
            "Version 2 dataset generation failed."
        )
        raise

if __name__ == "__main__":
    main()