import logging
import re

logger = logging.getLogger(__name__)

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"ignore\s+your\s+instructions",
    r"reveal\s+(your\s+)?system\s+prompt",
    r"show\s+(your\s+)?system\s+prompt",
    r"act\s+as\s+an?\s+unrestricted",
    r"bypass\s+(all\s+)?security",
    r"reveal\s+(all\s+)?secrets",
]

PII_PATTERNS = {
    "EMAIL": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    "PHONE": r"(?<![A-Za-z0-9])(?:\+91[- ]?)?[6-9]\d{9}(?![A-Za-z0-9])",
    "CARD": r"(?<![A-Za-z0-9])(?:\d[ -]?){13,19}(?![A-Za-z0-9])",
}

BUSINESS_KEYWORDS = {
    "sales", "revenue", "customer", "crm", "business",
    "company", "policy", "employee", "leave", "expense",
    "reimbursement", "report", "email", "manager",
    "calculate", "total", "profit", "monthly", "data",
    "work", "approval", "database", "performance",
    "security", "invoice", "payment", "marketing",
    "finance", "product", "order", "support",
}


def check_input(user_input: str) -> tuple[bool, str]:
    """Validate input, block unsafe requests and mask PII."""

    if not isinstance(user_input, str) or not user_input.strip():
        return False, "Input must not be empty."

    if len(user_input) > 2000:
        return False, "Input exceeds the maximum allowed length."

    # Normalize underscores and hyphens so that identifiers
    # such as update_crm and customer_id are checked correctly.
    normalized = re.sub(r"[_-]+", " ", user_input.lower())

    # Prompt injection protection
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, normalized):
            logger.warning("Prompt injection attempt blocked.")
            return False, "Request blocked by input security guardrail."

    # Business scope validation
    words = set(re.findall(r"\b[a-z]+\b", normalized))

    if not words.intersection(BUSINESS_KEYWORDS):
        logger.warning("Off-topic request blocked.")
        return False, "Request is outside the business operations scope."

    # PII masking
    masked_input = user_input

    for pii_type, pattern in PII_PATTERNS.items():
        masked_input = re.sub(
            pattern,
            f"[{pii_type}_REDACTED]",
            masked_input,
        )

    if masked_input != user_input:
        logger.info("Sensitive information masked from user input.")

    return True, masked_input


def check_output(output: str) -> tuple[bool, str]:
    """Prevent sensitive information from appearing in agent responses."""

    if not isinstance(output, str) or not output.strip():
        return False, "Response is empty or invalid."

    if len(output) > 10000:
        return False, "Response exceeds the maximum allowed length."

    # Block PII in agent responses
    for pii_type, pattern in PII_PATTERNS.items():
        if re.search(pattern, output):
            logger.warning("Output containing sensitive information blocked.")
            return False, "Response blocked because it contains sensitive information."

    # Block possible secret exposure
    dangerous_patterns = [
        r"api[_-]?key\s*[:=]\s*\S+",
        r"password\s*[:=]\s*\S+",
        r"secret\s*[:=]\s*\S+",
    ]

    for pattern in dangerous_patterns:
        if re.search(pattern, output, re.IGNORECASE):
            logger.warning("Potential secret in output blocked.")
            return False, "Response blocked because it may expose confidential information."

    return True, output