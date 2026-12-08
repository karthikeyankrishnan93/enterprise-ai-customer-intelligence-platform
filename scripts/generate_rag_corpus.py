"""Generate 50 synthetic knowledge documents for the Rovika RAG corpus.

Output:
    data/documents/
        15 PDF policy documents
        15 DOCX procedure documents
        10 TXT knowledge guides
        10 CSV business datasets

Existing files are never overwritten.
"""

import csv
import logging
import re
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from docx import Document
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIRECTORY = PROJECT_ROOT / "data" / "documents"

SYNTHETIC_NOTICE = (
    "This is a fictional assessment document created for the "
    "Rovika Technologies Enterprise AI project. It is not a real "
    "company policy or legal document."
)

DOCUMENT_DATE = "2026-12-06"


# ---------------------------------------------------------------------
# 15 policy topics: PDF policy documents and DOCX procedure documents
# ---------------------------------------------------------------------

POLICY_DOCUMENTS = [
    {
        "title": "Customer Data Confidentiality Policy",
        "department": "Information Security",
        "purpose": "Protect customer information from unauthorized access, use, or disclosure.",
        "rules": [
            "Customer records may only be accessed for authorized business purposes.",
            "Employees must not share customer information with unauthorized persons.",
            "Customer data must be stored only in approved company systems.",
            "Suspected data exposure must be reported to the IT security team.",
        ],
        "steps": [
            "Verify the business purpose before accessing a customer record.",
            "Use approved company applications to view or update customer information.",
            "Share information only with authorized recipients.",
            "Report suspected unauthorized access to the IT security team.",
        ],
        "owner": "Information Security Manager",
    },
    {
        "title": "Employee Leave and Attendance Policy",
        "department": "Human Resources",
        "purpose": "Maintain consistent attendance records and transparent leave procedures.",
        "rules": [
            "Employees should record attendance through the approved system.",
            "Planned leave should be requested before the leave period begins.",
            "Emergency absence must be communicated to the reporting manager.",
            "Leave approval is subject to team capacity and company rules.",
        ],
        "steps": [
            "Open the employee attendance portal.",
            "Select the required leave dates and leave category.",
            "Submit the request to the reporting manager.",
            "Check the portal for approval status before making travel arrangements.",
        ],
        "owner": "HR Operations Manager",
    },
    {
        "title": "Password and Account Security Policy",
        "department": "Information Security",
        "purpose": "Reduce the risk of compromised employee and service accounts.",
        "rules": [
            "Passwords must not be shared with colleagues.",
            "Multi-factor authentication must be enabled where supported.",
            "Suspicious login notifications must be reported promptly.",
            "Default credentials must be changed before a system is used.",
        ],
        "steps": [
            "Use the approved identity management portal.",
            "Create a unique password that meets system requirements.",
            "Enable multi-factor authentication.",
            "Contact IT support if account activity appears suspicious.",
        ],
        "owner": "IT Security Manager",
    },
    {
        "title": "Customer Complaint Management Policy",
        "department": "Customer Support",
        "purpose": "Ensure customer complaints are recorded, tracked, and resolved consistently.",
        "rules": [
            "Every complaint must receive a unique ticket reference.",
            "Support staff must record the issue and customer impact.",
            "Unresolved high-priority complaints must be escalated.",
            "Resolution details must be recorded before ticket closure.",
        ],
        "steps": [
            "Create a support ticket with the customer reference.",
            "Record the complaint category and priority.",
            "Assign the ticket to the responsible support team.",
            "Document the resolution and communicate the outcome.",
        ],
        "owner": "Customer Support Lead",
    },
    {
        "title": "Sales Discount Approval Policy",
        "department": "Sales",
        "purpose": "Maintain consistent discount decisions and commercial approvals.",
        "rules": [
            "Sales representatives must use the approved price list.",
            "Discounts outside delegated limits require manager approval.",
            "Approved discounts must be recorded against the opportunity.",
            "Verbal approval alone must not replace the documented approval.",
        ],
        "steps": [
            "Identify the customer and associated sales opportunity.",
            "Calculate the proposed discount against the approved price.",
            "Submit the discount request with business justification.",
            "Record the approval before issuing the commercial proposal.",
        ],
        "owner": "Sales Operations Manager",
    },
    {
        "title": "Invoice and Billing Policy",
        "department": "Finance",
        "purpose": "Support accurate billing and traceable invoice records.",
        "rules": [
            "Invoices must reference an approved customer transaction.",
            "Billing details must be checked before invoice release.",
            "Credit adjustments require documented authorization.",
            "Payment status must be updated in the finance system.",
        ],
        "steps": [
            "Verify customer billing information.",
            "Match the invoice to the approved transaction.",
            "Review amounts, taxes, and payment terms.",
            "Record the invoice and track its payment status.",
        ],
        "owner": "Finance Operations Manager",
    },
    {
        "title": "Information Security Incident Policy",
        "department": "Information Security",
        "purpose": "Ensure security incidents are reported and handled consistently.",
        "rules": [
            "Employees must report suspected security incidents promptly.",
            "Evidence must be preserved without unauthorized alteration.",
            "Incident details must be shared only with authorized responders.",
            "Containment and recovery actions must be documented.",
        ],
        "steps": [
            "Record the observed event and approximate discovery time.",
            "Notify the IT security response team.",
            "Follow containment instructions from authorized responders.",
            "Provide relevant evidence and document follow-up actions.",
        ],
        "owner": "Security Incident Lead",
    },
    {
        "title": "Remote Work and Device Usage Policy",
        "department": "Human Resources",
        "purpose": "Set expectations for secure and productive remote work.",
        "rules": [
            "Employees must use approved devices for company work.",
            "Company devices must be protected from unauthorized use.",
            "Sensitive work should not be performed on public computers.",
            "Lost or stolen devices must be reported to IT support.",
        ],
        "steps": [
            "Connect using the approved company access method.",
            "Confirm that device security updates are current.",
            "Keep company information away from unauthorized viewers.",
            "Report device loss or suspected compromise to IT support.",
        ],
        "owner": "IT Operations Manager",
    },
    {
        "title": "Customer Onboarding Policy",
        "department": "Customer Success",
        "purpose": "Provide a consistent onboarding experience for new customers.",
        "rules": [
            "Customer requirements must be recorded before onboarding begins.",
            "Assigned owners must be identified for onboarding activities.",
            "Access permissions must follow the approved customer scope.",
            "Completion status must be documented.",
        ],
        "steps": [
            "Confirm the customer account and agreed service scope.",
            "Collect required onboarding information.",
            "Assign an onboarding owner and target milestones.",
            "Review setup completion with the customer.",
        ],
        "owner": "Customer Success Manager",
    },
    {
        "title": "Data Retention and Disposal Policy",
        "department": "Information Governance",
        "purpose": "Manage business records throughout their approved retention lifecycle.",
        "rules": [
            "Records must be retained according to approved schedules.",
            "Employees must not independently delete business records.",
            "Disposal must use approved secure processes.",
            "Legal or audit holds must be respected.",
        ],
        "steps": [
            "Identify the record type and responsible business owner.",
            "Check the applicable retention schedule.",
            "Obtain required authorization for disposal.",
            "Record the disposal activity where required.",
        ],
        "owner": "Information Governance Lead",
    },
    {
        "title": "Product Change Management Policy",
        "department": "Product and Engineering",
        "purpose": "Ensure product changes are reviewed, tested, and traceable.",
        "rules": [
            "Changes must have a documented purpose and owner.",
            "Material changes require impact assessment.",
            "Testing evidence must be retained before release.",
            "Rollback considerations must be documented for significant releases.",
        ],
        "steps": [
            "Create a change request with scope and expected outcome.",
            "Assess customer, security, and operational impact.",
            "Complete review and testing activities.",
            "Record release approval and post-release observations.",
        ],
        "owner": "Engineering Manager",
    },
    {
        "title": "Vendor Management Policy",
        "department": "Procurement",
        "purpose": "Promote consistent vendor selection and oversight.",
        "rules": [
            "Vendors must be evaluated against business requirements.",
            "Security and privacy risks must be considered.",
            "Commercial commitments require authorized approval.",
            "Vendor performance should be reviewed periodically.",
        ],
        "steps": [
            "Document the business requirement.",
            "Collect vendor capability and risk information.",
            "Complete the required internal review.",
            "Record the selection decision and review schedule.",
        ],
        "owner": "Procurement Manager",
    },
    {
        "title": "Business Continuity Policy",
        "department": "Operations",
        "purpose": "Prepare teams to maintain essential services during disruptions.",
        "rules": [
            "Critical business processes must have identified owners.",
            "Recovery priorities must be documented.",
            "Contact and escalation details must be maintained.",
            "Continuity exercises should be recorded and reviewed.",
        ],
        "steps": [
            "Identify the affected service and business impact.",
            "Notify the designated operations owner.",
            "Follow the documented recovery procedure.",
            "Record recovery status and lessons learned.",
        ],
        "owner": "Business Continuity Manager",
    },
    {
        "title": "Employee Onboarding Policy",
        "department": "Human Resources",
        "purpose": "Coordinate employee joining activities and required access.",
        "rules": [
            "Employee records must be maintained in approved HR systems.",
            "Access must match the employee's role and responsibilities.",
            "Required policy acknowledgements must be recorded.",
            "Equipment allocation must be tracked.",
        ],
        "steps": [
            "Confirm the joining date and approved role.",
            "Complete required employee documentation.",
            "Coordinate equipment and role-based system access.",
            "Record induction and policy acknowledgement completion.",
        ],
        "owner": "HR Onboarding Lead",
    },
    {
        "title": "Service Level and Support Escalation Policy",
        "department": "Customer Support",
        "purpose": "Provide a consistent approach to support priority and escalation.",
        "rules": [
            "Tickets must be classified using the approved priority definitions.",
            "High-impact service interruptions require prompt escalation.",
            "Ticket updates must reflect the latest known status.",
            "Resolution time measurements must use recorded timestamps.",
        ],
        "steps": [
            "Record the customer issue and service impact.",
            "Assign a category and priority.",
            "Route the ticket to the responsible team.",
            "Escalate overdue or high-impact issues and document resolution.",
        ],
        "owner": "Support Operations Manager",
    },
]


# ---------------------------------------------------------------------
# 10 TXT knowledge guides
# ---------------------------------------------------------------------

TEXT_GUIDES = [
    (
        "customer_support_workflow",
        "Customer Support Workflow",
        [
            "A support ticket begins when a customer reports a problem through an approved channel.",
            "The support team records the customer reference, issue description, category, and impact.",
            "The ticket is assigned to a responsible team based on its category and priority.",
            "The assigned team investigates the issue and records meaningful progress updates.",
            "Before closure, the resolution and customer communication must be documented.",
        ],
    ),
    (
        "rag_knowledge_management",
        "Knowledge Management Guide",
        [
            "Knowledge documents should have clear titles, owners, and review dates.",
            "Documents should use descriptive headings and specific terminology.",
            "Procedures should explain prerequisites, actions, and expected outcomes.",
            "Outdated documents should be reviewed by their responsible owners.",
            "Sensitive information should not be placed in general knowledge repositories.",
        ],
    ),
    (
        "customer_churn_indicators",
        "Customer Churn Indicator Guide",
        [
            "Churn analysis estimates the possibility that a customer may stop using a service.",
            "Reduced product usage can be an indicator of declining engagement.",
            "Repeated unresolved support issues may indicate customer dissatisfaction.",
            "Payment delays and contract changes can provide additional business signals.",
            "Predictions should support human review and must not be treated as certain outcomes.",
        ],
    ),
    (
        "sales_pipeline_guide",
        "Sales Pipeline Management Guide",
        [
            "A sales opportunity should have a customer, owner, value, and current stage.",
            "Opportunity stages must reflect the latest verified sales activity.",
            "Expected close dates should be updated when customer timelines change.",
            "Discount requests should follow the documented approval process.",
            "Pipeline reports should distinguish actual revenue from forecast revenue.",
        ],
    ),
    (
        "incident_response_guide",
        "Security Incident Response Guide",
        [
            "An incident report should describe what happened and when it was observed.",
            "Employees should avoid investigating beyond their authorization.",
            "The security response team coordinates containment and recovery.",
            "Evidence and actions should be recorded for later review.",
            "Customer communication must follow the approved incident process.",
        ],
    ),
    (
        "api_integration_guide",
        "External API Integration Guide",
        [
            "API integrations should use documented endpoints and approved credentials.",
            "Requests should define connection and response timeouts.",
            "HTTP error responses should be handled explicitly.",
            "Transient failures may be retried with bounded exponential backoff.",
            "Logs must not expose API keys, passwords, or sensitive customer data.",
        ],
    ),
    (
        "data_quality_guide",
        "Business Data Quality Guide",
        [
            "Duplicate records should be identified using appropriate business keys.",
            "Missing values should be measured before selecting an imputation strategy.",
            "Dates and numeric fields should use consistent data types.",
            "Join keys should be checked for null values and inconsistent formats.",
            "Data quality reports should record row counts and transformation outcomes.",
        ],
    ),
    (
        "model_monitoring_guide",
        "Machine Learning Model Monitoring Guide",
        [
            "Model evaluation should use data that was not used for fitting.",
            "Preprocessing steps must be fitted only on training data.",
            "Classification monitoring should include suitable precision and recall metrics.",
            "Prediction drift should be investigated before model changes are deployed.",
            "Model outputs should be reviewed for limitations and business impact.",
        ],
    ),
    (
        "employee_access_guide",
        "Employee Access Management Guide",
        [
            "System access should follow the employee's approved job responsibilities.",
            "Access requests should identify the system and business justification.",
            "Managers and system owners should review access where required.",
            "Access should be updated when responsibilities change.",
            "Departing employee access should be handled through the approved offboarding process.",
        ],
    ),
    (
        "customer_billing_guide",
        "Customer Billing Support Guide",
        [
            "Billing enquiries should be linked to the relevant customer and invoice.",
            "Support staff should verify invoice dates, amounts, and payment status.",
            "Disputed charges should be routed to the finance team.",
            "Only authorized finance staff may approve billing adjustments.",
            "Customer communication should record the outcome and next action.",
        ],
    ),
]


# ---------------------------------------------------------------------
# 10 CSV business datasets
# ---------------------------------------------------------------------

CSV_DATASETS = {
    "customer_support_tickets.csv": {
        "headers": [
            "ticket_id", "customer_id", "category", "priority",
            "status", "created_date", "resolution_hours",
        ],
        "rows": [
            ["TKT-1001", "CUS-001", "Billing", "High", "Resolved", "2026-11-01", 4],
            ["TKT-1002", "CUS-002", "Technical", "Medium", "In Progress", "2026-11-02", 12],
            ["TKT-1003", "CUS-003", "Access", "Low", "Resolved", "2026-11-03", 8],
            ["TKT-1004", "CUS-004", "Security", "Critical", "Escalated", "2026-11-04", 2],
            ["TKT-1005", "CUS-005", "Billing", "Medium", "Resolved", "2026-11-05", 6],
            ["TKT-1006", "CUS-001", "Technical", "High", "In Progress", "2026-11-06", 18],
        ],
    },
    "customer_accounts.csv": {
        "headers": [
            "customer_id", "customer_name", "industry", "plan",
            "account_status", "country",
        ],
        "rows": [
            ["CUS-001", "Aster Retail", "Retail", "Enterprise", "Active", "India"],
            ["CUS-002", "BluePeak Systems", "Technology", "Professional", "Active", "India"],
            ["CUS-003", "Cedar Finance", "Finance", "Enterprise", "Active", "Singapore"],
            ["CUS-004", "Delta Logistics", "Logistics", "Basic", "At Risk", "India"],
            ["CUS-005", "Evergreen Health", "Healthcare", "Professional", "Active", "UAE"],
            ["CUS-006", "Falcon Manufacturing", "Manufacturing", "Basic", "Inactive", "India"],
        ],
    },
    "product_catalog.csv": {
        "headers": [
            "product_id", "product_name", "category", "monthly_price",
            "support_tier", "availability",
        ],
        "rows": [
            ["PRD-001", "Rovika CRM", "Customer Management", 2500, "Standard", "Available"],
            ["PRD-002", "Rovika Analytics", "Analytics", 4200, "Premium", "Available"],
            ["PRD-003", "Rovika Desk", "Customer Support", 1800, "Standard", "Available"],
            ["PRD-004", "Rovika Secure", "Security", 3200, "Premium", "Available"],
            ["PRD-005", "Rovika Connect", "Integration", 2100, "Standard", "Available"],
        ],
    },
    "monthly_sales.csv": {
        "headers": [
            "transaction_id", "customer_id", "product_id",
            "transaction_date", "amount", "payment_status",
        ],
        "rows": [
            ["SAL-2001", "CUS-001", "PRD-001", "2026-10-01", 25000, "Paid"],
            ["SAL-2002", "CUS-002", "PRD-002", "2026-10-04", 42000, "Paid"],
            ["SAL-2003", "CUS-003", "PRD-003", "2026-10-08", 18000, "Pending"],
            ["SAL-2004", "CUS-004", "PRD-004", "2026-10-12", 32000, "Paid"],
            ["SAL-2005", "CUS-005", "PRD-005", "2026-10-15", 21000, "Overdue"],
            ["SAL-2006", "CUS-001", "PRD-002", "2026-10-20", 42000, "Paid"],
        ],
    },
    "employee_directory.csv": {
        "headers": [
            "employee_id", "department", "job_title",
            "joining_date", "employment_status", "work_location",
        ],
        "rows": [
            ["EMP-001", "Sales", "Account Manager", "2024-02-12", "Active", "Coimbatore"],
            ["EMP-002", "Human Resources", "HR Executive", "2023-07-10", "Active", "Chennai"],
            ["EMP-003", "Engineering", "Software Engineer", "2025-01-15", "Active", "Bengaluru"],
            ["EMP-004", "Customer Support", "Support Analyst", "2024-09-01", "Active", "Coimbatore"],
            ["EMP-005", "Finance", "Finance Analyst", "2022-11-21", "Active", "Chennai"],
        ],
    },
    "service_level_targets.csv": {
        "headers": [
            "priority", "first_response_target_hours",
            "resolution_target_hours", "escalation_team",
        ],
        "rows": [
            ["Critical", 1, 4, "Incident Response"],
            ["High", 4, 12, "Support Lead"],
            ["Medium", 8, 24, "Customer Support"],
            ["Low", 24, 72, "Customer Support"],
        ],
    },
    "customer_feedback.csv": {
        "headers": [
            "feedback_id", "customer_id", "rating",
            "sentiment", "feedback_date", "feedback_topic",
        ],
        "rows": [
            ["FDB-001", "CUS-001", 5, "Positive", "2026-10-02", "Ease of use"],
            ["FDB-002", "CUS-002", 3, "Neutral", "2026-10-05", "Reporting"],
            ["FDB-003", "CUS-003", 2, "Negative", "2026-10-09", "Support response"],
            ["FDB-004", "CUS-004", 4, "Positive", "2026-10-14", "Product features"],
            ["FDB-005", "CUS-005", 3, "Neutral", "2026-10-18", "Billing clarity"],
        ],
    },
    "vendor_register.csv": {
        "headers": [
            "vendor_id", "vendor_name", "service_type",
            "risk_level", "review_date", "vendor_status",
        ],
        "rows": [
            ["VEN-001", "Northstar Cloud", "Cloud Hosting", "Medium", "2026-09-01", "Active"],
            ["VEN-002", "SecureMail Services", "Email", "Low", "2026-09-05", "Active"],
            ["VEN-003", "DataBridge API", "Integration", "High", "2026-09-10", "Under Review"],
            ["VEN-004", "OfficeWorks", "Facilities", "Low", "2026-09-15", "Active"],
        ],
    },
    "leave_records.csv": {
        "headers": [
            "leave_id", "employee_id", "leave_type",
            "start_date", "end_date", "approval_status",
        ],
        "rows": [
            ["LEV-001", "EMP-001", "Annual", "2026-12-10", "2026-12-12", "Approved"],
            ["LEV-002", "EMP-002", "Sick", "2026-11-04", "2026-11-04", "Approved"],
            ["LEV-003", "EMP-003", "Annual", "2026-12-20", "2026-12-22", "Pending"],
            ["LEV-004", "EMP-004", "Personal", "2026-11-18", "2026-11-18", "Rejected"],
        ],
    },
    "security_incidents.csv": {
        "headers": [
            "incident_id", "incident_type", "severity",
            "reported_date", "owner_team", "incident_status",
        ],
        "rows": [
            ["INC-001", "Suspicious Login", "Medium", "2026-10-01", "IT Security", "Closed"],
            ["INC-002", "Phishing Report", "High", "2026-10-05", "IT Security", "Investigating"],
            ["INC-003", "Device Loss", "High", "2026-10-11", "IT Operations", "Resolved"],
            ["INC-004", "Access Misconfiguration", "Critical", "2026-10-19", "IT Security", "Escalated"],
        ],
    },
}


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def slugify(value: str) -> str:
    """Convert a title into a safe lowercase filename component."""

    value = value.lower().strip()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_")


def write_pdf(
    path: Path,
    title: str,
    department: str,
    purpose: str,
    rules: list[str],
    owner: str,
) -> None:
    """Create a searchable PDF policy document."""

    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="RovikaTitle",
            parent=styles["Title"],
            alignment=TA_CENTER,
            textColor=colors.HexColor("#17365D"),
            spaceAfter=18,
        )
    )

    story = [
        Paragraph(escape(title), styles["RovikaTitle"]),
        Paragraph(
            f"<b>Department:</b> {escape(department)}",
            styles["BodyText"],
        ),
        Paragraph(
            f"<b>Document date:</b> {DOCUMENT_DATE}",
            styles["BodyText"],
        ),
        Spacer(1, 12),
        Paragraph("Purpose", styles["Heading2"]),
        Paragraph(escape(purpose), styles["BodyText"]),
        Spacer(1, 10),
        Paragraph("Policy Requirements", styles["Heading2"]),
    ]

    for number, rule in enumerate(rules, start=1):
        story.append(
            Paragraph(
                f"{number}. {escape(rule)}",
                styles["BodyText"],
            )
        )
        story.append(Spacer(1, 6))

    story.extend(
        [
            Spacer(1, 12),
            Paragraph("Document Ownership", styles["Heading2"]),
            Paragraph(f"Policy owner: {escape(owner)}", styles["BodyText"]),
            Spacer(1, 12),
            Paragraph(escape(SYNTHETIC_NOTICE), styles["Italic"]),
        ]
    )

    document = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        rightMargin=0.7 * inch,
        leftMargin=0.7 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
        title=title,
        author="Rovika Technologies - Synthetic Assessment Corpus",
    )
    document.build(story)


def write_docx(
    path: Path,
    title: str,
    department: str,
    purpose: str,
    steps: list[str],
    owner: str,
) -> None:
    """Create a structured DOCX operating procedure."""

    document = Document()
    document.add_heading(title, level=0)

    document.add_paragraph(f"Department: {department}")
    document.add_paragraph(f"Document date: {DOCUMENT_DATE}")
    document.add_paragraph(SYNTHETIC_NOTICE)

    document.add_heading("Purpose", level=1)
    document.add_paragraph(purpose)

    document.add_heading("Procedure", level=1)
    for step in steps:
        document.add_paragraph(step, style="List Number")

    document.add_heading("Expected Outcome", level=1)
    document.add_paragraph(
        "The activity is completed with the required records updated "
        "and relevant stakeholders informed."
    )

    document.add_heading("Document Ownership", level=1)
    document.add_paragraph(f"Procedure owner: {owner}")

    document.save(path)


def write_txt(
    path: Path,
    title: str,
    content: list[str],
) -> None:
    """Create a UTF-8 text knowledge guide."""

    lines = [
        title,
        "=" * len(title),
        f"Company: Rovika Technologies",
        f"Document date: {DOCUMENT_DATE}",
        "",
        SYNTHETIC_NOTICE,
        "",
        "Knowledge Guide",
        "",
    ]

    for index, paragraph in enumerate(content, start=1):
        lines.append(f"{index}. {paragraph}")
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def write_csv(
    path: Path,
    headers: list[str],
    rows: list[list[Any]],
) -> None:
    """Create a UTF-8 CSV business dataset."""

    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        writer.writerows(rows)


def create_if_missing(
    path: Path,
    writer_function: Any,
    *args: Any,
) -> bool:
    """Create a file without overwriting an existing file."""

    if path.exists():
        logger.warning("Skipping existing file: %s", path.name)
        return False

    try:
        writer_function(path, *args)
        logger.info("Created: %s", path.name)
        return True
    except Exception:
        # Remove incomplete output if generation fails.
        if path.exists():
            path.unlink()
        raise


# ---------------------------------------------------------------------
# Corpus generation
# ---------------------------------------------------------------------

def generate_corpus() -> dict[str, int]:
    """Generate the 50-file synthetic Rovika knowledge corpus."""

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    counts = {
        "PDF": 0,
        "DOCX": 0,
        "TXT": 0,
        "CSV": 0,
        "SKIPPED": 0,
    }

    # Generate 15 PDF policy documents.
    for item in POLICY_DOCUMENTS:
        filename = f"policy_{slugify(item['title'])}.pdf"
        path = OUTPUT_DIRECTORY / filename

        created = create_if_missing(
            path,
            write_pdf,
            item["title"],
            item["department"],
            item["purpose"],
            item["rules"],
            item["owner"],
        )
        counts["PDF" if created else "SKIPPED"] += 1

    # Generate 15 DOCX procedure documents.
    for item in POLICY_DOCUMENTS:
        filename = f"procedure_{slugify(item['title'])}.docx"
        path = OUTPUT_DIRECTORY / filename

        created = create_if_missing(
            path,
            write_docx,
            item["title"].replace("Policy", "Procedure"),
            item["department"],
            item["purpose"],
            item["steps"],
            item["owner"],
        )
        counts["DOCX" if created else "SKIPPED"] += 1

    # Generate 10 TXT knowledge guides.
    for filename, title, content in TEXT_GUIDES:
        path = OUTPUT_DIRECTORY / f"{filename}.txt"

        created = create_if_missing(
            path,
            write_txt,
            title,
            content,
        )
        counts["TXT" if created else "SKIPPED"] += 1

    # Generate 10 CSV datasets.
    for filename, dataset in CSV_DATASETS.items():
        path = OUTPUT_DIRECTORY / filename

        created = create_if_missing(
            path,
            write_csv,
            dataset["headers"],
            dataset["rows"],
        )
        counts["CSV" if created else "SKIPPED"] += 1

    return counts


def main() -> None:
    """Run corpus generation and print a summary."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(message)s",
    )

    print("\n========== ROVIKA RAG CORPUS GENERATOR ==========")
    print("Output directory:", OUTPUT_DIRECTORY)
    print("Existing files will never be overwritten.")
    print("=================================================\n")

    counts = generate_corpus()

    generated_total = (
        counts["PDF"]
        + counts["DOCX"]
        + counts["TXT"]
        + counts["CSV"]
    )

    total_files = sum(
        1 for path in OUTPUT_DIRECTORY.rglob("*") if path.is_file()
    )

    print("\n========== GENERATION SUMMARY ==========")
    print(f"PDF files created   : {counts['PDF']}")
    print(f"DOCX files created  : {counts['DOCX']}")
    print(f"TXT files created   : {counts['TXT']}")
    print(f"CSV files created   : {counts['CSV']}")
    print(f"Files skipped       : {counts['SKIPPED']}")
    print(f"Files created now   : {generated_total}")
    print(f"Total files present : {total_files}")
    print("========================================")

    if total_files >= 50:
        print("Corpus file-count requirement: SATISFIED")
    else:
        print("Corpus file-count requirement: NOT YET SATISFIED")

    print(
        "\nNote: File count alone does not prove successful ingestion. "
        "The next step will validate document extraction and metadata."
    )


if __name__ == "__main__":
    main()