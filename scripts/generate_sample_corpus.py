"""Generate the reproducible 30-document synthetic company corpus."""

from __future__ import annotations

import json
import re
from pathlib import Path

from docx import Document
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
from xml.sax.saxutils import escape


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data" / "documents"
ALL_STAFF = ["intern", "employee", "finance_manager", "engineering_manager", "legal_counsel", "executive"]
FINANCE = ["finance_manager", "executive"]
ENGINEERING = ["engineering_manager", "executive"]
LEGAL = ["legal_counsel", "executive"]
EXECUTIVE = ["executive"]

# Each entry is intentionally synthetic and uses only non-sensitive sample facts.
DOCUMENTS = [
    ("hr_travel_policy", "Travel and Expense Policy", "hr", "md", ALL_STAFF,
     "# Travel and Expense Policy\n\n## Meals\nEmployees travelling on approved business may claim up to $75 per day for meals. Itemized receipts are required for individual meals above $25.\n\n## Booking\nFlights should be booked at least 14 days in advance when practical. Economy class is the standard for flights under six hours.\n\n## Reimbursement\nSubmit expenses in the expense portal within 30 days of returning from a trip."),
    ("hr_onboarding", "New Employee Onboarding Checklist", "hr", "docx", ALL_STAFF,
     "# First week\nNew employees complete security training, set up multifactor authentication, and meet their manager during the first week.\n\n## Equipment\nThe hiring manager submits a laptop request at least five business days before the start date."),
    ("hr_leave_policy", "Leave and Time Off Policy", "hr", "txt", ALL_STAFF,
     "Annual leave: full-time employees accrue 20 days per calendar year. Requests should be submitted to the manager at least two weeks before planned leave. Sick leave: notify the manager as soon as practical on the first day of absence."),
    ("hr_benefits", "Employee Benefits Summary", "hr", "pdf", ALL_STAFF,
     "# Health coverage\nMedical coverage begins on the first day of the month after 30 days of employment. The company offers dental and vision plans.\n\n## Retirement\nThe company matches 50 percent of employee retirement contributions up to 6 percent of eligible salary."),
    ("hr_performance", "Performance Review Guidelines", "hr", "md", ALL_STAFF,
     "# Review cycle\nFormal performance reviews take place twice each year, in June and December.\n\n## Goals\nEmployees and managers record three to five measurable goals in the review system. Managers share written feedback before the review meeting."),
    ("hr_hiring", "Hiring and Interview Guidelines", "hr", "docx", ALL_STAFF,
     "# Interview process\nA standard hiring loop includes a recruiter screen, role-related interview, and a structured panel interview. Interviewers submit scorecards within 24 hours.\n\n## Fair hiring\nInterview questions must be job-related and consistent across candidates."),
    ("fin_q3_results", "Quarter Three Financial Results", "finance", "txt", FINANCE,
     "Quarter three revenue was $12.4 million, representing 8 percent year-over-year growth. Operating expenses were $9.1 million. The quarter closed with a gross margin of 62 percent. These internal figures are approved for finance leadership and executives only."),
    ("fin_expenses", "Expense Reimbursement Standard", "finance", "md", ALL_STAFF,
     "# Reimbursement\nApproved employee expenses are reimbursed on the next monthly payroll after manager approval. Submit complete receipts and the business purpose.\n\n## Exceptions\nExpenses above $500 require department-head approval."),
    ("fin_forecast", "Annual Budget Forecast", "finance", "pdf", FINANCE,
     "# Planning assumptions\nThe internal operating plan assumes 12 percent annual revenue growth. Department budget requests are due by October 15.\n\n## Contingency\nThe finance team maintains a 5 percent contingency reserve for approved operating costs."),
    ("fin_invoice", "Invoice Processing Standard", "finance", "docx", FINANCE,
     "# Submission\nInvoices must include a purchase order number, supplier name, invoice date, and itemized line entries.\n\n## Payment timing\nComplete, approved invoices are scheduled for payment within 30 days."),
    ("fin_procurement", "Purchasing and Procurement Policy", "finance", "txt", FINANCE,
     "Purchases above $10,000 require three written vendor quotes and finance approval. A purchase order must be issued before a commitment is made. Employees may not split purchases to avoid approval limits."),
    ("fin_payroll", "Payroll Calendar", "finance", "md", ALL_STAFF,
     "# Pay dates\nEmployees are paid on the 15th and final business day of each month. If a scheduled pay date falls on a bank holiday, payment is made on the preceding business day.\n\n## Questions\nDirect payroll corrections to the People Operations team."),
    ("eng_incident", "Production Incident Response", "engineering", "md", ENGINEERING,
     "# Severity one\nThe on-call engineer acknowledges a severity-one alert within 10 minutes and starts an incident channel. The incident commander posts status updates every 30 minutes.\n\n## Follow-up\nA blameless review is scheduled within five business days of resolution."),
    ("eng_deploy", "Deployment Runbook", "engineering", "txt", ENGINEERING,
     "Before deployment, confirm that the build is green and the release has an approved change record. Deployments use a 10 percent canary for 15 minutes. Roll back if the error rate exceeds 2 percent or the canary health check fails."),
    ("eng_api", "API Design Standards", "engineering", "docx", ENGINEERING,
     "# Compatibility\nPublic API changes must remain backward compatible within a major version. Breaking changes require a new major version and a migration guide.\n\n## Errors\nReturn stable machine-readable error codes and do not include secrets in error messages."),
    ("eng_architecture", "Platform Architecture Overview", "engineering", "pdf", ENGINEERING,
     "# Services\nCustomer-facing services run in three availability zones. Stateless workloads are deployed through the managed container platform.\n\n## Data\nOperational events are published to the message bus and retained according to the data retention standard."),
    ("eng_data_retention", "Data Retention Standard", "engineering", "md", LEGAL + ENGINEERING,
     "# Application logs\nApplication logs are retained for 30 days. Security audit records are retained for 365 days.\n\n## Deletion\nApproved deletion requests are tracked with a ticket and completed within 30 days."),
    ("eng_slo", "Service Reliability Objectives", "engineering", "txt", ENGINEERING,
     "The customer API monthly availability objective is 99.9 percent. The p95 latency objective is below 300 milliseconds. Error-budget policy requires a release pause when more than half of the monthly budget is consumed."),
    ("eng_code_review", "Code Review Standard", "engineering", "md", ENGINEERING,
     "# Reviews\nEvery production code change requires approval from one qualified reviewer. Changes to authentication or authorization require a second reviewer from the security group.\n\n## Checks\nAutomated tests and static checks must pass before merge."),
    ("eng_security", "Information Security Standard", "engineering", "pdf", LEGAL + ENGINEERING + EXECUTIVE,
     "# Credentials\nStore credentials only in the approved secrets manager. Never commit credentials to source control.\n\n## Reporting\nReport suspected security incidents to the security response channel immediately."),
    ("legal_contracts", "Contract Approval Policy", "legal", "md", LEGAL,
     "# Review\nLegal must review any customer or supplier contract before signature. A contract with non-standard liability terms requires general counsel approval.\n\n## Retention\nThe signed copy is stored in the contract repository."),
    ("legal_privacy", "Privacy Addendum", "legal", "docx", LEGAL,
     "# Data requests\nPrivacy requests are acknowledged within five business days and tracked by the privacy team.\n\n## Processors\nA vendor processing personal data must have an approved data processing addendum before production access."),
    ("legal_vendor", "Vendor Terms Guide", "legal", "txt", LEGAL,
     "Vendor agreements must identify the contracting entity, renewal date, and notice period. Auto-renewal terms require legal review. Business owners review vendor access at least annually."),
    ("legal_records", "Records Retention Schedule", "legal", "md", LEGAL,
     "# Corporate records\nExecuted contracts are retained for seven years after expiration. Corporate tax records are retained for seven years.\n\n## Holds\nA legal hold suspends routine deletion for the records covered by the hold."),
    ("legal_sla", "Customer Service Commitment", "legal", "pdf", LEGAL + ALL_STAFF,
     "# Support response\nPriority one customer support cases receive an initial response within one hour, 24 hours a day. Priority two cases receive an initial response within one business day.\n\n## Availability\nThe standard customer service availability commitment is 99.9 percent per month."),
    ("sales_pricing", "Sales Pricing Guidance", "sales", "docx", ["employee", "finance_manager", "executive"],
     "# Standard discount\nSales representatives may offer a discount of up to 10 percent without additional approval. Discounts above 10 percent require approval from the sales director.\n\n## Exceptions\nCustom pricing requires finance review."),
    ("mkt_brand", "Brand and Communications Guide", "marketing", "txt", ALL_STAFF,
     "Use the approved company name and current logo in external materials. Product claims must be reviewed by Product Marketing. Press inquiries should be forwarded to the Communications team."),
    ("ops_support_hours", "Internal Support Hours", "operations", "md", ALL_STAFF,
     "# Service desk\nThe internal service desk is staffed from 08:00 to 18:00 local time, Monday through Friday. Critical outages can be reported through the on-call channel outside staffed hours."),
    ("ops_emergency", "Office Emergency Procedures", "operations", "txt", ALL_STAFF,
     "During an office evacuation, use the nearest marked exit and gather at the designated assembly point. Do not use elevators. Call local emergency services when there is immediate danger."),
    ("exec_strategy", "Board Strategy Brief", "executive", "pdf", EXECUTIVE,
     "# Strategic priorities\nThe confidential board strategy prioritizes expansion into two new regions next fiscal year. The plan is preliminary and must not be shared outside the executive team."),
]


def write_markdown(path: Path, text: str) -> None:
    path.write_text(text + "\n", encoding="utf-8")


def write_docx(path: Path, text: str) -> None:
    document = Document()
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        heading = re.match(r"^(#{1,6})\s+(.+)$", line)
        if heading:
            document.add_heading(heading.group(2), level=min(len(heading.group(1)), 4))
        else:
            document.add_paragraph(line)
    document.save(path)


def write_pdf(path: Path, text: str) -> None:
    styles = getSampleStyleSheet()
    story = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            story.append(Spacer(1, 8))
            continue
        heading = re.match(r"^#{1,6}\s+(.+)$", line)
        story.append(Paragraph(escape(heading.group(1) if heading else line), styles["Heading2" if heading else "BodyText"]))
        story.append(Spacer(1, 4))
    SimpleDocTemplate(str(path), pagesize=letter).build(story)


def main() -> None:
    manifest = {}
    for doc_id, title, department, extension, roles, text in DOCUMENTS:
        relative = f"{department}/{doc_id}.{extension}"
        path = DOCS / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if extension in {"md", "txt"}:
            write_markdown(path, text)
        elif extension == "docx":
            write_docx(path, text)
        else:
            write_pdf(path, text)
        manifest[relative] = {
            "doc_id": doc_id,
            "title": title,
            "department": department,
            "access_roles": roles,
        }
    manifest_path = ROOT / "data" / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(manifest)} documents and manifest to {manifest_path.parent}")


if __name__ == "__main__":
    main()
