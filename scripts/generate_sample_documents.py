"""
Generates the sample documents shipped in /sample_documents (used both as
demo content for the deliverable and as fixtures for the parser test suite).

Run with: python scripts/generate_sample_documents.py
"""
import os

from fpdf import FPDF
from docx import Document as DocxDocument
from pptx import Presentation
from pptx.util import Inches, Pt
import openpyxl

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "sample_documents")


def make_pdf():
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)

    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Acme Corp Employee Handbook", ln=True)
    pdf.set_font("Helvetica", size=12)
    pdf.multi_cell(
        0,
        8,
        "Welcome to Acme Corp. This handbook describes our remote work policy, "
        "expense reimbursement process, and paid time off (PTO) accrual rules. "
        "All full-time employees accrue 1.5 days of PTO per month, capped at 24 "
        "days per calendar year. Unused PTO does not roll over to the next year.",
    )

    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "Expense Reimbursement", ln=True)
    pdf.set_font("Helvetica", size=12)
    pdf.multi_cell(
        0,
        8,
        "Employees must submit expense reports within 30 days of purchase via "
        "the Concur portal. Reimbursements over $500 require manager approval. "
        "Travel expenses are reimbursed at actual cost with itemized receipts; "
        "meals are reimbursed up to $75 per day domestically and $100 per day "
        "internationally.",
    )

    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "Remote Work Policy", ln=True)
    pdf.set_font("Helvetica", size=12)
    pdf.multi_cell(
        0,
        8,
        "Acme Corp operates as a remote-first company. Employees may work from "
        "any location within their home country without prior approval. Working "
        "from a different country for more than 14 consecutive days requires "
        "approval from HR due to tax and legal considerations.",
    )

    pdf.output(os.path.join(OUT_DIR, "acme_employee_handbook.pdf"))


def make_docx():
    doc = DocxDocument()
    doc.add_heading("Acme Corp Q3 Product Strategy", level=0)

    doc.add_heading("Overview", level=1)
    doc.add_paragraph(
        "This document outlines Acme Corp's product strategy for Q3, focused on "
        "three pillars: enterprise search, workflow automation, and platform "
        "reliability. Our north-star metric for the quarter is weekly active "
        "workspaces, targeting 15% quarter-over-quarter growth."
    )

    doc.add_heading("Enterprise Search Initiative", level=1)
    doc.add_paragraph(
        "We will ship hybrid retrieval (semantic + keyword) with cross-encoder "
        "reranking to improve search relevance by an estimated 20%, based on "
        "offline evaluation against our golden query set. This is a joint effort "
        "between the Search and Platform teams, targeting a beta release by "
        "the end of week 9."
    )

    doc.add_heading("Reliability Targets", level=1)
    doc.add_paragraph(
        "The platform SLA target for Q3 is 99.9% uptime measured monthly. "
        "The on-call rotation will move to a follow-the-sun model across three "
        "regions: Americas, EMEA, and APAC."
    )

    table = doc.add_table(rows=1, cols=3)
    hdr = table.rows[0].cells
    hdr[0].text, hdr[1].text, hdr[2].text = "Initiative", "Owner", "Target Date"
    rows = [
        ("Hybrid Search Beta", "Search Team", "Week 9"),
        ("Workflow Automation GA", "Platform Team", "Week 11"),
        ("Follow-the-sun On-call", "SRE Team", "Week 6"),
    ]
    for initiative, owner, date in rows:
        cells = table.add_row().cells
        cells[0].text, cells[1].text, cells[2].text = initiative, owner, date

    doc.save(os.path.join(OUT_DIR, "acme_q3_product_strategy.docx"))


def make_pptx():
    prs = Presentation()
    prs.slide_width = Inches(10)
    prs.slide_height = Inches(7.5)

    title_layout = prs.slide_layouts[0]
    slide = prs.slides.add_slide(title_layout)
    slide.shapes.title.text = "Acme Corp Onboarding"
    slide.placeholders[1].text = "New Hire Orientation - Engineering Org"

    bullet_layout = prs.slide_layouts[1]

    slide = prs.slides.add_slide(bullet_layout)
    slide.shapes.title.text = "Week 1 Checklist"
    body = slide.placeholders[1].text_frame
    body.text = "Set up laptop and VPN access"
    for line in ["Complete security training", "Meet your onboarding buddy", "Join team standup"]:
        p = body.add_paragraph()
        p.text = line
    slide.notes_slide.notes_text_frame.text = (
        "Reminder: IT provisioning tickets must be filed by the hiring manager at least 3 "
        "business days before the new hire's start date."
    )

    slide = prs.slides.add_slide(bullet_layout)
    slide.shapes.title.text = "Engineering Tools"
    body = slide.placeholders[1].text_frame
    body.text = "GitHub Enterprise for source control"
    for line in ["Datadog for observability", "PagerDuty for on-call", "Notion for documentation"]:
        p = body.add_paragraph()
        p.text = line

    prs.save(os.path.join(OUT_DIR, "acme_engineering_onboarding.pptx"))


def make_xlsx():
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Q3 Expenses"
    ws.append(["Department", "Category", "Amount USD", "Month"])
    rows = [
        ("Engineering", "Cloud Infrastructure", 42000, "July"),
        ("Engineering", "SaaS Tooling", 8600, "July"),
        ("Sales", "Travel", 15200, "July"),
        ("Marketing", "Advertising", 51000, "July"),
        ("Engineering", "Cloud Infrastructure", 44500, "August"),
        ("Sales", "Travel", 12800, "August"),
        ("Marketing", "Advertising", 47800, "August"),
        ("Engineering", "Cloud Infrastructure", 46100, "September"),
        ("Sales", "Travel", 16700, "September"),
        ("Marketing", "Advertising", 53200, "September"),
    ]
    for row in rows:
        ws.append(row)

    ws2 = wb.create_sheet("Headcount")
    ws2.append(["Team", "Headcount", "Open Reqs"])
    for row in [("Search", 12, 3), ("Platform", 18, 2), ("SRE", 7, 1), ("Sales", 24, 5)]:
        ws2.append(row)

    wb.save(os.path.join(OUT_DIR, "acme_q3_financials.xlsx"))


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    make_pdf()
    make_docx()
    make_pptx()
    make_xlsx()
    print(f"Sample documents written to {os.path.abspath(OUT_DIR)}")
