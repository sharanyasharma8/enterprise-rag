"""Generate a deterministic multi-format corpus for repeatable RAG evaluation."""

from pathlib import Path

from docx import Document as WordDocument
from fpdf import FPDF
from openpyxl import Workbook
from pptx import Presentation


def build_corpus(output_dir: str | Path) -> list[Path]:
    """Create four documents with known ground-truth facts for the RAG benchmark."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)

    pdf_path = directory / "eval_travel_policy.pdf"
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.cell(pdf.epw, 12, "Corporate Travel Policy", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Arial", size=11)
    for paragraph in [
        "Effective date: January 1, 2027.",
        "The daily meal per diem is USD 65 per traveler per calendar day.",
        "The hotel reimbursement cap is USD 220 per night before taxes.",
        "Itemized receipts are required for every individual expense above USD 25.",
        "Employees must submit travel expense claims within 10 business days of returning.",
        "Economy class is required for flights with scheduled duration under 6 hours.",
    ]:
        pdf.multi_cell(pdf.epw, 7, paragraph)
    pdf.output(str(pdf_path))

    docx_path = directory / "eval_security_handbook.docx"
    word = WordDocument()
    word.add_heading("Information Security Handbook", level=0)
    word.add_heading("Authentication", level=1)
    word.add_paragraph(
        "Multi-factor authentication (MFA) is mandatory for every employee account "
        "that accesses company systems."
    )
    word.add_heading("Endpoint Protection", level=1)
    word.add_paragraph(
        "Company laptops must use full-disk AES-256 encryption. Devices must lock "
        "automatically after five minutes of inactivity."
    )
    word.add_heading("Incident Response", level=1)
    word.add_paragraph(
        "Employees must report suspected security incidents to the security team "
        "within 15 minutes of discovery."
    )
    word.add_heading("Data Retention", level=1)
    word.add_paragraph(
        "Customer data must be deleted or anonymized within 90 days after a customer "
        "contract terminates, unless a legal hold applies."
    )
    word.add_heading("Workspace Safety", level=1)
    word.add_paragraph(
        "Employees must lock their screens whenever they leave their desks, even briefly."
    )
    word.save(docx_path)

    pptx_path = directory / "eval_product_roadmap.pptx"
    presentation = Presentation()
    slides = [
        (
            "Analytics Product Roadmap",
            "The analytics beta launches in Q1 2027.",
        ),
        (
            "General Availability",
            "The general release is planned for Q2 2027.",
        ),
        (
            "Pilot Program",
            "The beta program includes 12 design-partner customers.",
        ),
        (
            "Reliability and Scope",
            "The service availability target is 99.9 percent. The first release includes "
            "single sign-on (SSO) and an audit log.",
        ),
    ]
    for title, body in slides:
        slide = presentation.slides.add_slide(presentation.slide_layouts[1])
        slide.shapes.title.text = title
        slide.placeholders[1].text = body
    presentation.save(pptx_path)

    xlsx_path = directory / "eval_finance_budget.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Department Budgets"
    sheet.append(["Department", "Quarter", "Budget USD", "Actual Spend USD"])
    sheet.append(["Engineering", "Q1 2027", 120000, 114000])
    sheet.append(["Marketing", "Q1 2027", 80000, 76500])
    sheet.append(["Operations", "Q1 2027", 65000, 62000])
    sheet.append(["Engineering", "Q2 2027", 135000, 129000])
    sheet.append(["Marketing", "Q2 2027", 90000, 87000])
    sheet.append(["Operations", "Q2 2027", 70000, 69500])
    workbook.save(xlsx_path)

    return [pdf_path, docx_path, pptx_path, xlsx_path]
