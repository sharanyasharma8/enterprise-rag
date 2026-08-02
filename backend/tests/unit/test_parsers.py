from app.ingestion.parsers.docx_parser import parse_docx
from app.ingestion.parsers.pdf_parser import parse_pdf
from app.ingestion.parsers.pptx_parser import parse_pptx
from app.ingestion.parsers.xlsx_parser import parse_xlsx


def test_parse_pdf_extracts_per_page_segments_with_page_numbers(fixtures_dir):
    segments = parse_pdf(str(fixtures_dir / "acme_employee_handbook.pdf"))

    assert len(segments) == 3  # 3-page sample document
    assert all(s.page_number is not None for s in segments)
    assert [s.page_number for s in segments] == [1, 2, 3]
    assert "PTO" in segments[0].text or "pto" in segments[0].text.lower()
    assert "reimbursement" in segments[1].text.lower()


def test_parse_docx_groups_text_under_headings(fixtures_dir):
    segments = parse_docx(str(fixtures_dir / "acme_q3_product_strategy.docx"))

    section_titles = [s.section_title for s in segments]
    assert "Overview" in section_titles
    assert "Enterprise Search Initiative" in section_titles
    # table content is extracted as its own segment
    assert any(t and t.startswith("Table") for t in section_titles)
    # no page_number for DOCX -- location is expressed via section instead
    assert all(s.page_number is None for s in segments)


def test_parse_pptx_extracts_per_slide_with_notes(fixtures_dir):
    segments = parse_pptx(str(fixtures_dir / "acme_engineering_onboarding.pptx"))

    assert len(segments) == 3  # 3-slide sample deck
    assert [s.page_number for s in segments] == [1, 2, 3]
    assert segments[0].section_title == "Acme Corp Onboarding"
    # speaker notes are folded into the slide's text
    assert any("provisioning tickets" in s.text for s in segments)


def test_parse_xlsx_groups_rows_by_sheet(fixtures_dir):
    segments = parse_xlsx(str(fixtures_dir / "acme_q3_financials.xlsx"))

    assert any("Q3 Expenses" in (s.section_title or "") for s in segments)
    assert any("Headcount" in (s.section_title or "") for s in segments)
    # header row is used as column labels, not emitted as its own row
    assert any("Department:" in s.text for s in segments)
