import docx

from app.ingestion.parsers.base import ParsingError, RawSegment

# Word doesn't expose true page boundaries via python-docx (pagination is a
# rendering-time concern), so instead we group text under the nearest
# preceding heading and expose that as `section_title`. This is the standard,
# honest approach for DOCX citation metadata and is what we tell interviewers:
# "page numbers aren't reliable for Word, so we cite by section instead."
_HEADING_STYLES = {"Heading 1", "Heading 2", "Heading 3", "Title"}


def parse_docx(file_path: str) -> list[RawSegment]:
    try:
        document = docx.Document(file_path)
    except Exception as exc:  # pragma: no cover - defensive
        raise ParsingError(f"Failed to open DOCX: {exc}") from exc

    segments: list[RawSegment] = []
    current_section = "Document Start"
    buffer: list[str] = []

    def flush():
        text = "\n".join(buffer).strip()
        if text:
            segments.append(RawSegment(text=text, page_number=None, section_title=current_section))
        buffer.clear()

    for para in document.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        if para.style is not None and para.style.name in _HEADING_STYLES:
            flush()
            current_section = text
        else:
            buffer.append(text)
    flush()

    # Also pull table content (common in enterprise docs: pricing tables, specs)
    for t_idx, table in enumerate(document.tables, start=1):
        rows_text = []
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                rows_text.append(" | ".join(cells))
        if rows_text:
            segments.append(
                RawSegment(
                    text="\n".join(rows_text),
                    page_number=None,
                    section_title=f"Table {t_idx}",
                )
            )

    if not segments:
        raise ParsingError("No extractable text found in DOCX.")

    return segments
