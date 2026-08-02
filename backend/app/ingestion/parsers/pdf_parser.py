from pypdf import PdfReader

from app.ingestion.parsers.base import ParsingError, RawSegment


def parse_pdf(file_path: str) -> list[RawSegment]:
    """Extract text per page. Each page becomes (at least) one RawSegment
    so citations can point to an exact page number."""
    try:
        reader = PdfReader(file_path)
    except Exception as exc:  # pragma: no cover - defensive
        raise ParsingError(f"Failed to open PDF: {exc}") from exc

    segments: list[RawSegment] = []
    for page_index, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as exc:  # pragma: no cover - defensive
            raise ParsingError(f"Failed to extract text from page {page_index}: {exc}") from exc

        text = text.strip()
        if text:
            segments.append(RawSegment(text=text, page_number=page_index, section_title=None))

    if not segments:
        raise ParsingError("No extractable text found in PDF (it may be a scanned/image-only document).")

    return segments
