from dataclasses import dataclass


@dataclass
class RawSegment:
    """
    One unit of extracted text before chunking, tagged with the location
    metadata that lets us cite it back to the user later (page for PDF/DOCX,
    slide for PPTX, sheet for XLSX).
    """
    text: str
    page_number: int | None = None
    section_title: str | None = None


class ParsingError(Exception):
    """Raised when a document cannot be parsed (corrupt file, unsupported content, etc.)."""
