from app.ingestion.parsers.base import ParsingError, RawSegment
from app.ingestion.parsers.docx_parser import parse_docx
from app.ingestion.parsers.pdf_parser import parse_pdf
from app.ingestion.parsers.pptx_parser import parse_pptx
from app.ingestion.parsers.xlsx_parser import parse_xlsx
from app.models.models import DocumentType

_PARSERS = {
    DocumentType.PDF: parse_pdf,
    DocumentType.DOCX: parse_docx,
    DocumentType.PPTX: parse_pptx,
    DocumentType.XLSX: parse_xlsx,
}


def parse_document(file_path: str, doc_type: DocumentType) -> list[RawSegment]:
    parser = _PARSERS.get(doc_type)
    if parser is None:
        raise ParsingError(f"Unsupported document type: {doc_type}")
    return parser(file_path)


def doc_type_from_extension(filename: str) -> DocumentType:
    ext = filename.lower().rsplit(".", 1)[-1]
    mapping = {"pdf": DocumentType.PDF, "docx": DocumentType.DOCX, "pptx": DocumentType.PPTX, "xlsx": DocumentType.XLSX}
    if ext not in mapping:
        raise ParsingError(f"Unsupported file extension: .{ext}")
    return mapping[ext]
