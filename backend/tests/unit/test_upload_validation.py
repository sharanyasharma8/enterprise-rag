from pathlib import Path

import pytest
from fastapi import HTTPException

from app.api.routes_documents import _safe_display_filename, _validate_document_file
from app.models.models import DocumentType


def test_upload_filename_cannot_escape_storage_directory():
    assert _safe_display_filename("../../private/report.pdf") == "report.pdf"
    assert _safe_display_filename(r"..\..\private\report.pdf") == "report.pdf"


def test_rejects_pdf_without_pdf_signature(tmp_path: Path):
    path = tmp_path / "fake.pdf"
    path.write_bytes(b"not a pdf")

    with pytest.raises(HTTPException) as error:
        _validate_document_file(str(path), DocumentType.PDF)

    assert error.value.status_code == 415


@pytest.mark.parametrize(
    ("doc_type", "member"),
    [
        (DocumentType.DOCX, "word/document.xml"),
        (DocumentType.PPTX, "ppt/presentation.xml"),
        (DocumentType.XLSX, "xl/workbook.xml"),
    ],
)
def test_office_upload_requires_matching_package_type(tmp_path: Path, doc_type, member):
    import zipfile

    path = tmp_path / "wrong-office-file.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("not-the-required-content.xml", "placeholder")

    with pytest.raises(HTTPException) as error:
        _validate_document_file(str(path), doc_type)

    assert error.value.status_code == 415
    assert member in error.value.detail
