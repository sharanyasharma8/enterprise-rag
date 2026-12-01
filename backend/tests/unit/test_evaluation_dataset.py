import json
import tempfile
import zipfile

from app.evaluation.corpus import build_corpus
from evaluation.run import DATASET_PATH


def test_evaluation_dataset_is_available_and_covers_all_supported_formats():
    questions = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    assert len(questions) == 20
    assert {question["expected_source"].rsplit(".", 1)[-1] for question in questions} == {
        "pdf",
        "docx",
        "pptx",
        "xlsx",
    }


def test_evaluation_corpus_generates_valid_documents_for_every_supported_format():
    with tempfile.TemporaryDirectory(prefix="rag-corpus-test-") as temp_dir:
        paths = build_corpus(temp_dir)

        assert {path.suffix for path in paths} == {".pdf", ".docx", ".pptx", ".xlsx"}
        pdf_path = next(path for path in paths if path.suffix == ".pdf")
        assert pdf_path.read_bytes().startswith(b"%PDF-")

        for path in paths:
            if path.suffix != ".pdf":
                assert zipfile.is_zipfile(path)
