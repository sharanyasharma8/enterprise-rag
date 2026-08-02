import openpyxl

from app.ingestion.parsers.base import ParsingError, RawSegment

# Spreadsheets are the odd one out: a "chunk" of raw text doesn't map well to
# a semantic paragraph. Our strategy: treat the header row as column names,
# then group N data rows into a segment rendered as "col: value" pairs so the
# LLM sees structured, labeled data rather than an ambiguous grid of numbers.
_ROWS_PER_SEGMENT = 25


def parse_xlsx(file_path: str) -> list[RawSegment]:
    try:
        workbook = openpyxl.load_workbook(file_path, data_only=True, read_only=True)
    except Exception as exc:  # pragma: no cover - defensive
        raise ParsingError(f"Failed to open XLSX: {exc}") from exc

    segments: list[RawSegment] = []

    for sheet in workbook.worksheets:
        rows_iter = sheet.iter_rows(values_only=True)
        try:
            header = next(rows_iter)
        except StopIteration:
            continue
        header = [str(h).strip() if h is not None else f"col_{i}" for i, h in enumerate(header)]

        buffer: list[str] = []
        start_row = 2  # row 1 is the header
        row_num = start_row

        for row_num, row in enumerate(rows_iter, start=start_row):
            if row is None or all(cell is None for cell in row):
                continue
            pairs = [f"{col}: {val}" for col, val in zip(header, row, strict=False) if val is not None]
            if pairs:
                buffer.append("; ".join(pairs))
            if len(buffer) >= _ROWS_PER_SEGMENT:
                segments.append(_build_segment(sheet.title, buffer, start_row, row_num))
                buffer = []
                start_row = row_num + 1

        if buffer:
            segments.append(_build_segment(sheet.title, buffer, start_row, row_num))

    if not segments:
        raise ParsingError("No extractable data found in XLSX.")

    return segments


def _build_segment(sheet_title: str, buffer: list[str], start_row: int, end_row: int) -> RawSegment:
    return RawSegment(
        text="\n".join(buffer),
        page_number=None,
        section_title=f"Sheet '{sheet_title}' rows {start_row}-{end_row}",
    )
