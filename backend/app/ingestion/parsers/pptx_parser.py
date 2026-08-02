from pptx import Presentation

from app.ingestion.parsers.base import ParsingError, RawSegment


def parse_pptx(file_path: str) -> list[RawSegment]:
    try:
        presentation = Presentation(file_path)
    except Exception as exc:  # pragma: no cover - defensive
        raise ParsingError(f"Failed to open PPTX: {exc}") from exc

    segments: list[RawSegment] = []
    for slide_index, slide in enumerate(presentation.slides, start=1):
        title = None
        lines: list[str] = []

        for shape in slide.shapes:
            if not shape.has_text_frame:
                continue
            text = shape.text_frame.text.strip()
            if not text:
                continue
            if shape == slide.shapes.title:
                title = text
            else:
                lines.append(text)

            # speaker notes carry a lot of enterprise context and are often
            # ignored by naive PPTX ingestion -- we include them explicitly.
        if slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                lines.append(f"[Speaker notes] {notes}")

        body = "\n".join(lines).strip()
        if title or body:
            segments.append(
                RawSegment(
                    text=(f"{title}\n{body}" if title else body).strip(),
                    page_number=slide_index,  # "page" == slide number for PPTX
                    section_title=title,
                )
            )

    if not segments:
        raise ParsingError("No extractable text found in PPTX.")

    return segments
