from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass
class Page:
    page_number: int
    text: str


def load_pdf(path):
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = normalise(text)
        if text.strip():
            pages.append(Page(page_number=i, text=text))
    return pages


def normalise(text):
    text = text.replace("\r", "\n")
    lines = [line.strip() for line in text.split("\n")]
    lines = [line for line in lines if line]
    return "\n".join(lines)


def load_from_upload(uploaded_file, tmp_dir="data"):
    target = Path(tmp_dir) / uploaded_file.name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(uploaded_file.getbuffer())
    return load_pdf(target)
