import io
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from pypdf import PdfReader


@dataclass
class Page:
    page_number: int
    text: str
    doc_name: str = "document.pdf"


def load_pdf(path, doc_name: Optional[str] = None) -> List[Page]:
    path_obj = Path(path)
    filename = doc_name or path_obj.name
    reader = PdfReader(str(path_obj))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = normalise(text)
        if text.strip():
            pages.append(Page(page_number=i, text=text, doc_name=filename))
    return pages


def load_pdf_from_bytes(file_bytes: bytes, doc_name: str = "uploaded.pdf") -> List[Page]:
    stream = io.BytesIO(file_bytes)
    reader = PdfReader(stream)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = normalise(text)
        if text.strip():
            pages.append(Page(page_number=i, text=text, doc_name=doc_name))
    return pages


def normalise(text: str) -> str:
    text = text.replace("\r", "\n")
    lines = [line.strip() for line in text.split("\n")]
    lines = [line for line in lines if line]
    return "\n".join(lines)


def load_from_upload(uploaded_file, tmp_dir: Optional[str] = None) -> List[Page]:
    doc_name = getattr(uploaded_file, "name", "uploaded.pdf")
    if hasattr(uploaded_file, "read"):
        content = uploaded_file.read()
    elif hasattr(uploaded_file, "getbuffer"):
        content = bytes(uploaded_file.getbuffer())
    elif hasattr(uploaded_file, "getvalue"):
        content = uploaded_file.getvalue()
    else:
        content = bytes(uploaded_file)

    if tmp_dir:
        try:
            target = Path(tmp_dir) / doc_name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        except Exception:
            pass  # Fallback to pure in-memory if disk is read-only

    return load_pdf_from_bytes(content, doc_name=doc_name)

