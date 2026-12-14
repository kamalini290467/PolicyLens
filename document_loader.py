"""Text extraction from uploaded policy files (txt / md / pdf / docx) with safe failure."""
import hashlib
import io
from dataclasses import dataclass


class DocumentError(Exception):
    """Raised for invalid, empty or unreadable documents (shown to the user as a friendly message)."""


@dataclass
class RawDocument:
    name: str
    text: str
    sha: str


def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "utf-16", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeError:
            continue
    raise DocumentError("Could not decode the file as text.")


def extract_text(name: str, data: bytes) -> str:
    lower = name.lower()
    if lower.endswith((".txt", ".md")):
        return _decode(data)
    if lower.endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except ImportError as e:
            raise DocumentError("PDF support needs `pip install pypdf`.") from e
        try:
            reader = PdfReader(io.BytesIO(data))
            return "\n".join((p.extract_text() or "") for p in reader.pages)
        except Exception as e:
            raise DocumentError(f"Could not read PDF: {e}") from e
    if lower.endswith(".docx"):
        try:
            import docx  # python-docx
        except ImportError as e:
            raise DocumentError("DOCX support needs `pip install python-docx`.") from e
        try:
            d = docx.Document(io.BytesIO(data))
            return "\n".join(p.text for p in d.paragraphs)
        except Exception as e:
            raise DocumentError(f"Could not read DOCX: {e}") from e
    raise DocumentError(f"Unsupported file type: {name}. Use .txt, .md, .pdf or .docx.")


def load_document(name: str, data: bytes) -> RawDocument:
    if not data:
        raise DocumentError(f"'{name}' is empty.")
    text = extract_text(name, data)
    if not text or len(text.strip()) < 40:
        raise DocumentError(f"'{name}' contains no usable text (empty or scanned image PDF?).")
    if "\x00" in text:
        raise DocumentError(f"'{name}' looks like a binary file, not a policy document.")
    sha = hashlib.sha256(text.strip().encode("utf-8")).hexdigest()
    return RawDocument(name=name, text=text, sha=sha)
