"""
Document loaders — supports PDF, DOCX, TXT, and plain text strings.
Returns a list of LangChain Document objects.
"""
import os
from pathlib import Path
from typing import Union

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
)
from langchain_core.documents import Document


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".doc", ".txt", ".md"}


def load_file(file_path: Union[str, Path]) -> list[Document]:
    """Load a single file and return its pages/chunks as Documents."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. "
            f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    if ext == ".pdf":
        loader = PyPDFLoader(str(path))
    elif ext in {".docx", ".doc"}:
        loader = Docx2txtLoader(str(path))
    else:
        # .txt / .md
        loader = TextLoader(str(path), encoding="utf-8")

    docs = loader.load()

    # Attach source metadata
    for doc in docs:
        doc.metadata.setdefault("source", path.name)

    return docs


def load_text(text: str, source: str = "inline") -> list[Document]:
    """Wrap a raw text string into a Document."""
    return [Document(page_content=text, metadata={"source": source})]


def load_directory(directory: Union[str, Path]) -> list[Document]:
    """Recursively load all supported files from a directory."""
    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")

    all_docs: list[Document] = []
    for root, _, files in os.walk(directory):
        for filename in files:
            file_path = Path(root) / filename
            if file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                try:
                    all_docs.extend(load_file(file_path))
                except Exception as exc:
                    # Log and continue rather than aborting the whole batch
                    print(f"[loader] Skipping {file_path}: {exc}")

    return all_docs
