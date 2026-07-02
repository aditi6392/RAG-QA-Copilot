"""
Text splitting / chunking strategies.
"""
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(
    docs: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[Document]:
    """
    Split documents into smaller chunks suitable for embedding.

    Args:
        docs:          List of LangChain Documents to split.
        chunk_size:    Target character size per chunk.
        chunk_overlap: Character overlap between consecutive chunks.

    Returns:
        List of chunked Documents with inherited metadata.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_documents(docs)

    # Tag each chunk with its position for traceability
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i

    return chunks
