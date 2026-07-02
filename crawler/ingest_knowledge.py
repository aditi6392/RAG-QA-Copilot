"""
Ingest the Valura QA knowledge base Markdown files into ChromaDB.

Usage
-----
  python crawler/ingest_knowledge.py

Run this after the crawler has generated the knowledge base.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make sure the app package is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ingestion.ingest import ingest_file

KNOWLEDGE_ROOT = Path("valura_knowledge")


def ingest_all():
    md_files = sorted(KNOWLEDGE_ROOT.rglob("*.md"))
    if not md_files:
        print("No Markdown files found. Run the crawler first.")
        return

    print(f"Found {len(md_files)} Markdown files — ingesting into ChromaDB...")
    total_chunks = 0

    for md_path in md_files:
        try:
            chunks = ingest_file(md_path, chunk_size=800, chunk_overlap=100)
            total_chunks += chunks
            print(f"  OK  {md_path.relative_to(KNOWLEDGE_ROOT)}  ->  {chunks} chunks")
        except Exception as e:
            print(f"  ERR {md_path}: {e}")

    print(f"\nDone -- {total_chunks} total chunks ingested into ChromaDB")


if __name__ == "__main__":
    ingest_all()
