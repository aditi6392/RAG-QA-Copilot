"""
Ingest local knowledge base into the DEPLOYED backend on Render.
Run this once after deploying — it pushes all Markdown files to
the remote ChromaDB via the /ingest/text API endpoint.

Usage:
    python crawler/ingest_to_remote.py
"""
import sys
import time
from pathlib import Path
import requests

# ── Change this to your actual Render URL ────────────────────────────────
BACKEND_URL = "https://rag-qa-copilot-backend.onrender.com"
# ─────────────────────────────────────────────────────────────────────────

KNOWLEDGE_ROOT = Path("valura_knowledge")
INGEST_URL     = f"{BACKEND_URL}/ingest/text"


def ingest_all():
    md_files = sorted(KNOWLEDGE_ROOT.rglob("*.md"))
    if not md_files:
        print("No Markdown files found in valura_knowledge/")
        print("Run the crawler first: python crawler/run_crawler.py")
        return

    # Wake up the server (free tier spins down)
    print(f"Waking up backend at {BACKEND_URL} ...")
    for attempt in range(6):
        try:
            r = requests.get(f"{BACKEND_URL}/health", timeout=30)
            if r.status_code == 200:
                print(f"  Backend online: {r.json()}")
                break
        except Exception:
            pass
        print(f"  Waiting... ({attempt+1}/6)")
        time.sleep(10)

    print(f"\nIngesting {len(md_files)} files into remote ChromaDB...")
    total = 0
    failed = 0

    for md_path in md_files:
        try:
            content = md_path.read_text(encoding="utf-8")
            source  = md_path.relative_to(KNOWLEDGE_ROOT).as_posix()

            r = requests.post(
                INGEST_URL,
                json={
                    "text":         content,
                    "source":       source,
                    "chunk_size":   600,
                    "chunk_overlap": 80,
                },
                timeout=60,
            )
            r.raise_for_status()
            chunks = r.json().get("chunks_stored", 0)
            total += chunks
            print(f"  OK  {source}  ->  {chunks} chunks")

        except Exception as e:
            print(f"  ERR {md_path.name}: {e}")
            failed += 1

    print(f"\nDone -- {total} chunks ingested, {failed} errors")
    print(f"Your deployed chatbot at the Streamlit URL should now work.")


if __name__ == "__main__":
    ingest_all()
