# QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public.
"""Quick Demo Version - Prototype Only. This is a lightweight demo designed to run in under 2 minutes without GPU / Ollama. Uses Mock LLM by default. To enable full Mistral-7B, set USE_MOCK_LLM=False."""
from __future__ import annotations

import argparse
import logging
import sys
from src import config
from src.generation import GenerationError, RAGPipeline
from src.ingestion import load_documents
from src.retrieval import HybridRetriever, RetrievalError
from src.utils import setup_logging


def main() -> int:
    """Parse CLI arguments and run ingestion or interactive QA."""
    setup_logging()
    parser = argparse.ArgumentParser(description="Agricultural RAG CLI (Quick Demo Version)")
    parser.add_argument("--ingest", action="store_true", help="Build index from PDFs")
    parser.add_argument("--docs", default=str(config.DOCS_DIR), help="PDF directory")
    parser.add_argument("--query", type=str, help="Single query to answer")
    args = parser.parse_args()
    retriever = HybridRetriever()
    try:
        # QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public.
        if args.ingest:
            chunks = load_documents(docs_dir=args.docs)
            if not chunks:
                return 1
            retriever.build(chunks)
            retriever.save()
            return 0
        if not retriever.load():
            logging.error("Index not found. Run `python main.py --ingest` first.")
            return 1
        pipeline = RAGPipeline(retriever=retriever)
        if args.query:
            logging.info("Answer: %s", pipeline.answer(args.query)["answer"])
            return 0
        while (q := input("Query (or 'exit'): ").strip()).lower() not in {"exit", "quit"}:
            if q:
                logging.info("Answer: %s", pipeline.answer(q)["answer"])
    except (RetrievalError, GenerationError, EOFError, KeyboardInterrupt) as exc:
        logging.error("Terminated: %s", exc)
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
# QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public.
