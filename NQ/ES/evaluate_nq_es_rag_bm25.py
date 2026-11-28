"""Evaluate Natural Questions with ES prompt selection and BM25 retrieval."""

from pathlib import Path

from evaluate_nq_es_rag import main


if __name__ == "__main__":
    main(retrieval="bm25", entrypoint=Path(__file__).resolve())
