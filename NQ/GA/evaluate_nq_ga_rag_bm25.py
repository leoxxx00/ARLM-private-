"""Evaluate Natural Questions with GA prompt selection and BM25 retrieval."""

from pathlib import Path

from evaluate_nq_ga_rag import main


if __name__ == "__main__":
    main(retrieval="bm25", entrypoint=Path(__file__).resolve())
