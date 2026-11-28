#!/usr/bin/env python3
"""Evaluate the Natural Questions RAG baseline with BM25 passage retrieval."""

from pathlib import Path
import sys

import evaluate_nq_rag as baseline

ARLM = Path(__file__).resolve().parents[1] / "ARLM"
sys.path.insert(0, str(ARLM))
from evaluate_nq_arlm_rag import LexicalStore

PROTOCOL = (
    "Local Llama + BM25 over all indexed Wikipedia passages in Chroma; "
    "ground truth only for evaluation."
)


def open_bm25(db_dir):
    store, manifest = baseline.open_database(db_dir)
    return LexicalStore(store), manifest


if __name__ == "__main__":
    baseline.main(
        open_store=open_bm25,
        protocol=PROTOCOL,
        method="LLAMA3_RAG_BM25_WIKIPEDIA",
        default_out="results_bm25",
        retrieval_sources=(Path(__file__).resolve(), ARLM / "evaluate_nq_arlm_rag.py"),
    )
