"""Metric/retrieval helpers copied from RLM-main/nq_langgraph_rag_eval.py.
Preserves legacy ASCII token normalization, BLEU-4 and recall-based ROUGE.
"""
from __future__ import annotations
import re, json, math, hashlib
from collections import Counter
from typing import Any, List, Dict, Sequence
import numpy as np
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document

def compact_json(value):
    return json.dumps(value, ensure_ascii=False)

class HashEmbeddings(Embeddings):
    """Deterministic local embeddings, so the vector DB works without downloads."""

    def __init__(self, dimensions: int = 384):
        self.dimensions = dimensions

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)

    def _embed(self, text: str) -> List[float]:
        vec = np.zeros(self.dimensions, dtype=np.float32)
        tokens = re.findall(r"[A-Za-z0-9_']+", str(text).lower())
        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dimensions
            sign = 1.0 if digest[4] % 2 else -1.0
            vec[bucket] += sign
        norm = float(np.linalg.norm(vec))
        if norm:
            vec /= norm
        return vec.tolist()

def normalize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())

def token_counts(prediction: str, references: Sequence[str]) -> Dict[str, Any]:
    pred_tokens = normalize(prediction)
    if not pred_tokens or not references:
        return {
            "f1": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "matched_tokens": [],
            "missing_reference_tokens": [],
            "extra_prediction_tokens": pred_tokens,
            "best_reference": "",
        }
    best: Dict[str, Any] = {
        "f1": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "matched_tokens": [],
        "missing_reference_tokens": [],
        "extra_prediction_tokens": pred_tokens,
        "best_reference": "",
    }
    for ref in references:
        ref_tokens = normalize(ref)
        if not ref_tokens:
            continue
        pred_counter = Counter(pred_tokens)
        ref_counter = Counter(ref_tokens)
        overlap = pred_counter & ref_counter
        common = sum(overlap.values())
        precision = common / len(pred_tokens) if pred_tokens else 0.0
        recall = common / len(ref_tokens) if ref_tokens else 0.0
        f1 = 0.0 if not common else 2 * precision * recall / (precision + recall)
        if f1 >= best["f1"]:
            matched = list(overlap.elements())
            missing = list((ref_counter - pred_counter).elements())
            extra = list((pred_counter - ref_counter).elements())
            best = {
                "f1": f1,
                "precision": precision,
                "recall": recall,
                "matched_tokens": matched,
                "missing_reference_tokens": missing,
                "extra_prediction_tokens": extra,
                "best_reference": ref,
            }
    return best

def token_f1(prediction: str, references: Sequence[str]) -> float:
    return float(token_counts(prediction, references)["f1"])

def ngrams(tokens: Sequence[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1)))

def bleu_score(prediction: str, references: Sequence[str], max_n: int = 4) -> float:
    pred_tokens = normalize(prediction)
    ref_token_lists = [normalize(ref) for ref in references if normalize(ref)]
    if not pred_tokens or not ref_token_lists:
        return 0.0
    precisions = []
    for n in range(1, max_n + 1):
        pred_ngrams = ngrams(pred_tokens, n)
        total = sum(pred_ngrams.values())
        if not total:
            precisions.append(1e-9)
            continue
        max_ref_counts: Counter = Counter()
        for ref_tokens in ref_token_lists:
            max_ref_counts |= ngrams(ref_tokens, n)
        overlap = pred_ngrams & max_ref_counts
        precisions.append(max(sum(overlap.values()) / total, 1e-9))
    pred_len = len(pred_tokens)
    closest_ref_len = min(
        (len(ref_tokens) for ref_tokens in ref_token_lists),
        key=lambda ref_len: (abs(ref_len - pred_len), ref_len),
    )
    bp = 1.0 if pred_len > closest_ref_len else math.exp(1 - closest_ref_len / pred_len)
    return float(bp * math.exp(sum(math.log(p) for p in precisions) / max_n))

def rouge_n(prediction: str, references: Sequence[str], n: int) -> float:
    pred_tokens = normalize(prediction)
    if not pred_tokens:
        return 0.0
    pred_ngrams = ngrams(pred_tokens, n)
    if not pred_ngrams:
        return 0.0
    best = 0.0
    for ref in references:
        ref_ngrams = ngrams(normalize(ref), n)
        overlap = sum((pred_ngrams & ref_ngrams).values())
        denom = sum(ref_ngrams.values())
        if denom:
            best = max(best, overlap / denom)
    return float(best)

def lcs_len(a: Sequence[str], b: Sequence[str]) -> int:
    previous = [0] * (len(b) + 1)
    for token_a in a:
        current = [0]
        for j, token_b in enumerate(b, start=1):
            if token_a == token_b:
                current.append(previous[j - 1] + 1)
            else:
                current.append(max(previous[j], current[-1]))
        previous = current
    return previous[-1]

def rouge_l(prediction: str, references: Sequence[str]) -> float:
    pred_tokens = normalize(prediction)
    if not pred_tokens:
        return 0.0
    best = 0.0
    for ref in references:
        ref_tokens = normalize(ref)
        if ref_tokens:
            best = max(best, lcs_len(pred_tokens, ref_tokens) / len(ref_tokens))
    return float(best)

def automatic_metrics(prediction: str, references: Sequence[str], prefix: str) -> Dict[str, Any]:
    counts = token_counts(prediction, references)
    return {
        f"{prefix}_token_precision": counts["precision"],
        f"{prefix}_token_recall": counts["recall"],
        f"{prefix}_token_f1": counts["f1"],
        f"{prefix}_bleu": bleu_score(prediction, references),
        f"{prefix}_rouge1": rouge_n(prediction, references, 1),
        f"{prefix}_rouge2": rouge_n(prediction, references, 2),
        f"{prefix}_rougeL": rouge_l(prediction, references),
        f"{prefix}_matched_tokens": compact_json(counts["matched_tokens"]),
        f"{prefix}_missing_reference_tokens": compact_json(counts["missing_reference_tokens"]),
        f"{prefix}_extra_prediction_tokens": compact_json(counts["extra_prediction_tokens"]),
        f"{prefix}_best_reference": counts["best_reference"],
    }

def parse_response(raw: str) -> Dict[str, Any]:
    match = re.search(r"\{.*\}", raw, flags=re.S)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return {"long_answer": raw.strip(), "short_answer": "", "confidence": None}

def build_prompt(question: str, docs: Sequence[Document]) -> str:
    context_blocks = []
    for i, doc in enumerate(docs, start=1):
        context_blocks.append(
            f"[{i}] sample_id={doc.metadata.get('sample_id', '')} "
            f"source={doc.metadata.get('source', '')}\n{doc.page_content}"
        )
    context = "\n\n".join(context_blocks)
    return (
        "Use the retrieved Natural Questions evidence to answer the question. "
        "Return only valid JSON with keys long_answer, short_answer, confidence, and evidence_sample_ids.\n\n"
        f"Question: {question}\n\nRetrieved evidence:\n{context}\n"
    )
