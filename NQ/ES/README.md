# Natural Questions ES + RAG

## BM25 comparison on 500 questions

This entry point uses BM25. ES selects candidates using the reference answer for each question. The legacy commands below use hash retrieval.

```bash
cd "/Users/htet/Desktop/ARLM/Sectors/NQ/ES"
PYTHONHASHSEED=0 /Users/htet/anaconda3/bin/python evaluate_nq_es_rag_bm25.py --max-rows 500 --population 4 --generations 2 --out-dir results_bm25_500
```

For a five-question check, use `--max-rows 5 --out-dir results_bm25_test5`. Repeat the identical 500-question command to resume matching checkpoints.

The comparison uses the first 500 Natural Questions rows, the full saved Wikipedia passage collection, top-k 4, and the same local Llama model. The retrieval settings align across methods. Report scored question counts, judge coverage, and model calls alongside quality scores, since candidate selection and inference budgets differ.

Run one question first:

```bash
cd "/Users/htet/Desktop/ARLM/Sectors/NQ/ES"
/Users/htet/anaconda3/bin/python evaluate_nq_es_rag.py --max-rows 1 --out-dir results_es_test1
```

For five or 500 questions, set `--max-rows` to the desired count and use a separate output folder. Repeat the same command to resume completed questions. To rebuild the tables and chart:

```bash
/Users/htet/anaconda3/bin/python evaluate_nq_es_rag.py --plot-only --out-dir results_es_test1
```

The evaluator uses the GA experiment’s NQ dataset, baseline run configuration, Chroma database, local Llama, decoding settings, metrics and joint judge. Each question has its own search. With defaults, generation 1 evaluates the original prompt and attempts three single-parent mutations. The best two survive. Generation 2 attempts two new children, one per surviving parent when both are available. Each child inherits both instructions from a single parent and Llama rewrites them. Select the best two from the parents and valid children together. The default is a (2 + 2) update following initialization. Equal fitness favors the earlier candidate. Invalid or duplicate children are excluded; the call counts record actual work.

Fitness is mean short/long token F1 against the reference for that question. The winner is therefore reference-guided. Evidence text and order stay fixed throughout the search.

Open comparison.csv for initial_prompt, final_prompt, prompt_diff, answers and scores. generation_records.jsonl records exact messages, candidate IDs and parentage. rows/*.json stores question checkpoints, retrieved evidence, judge outputs and call counts. quality_metrics.png follows the GA layout: initial and ES-selected panels, blue short-answer bars, orange long-answer bars and a green normalized joint judge.

cd "/Users/htet/Desktop/ARLM/Sectors/NQ/ES"
/Users/htet/anaconda3/bin/python evaluate_nq_es_rag.py --max-rows 1 --out-dir results_es_test1
