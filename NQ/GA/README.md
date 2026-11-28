# Per-question GA for Natural Questions

## BM25 comparison on 500 questions

This entry point uses BM25. GA selects candidates using the reference answer for each question. The legacy commands below use hash retrieval.

```bash
cd "/Users/htet/Desktop/ARLM/Sectors/NQ/GA"
PYTHONHASHSEED=0 /Users/htet/anaconda3/bin/python evaluate_nq_ga_rag_bm25.py --max-rows 500 --population 4 --generations 2 --out-dir results_bm25_500
```

For a five-question check, use `--max-rows 5 --out-dir results_bm25_test5`. Repeat the identical 500-question command to resume matching checkpoints.

The comparison uses the first 500 Natural Questions rows, the full saved Wikipedia passage collection, top-k 4, and the same local Llama model. The retrieval settings align across methods. Report scored question counts, judge coverage, and model calls alongside quality scores, since candidate selection and inference budgets differ.

From this directory, run one question:

```bash
/Users/htet/anaconda3/bin/python evaluate_nq_ga_rag.py --max-rows 1 --out-dir results_ga_test1
```

For five, change the arguments to `--max-rows 5 --out-dir results_ga_test5`. To regenerate a completed run's plot and tables, use `--plot-only --out-dir results_ga_test1`. Repeat the original command to resume completed question checkpoints.

The evaluator reads the settings of the saved 500-question RAG baseline. Each question starts independently. The initial dataset instructions and every variant use the same fitted Wikipedia evidence. Parents contribute a short and a long instruction, then local Llama rewrites the pair. Defaults are population 4, two generations, two surviving parents, and seed 7. Duplicates, oversized prompts and invalid offspring are excluded. Candidate answer calls use baseline decoding. Mean short/long reference token F1 selects the winner on that same question; ties favor the earliest candidate, starting with the initial prompt. These are reference-guided selection scores. The baseline joint judge separately rates each distinct selected output.

Open comparison.csv for initial/final prompts, answers, differences and scores. generation_records.jsonl links candidate IDs to exact messages and ancestry. rows/*.json contains the evidence, candidate history, judge prompts/results and separate call counts. quality_metrics.png compares mean scores; both panels show the same joint judge rating divided by five. Failed questions can be retried; completed questions are checkpointed before moving on.

!!!!!!!curretnly two generations

cd "/Users/htet/Desktop/ARLM/Sectors/NQ/GA"
/Users/htet/anaconda3/bin/python evaluate_nq_ga_rag.py --max-rows 500 --generations 2 --out-dir results_ga_500
