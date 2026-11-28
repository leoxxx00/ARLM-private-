# NQ RLM + Wikipedia RAG

## BM25 comparison on 500 questions

The active RLM evaluator already uses BM25. It selects candidates using the reference answer for each question.

```bash
cd "/Users/htet/Desktop/ARLM/Sectors/NQ/RLM"
PYTHONHASHSEED=0 /Users/htet/anaconda3/bin/python evaluate_nq_rlm_rag.py --max-rows 500 --prompt-rounds 2 --repl-max-steps 4 --out-dir results_bm25_500
```

For a five-question check, use `--max-rows 5 --out-dir results_bm25_test5`. Repeat the identical 500-question command to resume matching checkpoints.

The comparison uses the first 500 Natural Questions rows, the full saved Wikipedia passage collection, top-k 4, and the same local Llama model. The retrieval settings align across methods. Report scored question counts, judge coverage, and model calls alongside quality scores, since candidate selection and inference budgets differ.

Run one question:

```bash
cd "/Users/htet/Desktop/ARLM/Sectors/NQ/RLM"
/Users/htet/anaconda3/bin/python evaluate_nq_rlm_rag.py --max-rows 1 --repl-max-steps 4 --prompt-rounds 2 --out-dir results_rlm_prompt_test1
```

Repeat the command to resume completed question checkpoints. Use a new output folder when changing settings. Replot with `--plot-only --prompt-rounds 2 --out-dir results_rlm_prompt_test1`.

The evaluator adapts the named nq_rlm_repl_rag_eval.py action loop. The NQ repl8/repl12/checkpoint variants share its architecture; the focused variant adds question-focused processing, and Adaptive-P adds reference-scored revision. Dataset-specific repl wrappers delegate to their respective evaluator. This implementation uses the standard NQ loop.

A controller selects find_snippets, batch_classify_snippets, sub_RLM, root_aggregate or FINAL_VAR. Subcalls inspect individual retrieved passages; the root synthesizes their results. It is an RLM-inspired fixed-action agent, with no execution of model-written Python. Four is the maximum controller steps, not the number of Llama calls. As in the source, exhausted steps trigger fallback extraction over all passages and aggregation. Repeated subcalls can increase cost.

The initial RAG and RLM use the same fitted Wikipedia passages, local model and baseline run settings. Ground truth is used after generation for candidate selection, metrics and the joint judge. The root receives the original short/long instructions. Each prompt-revision round runs a fresh REPL loop with revised instructions. Mean short/long reference F1 selects the winner, including the original RAG candidate. This is reference-guided selection.

comparison.csv stores initial/final prompts, instructions, answers and metrics. generation_records.jsonl stores all model messages. rows/*.json contains the external evidence environment, action history, subresults, judgments and call counts. quality_metrics.png uses the GA/ES plot layout. final_prompt is the root aggregation or final-action prompt; it contains the revised instruction and subresults if an RLM candidate wins. If the original wins, its exact original prompt is retained.

Validation so far is simulated execution and export. A real local-model test is still required.

The comparison.csv column names and order match GA/ES exactly. initial_instructions and final_instructions contain the editable instruction pair, while initial_prompt and final_prompt contain the exact generation user messages. rows/*.json also records every REPL attempt and its calls. Defaults are two prompt revisions, each with at most four controller steps plus passage calls/fallback. Use a new results folder for this protocol.

cd "/Users/htet/Desktop/ARLM/Sectors/NQ/RLM"
/Users/htet/anaconda3/bin/python evaluate_nq_rlm_rag.py --max-rows 1 --prompt-rounds 2 --repl-max-steps 4 --out-dir results_rlm_prompt_test1

## Evidence fixes
The revised evaluator ranks the existing Wikipedia passages with BM25 instead of the baseline's hash-vector search. It uses only question text for retrieval. The initial RAG and revised RLM in each new run receive the same ranked passages, but results are a new retrieval condition and should not be attributed to RLM alone when compared with old GA/ES runs.

Evidence instructions explicitly handle unrelated passages, unsupported negation, and insufficient information. The joint judge now explicitly checks central contradictions and wrong entities/locations. Judge outputs retain exact messages. The controller keeps two recent history events; repeated actions trigger a logged progress guard toward extraction and aggregation.

Reference F1 still selects candidates, so lexical selection can retain factual mistakes. The stricter judge is a diagnostic, not a guaranteed factual validator.

cd "/Users/htet/Desktop/ARLM/Sectors/NQ/RLM"
/Users/htet/anaconda3/bin/python evaluate_nq_rlm_rag.py --max-rows 5 --prompt-rounds 2 --repl-max-steps 4 --out-dir results_bm25_test5

