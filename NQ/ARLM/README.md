# Adaptive-P ARLM on Natural Questions

Run one question first:

```bash
cd "/Users/htet/Desktop/ARLM/Sectors/NQ/ARLM"
/Users/htet/anaconda3/bin/python evaluate_nq_arlm_rag.py --max-rows 1 --prompt-rounds 4 --repl-max-steps 4 --out-dir results_arlm_test1
```

After reviewing the test, use --max-rows 500 and --out-dir results_arlm_500 for 500 questions. Repeat the exact command to resume completed questions. Use --plot-only --out-dir results_arlm_test1 to rebuild outputs.

The fixed score reproduces the original Adaptive-P weights:
0.15 short F1 + 0.20 long F1 + 0.10 short BLEU + 0.10 long BLEU + 0.10 short ROUGE-1 recall + 0.10 long ROUGE-1 recall + 0.20 normalized joint judge.
Weights total 0.95; the raw quality range is 0–0.95. Missing judges fail the attempt instead of changing the denominator. Targets are fixed from the original implementation. This score differs from the mean-F1 selection used by GA/ES/RLM.

Each question starts with its original RAG answer and fresh Adaptive-P state. Scores relative to fixed targets produce reward margins and punishment gaps. Each of four default revisions rewrites the best instructions using the latest feedback, runs a fresh REPL with that feedback, scores the answer and updates the state. Best-score selection includes the original candidate; ties retain the earlier answer. Action feedback also rewards extraction and flags repeated searches and failure to finish within the REPL.

The original old-code feedback builder is reused in adaptive_feedback.py. The new implementation adds explicit Llama instruction rewriting, checkpointing, and the current RLM safeguards. Retrieval uses the current RLM BM25 implementation over existing Wikipedia Chroma passages. The local model, metric formulas and joint judge are inherited from the baseline. Reference-derived scores enter optimization feedback; this is per-question reference-guided assessment.

comparison.csv has the GA/ES column layout, including initial/final instructions, exact user prompts, answers, metrics and prompt_diff. Fitness columns contain the fixed ARLM weighted score. rows/*.json stores every reward/punishment signal, model call, REPL trace and score component. generation_records.jsonl captures candidate prompts. quality_metrics.png uses the established short/long/joint-judge plot style.

Four controller steps per revision can include multiple passage subcalls and fallback aggregation. Model weights are fixed. Testing so far uses simulated responses; run the command above for the first real-model test.

cd "/Users/htet/Desktop/ARLM/Sectors/NQ/ARLM"
/Users/htet/anaconda3/bin/python evaluate_nq_arlm_rag.py --max-rows 1 --prompt-rounds 4 --repl-max-steps 4 --out-dir results_arlm_test1


/Users/htet/anaconda3/bin/python \
  /Users/htet/Desktop/ARLM/Sectors/NQ/ARLM/evaluate_nq_arlm_rag.py \
  --max-rows 500 \
  --out-dir /Users/htet/Desktop/ARLM/Sectors/NQ/ARLM/results_arlm_500_truncation_fix

/Users/htet/anaconda3/bin/python \
  /Users/htet/Desktop/ARLM/Sectors/NQ/ARLM/evaluate_nq_arlm_rag.py \
  --max-rows 5 \
  --out-dir "/Users/htet/Desktop/ARLM/Sectors/NQ/ARLM/results_test5_$(date +%Y%m%d_%H%M%S)"

/Users/htet/anaconda3/bin/python \
  /Users/htet/Desktop/ARLM/Sectors/NQ/ARLM/evaluate_nq_arlm_rag.py \
  --max-rows 500 \
  --out-dir /Users/htet/Desktop/ARLM/Sectors/NQ/ARLM/results_arlm_500_truncation_fix

  