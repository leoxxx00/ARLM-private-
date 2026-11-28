# Natural Questions — persistent Chroma RAG over all downloaded articles

## BM25 comparison on 500 questions

BM25 ranks the stored Wikipedia passages by question text. The baseline uses reference answers only for evaluation. The older hash-retrieval workflow is documented below.

```bash
cd "/Users/htet/Desktop/ARLM/Sectors/NQ/RAG"
PYTHONHASHSEED=0 /Users/htet/anaconda3/bin/python evaluate_nq_rag_bm25.py --max-rows 500 --top-k 4 --out-dir results_bm25_500
```

For a five-question check, use `--max-rows 5 --out-dir results_bm25_test5`. Repeat the identical 500-question command to resume matching checkpoints.

The comparison uses the first 500 Natural Questions rows, the full saved Wikipedia passage collection, top-k 4, and the same local Llama model. The retrieval settings align across methods. Report scored question counts, judge coverage, and model calls alongside quality scores, since candidate selection and inference budgets differ.

## Current workflow

```text
All JSON article files in corpus_wikipedia_all/articles
    -> chunk their article TEXT
    -> build a persistent Chroma database on disk

NQ question -> search that SAME full database -> local Llama generates a NEW answer
            -> compare with ground truth -> local judge -> save metrics and plots
```

**Ground-truth annotations are used only after generation for evaluation.** The database builder does not read the NQ CSV, its question/answer records, or previous model responses. It indexes the extracted `text` of every valid downloaded article, with source URL/revision metadata. Relevant article facts can naturally match reference answers; that is normal RAG evidence.

Every test uses the full saved database. Selecting five questions changes only which questions are evaluated; it does NOT rebuild a five-article index.

## Database and paths

```text
Article input:
/Users/htet/Desktop/ARLM/Sectors/NQ/RAG/corpus_wikipedia_all/articles

Persistent database root:
/Users/htet/Desktop/ARLM/Sectors/NQ/RAG/chroma_wikipedia

NQ questions and evaluation references:
/Users/htet/Desktop/ARLM/Sectors/NQ/natural_questions.csv

Local model:
/Users/htet/Desktop/ARLM/Model/Meta-Llama-3-8B-Instruct.Q4_K_M.gguf
```

The current database contains **497 articles and 11,495 passages**, using 220-word chunks with 40-word overlap. Chroma uses the original 384-dimensional signed word-hashing embeddings and L2 distance, without an embedding model download.

The root `manifest.json` identifies the active database version directory, source URLs, content hashes, passage/article counts and embedding fingerprint. Actual Chroma storage is in the `db_<fingerprint>` subfolder. Keep the manifest and version folder together. Evaluation opens the database; it does not populate or delete it.

## Step 1: build or update the database

```bash
cd "/Users/htet/Desktop/ARLM/Sectors/NQ/RAG"
python3 build_chroma_db.py
```

This reads ALL available article JSON files, verifies their text checksums, chunks text, stores it in Chroma, and verifies every stored passage ID/content hash. The source articles and earlier results are unchanged.

Preview counts without building:

```bash
python3 build_chroma_db.py --dry-run
```

Repeating a build with the same article text/settings reuses the existing database. If articles or chunk settings change, a new version is built and activated only after verification. Earlier versions are retained; do not delete a version while an evaluation is using it.

## Step 2: five-question test against the FULL database

```bash
python3 run_wikipedia_rag.py --max-rows 5 \
  --out-dir results_chroma_all_articles_test5
```

Check readiness without Llama inference:

```bash
python3 run_wikipedia_rag.py --max-rows 5 --check-only
```

Choose a new result folder for a fresh experiment or after code/data/database changes. Running the identical command resumes matching successful checkpoints.

## Step 3: evaluate 500 questions when ready

```bash
python3 run_wikipedia_rag.py --max-rows 500 \
  --out-dir results_chroma_all_articles_500
```

All 502 questions:

```bash
python3 run_wikipedia_rag.py --max-rows 0 \
  --out-dir results_chroma_all_articles_502
```

Both commands search the SAME full persistent database. No automatic full evaluation starts after a five-question test.

## Missing source articles do not block evaluation

At build time, 497 of 498 requested source revisions were available. The Flag_of_Earth revision was missing. The database intentionally contains all AVAILABLE downloaded article text. It is complete as an index of those files, while the original download remains incomplete.

Questions whose known source is absent are still asked and scored against the available database. `source_article_available` records whether all known source URLs for a question exist in the database; `own_source_retrieved` records whether retrieval actually returned a passage from one of them. These are diagnostics, not answer selection criteria. Ground truth never supplies missing evidence.

To retry downloading additional articles:

```bash
python3 download_all_articles.py
```

The downloader can still report unavailable revisions. Regardless of its final status, after any new article files are successfully downloaded, run `python3 build_chroma_db.py` again to update the database from all available files. No complete `corpus.jsonl` is required by the new database workflow. Historical revision substitutions must be explicit rather than silently using a different article or answer annotation.

## Active code files

| File | Purpose |
|---|---|
| `build_chroma_db.py` | Build/verify the persistent index; also provides the shared database opener |
| `run_wikipedia_rag.py` | Recommended evaluation entry point and preflight checks |
| `evaluate_nq_rag_bm25.py` | BM25 entry point for the five-method comparison |
| `evaluate_nq_rag.py` | Question retrieval, local generation, reference-based scoring and judging |
| `legacy_helpers.py` | Original metrics, generation-prompt helper and word-hashing embeddings |
| `plot_nq_rag.py` | Main plots, called automatically |
| `plot_all_metrics.py` | All numeric metrics and diagnostics, called automatically |
| `download_all_articles.py` | Optional article download/extraction; no model inference |
| `requirements.txt` | Python dependencies |

Earlier code/guides are preserved under `../RAG_backup_unused/persistent_chroma_update`. Do not use backup versions for this workflow. The active evaluator no longer offers answer-containing reference retrieval or the old `--corpus` option. Use `--db-dir` for another prebuilt database root.

## Generation and evaluation

Generation receives the current question, retrieved article passages, and ONLY the original `prompt.answering` instructions. It returns constrained JSON with short/long answers, confidence and citations restricted to retrieved document IDs. Ground-truth annotations, dataset evaluation prompts and historical LLM outputs are excluded from generation.

The model is the existing Llama 3 8B Instruct Q4_K_M. Defaults: top-k 4, 4,096-token context, 512-token answer budget, 320-token judge budget, answer temperature 0.2, judge temperature 0, seed 7 and GPU layers -1. No training, RLM, ARLM, GA, ES or repeated answer-revision loop is used. The same local model acts as a reference-aware judge after generation; its scores do not feed back into answering.

## Metrics and outputs

Original metric definitions remain unchanged: short/long precision, recall, F1, BLEU-4 and recall-based ROUGE-1/2/L, short exact match and reference containment. Other outputs include judge 0–5, legacy overlap/judge aggregate, source availability/retrieval, JSON/citation validity, token use and generation/judge/total runtime. Stored historical answers are scored separately as `baseline_*`, not used as a fresh no-RAG control.

Results include the run configuration and database fingerprint, per-question checkpoints, full generation messages/schema, retrieved text/URLs, generated answers, scoring references, judge responses, trace/summary CSVs, reports and plots. Check row counts, `complete`, answer validity and judge coverage. Source hashes/fingerprints prevent accidental resume against a changed database.

Plots only (no inference):

```bash
python3 plot_nq_rag.py --results results_chroma_all_articles_test5
python3 plot_all_metrics.py --results results_chroma_all_articles_test5
```

Do not run two evaluations into the same result folder. If interrupted, repeat the identical command to resume; use a new output folder after changes. Neither evaluation script deletes the persistent collection.

## Research limitations

The articles come from known dataset source URLs, so this is a source-selected Wikipedia corpus, not unrestricted web search. One missing article is reported, not hidden. Word hashing is a lexical baseline rather than learned semantic retrieval. Wikipedia and references can contain errors. The judge is not independent. Original ASCII tokenization, short-answer BLEU-4 and recall-based ROUGE have limitations. The arithmetic fusion is not a validated factuality metric, and valid citation IDs do not guarantee that claims are supported.

## Dependencies and warnings

Use the existing working Python environment or a separate virtual environment with `requirements.txt`; avoid unnecessary upgrades to Anaconda base. Database building and evaluation are offline and never download the model. Only the article downloader needs network access.

Chroma telemetry `capture()` warnings and the model's 4,096-vs-8,192 context message were nonfatal in earlier tests. Missing/inconsistent Chroma manifests, content hashes or collection counts are actual errors and should be fixed by rebuilding or choosing the correct database path.

## Verified five-question test against all indexed articles

The completed test is saved in `results_chroma_all_articles_test5`. It used the full persistent database of 497 articles and 11,495 passages, not a five-article subset.

- 5/5 answer JSON objects and 5/5 judge outputs were valid.
- All returned citation IDs were valid; no completion was truncated.
- The database was reopened afterward and still contained all 11,495 passages.
- All retrieved contexts were checked against their persisted article passages. All 70 answer metric values were recomputed and matched.
- Short F1: 0.408; long F1: 0.180; judge mean: 2.8/5.
- Only 1/5 questions retrieved a passage from its known source article. This indicates weak retrieval quality with the original word-hashing baseline; technical completion does not mean the answers were correct.
- The restored plotting layout produces 19 charts. No 500-question evaluation was started.

## Combined metrics and LLM-as-judge plots

The original grouped-bar style is restored. `plots/09_all_answer_quality_metrics.png` shows current RAG precision, recall, F1, BLEU-4, ROUGE-1/2/L recall and LLM-as-judge together. The judge is divided by 5 to share the 0–1 axis; its mean is 2.8/5 = 0.56. It grades the joint answer, so it appears as one green bar rather than separate short/long bars.

`plots/10_stored_output_metrics.png` shows historical short/long metrics with the original dataset's recorded short/long LLM judges. These judge means are 4.4/5 and 4.8/5 (0.88 and 0.96 normalized). They use a different grader/protocol from the current run. Historical and current results remain separate.

Only plotting changed; saved answers, evaluation formulas and judge outputs were reused. The question-axis version is backed up in `../RAG_backup_unused/question_axis_plot_version`.

To regenerate the plots without running the model:

```bash
python3 plot_nq_rag.py --results results_chroma_all_articles_test5
python3 plot_all_metrics.py --results results_chroma_all_articles_test5
```

## Correlation heatmaps

`16_answer_metric_correlations.png` compares all 14 short/long answer metrics and the joint LLM judge. `17_all_numeric_metric_correlations.png` includes every numeric field, including historical scores and diagnostics. Pearson correlations use at least three paired observations; gray cells are undefined for constant columns or insufficient data. Correlation matrices and pair-count CSVs are saved beside the results. With only five questions these correlations are exploratory. Regenerate with `python3 plot_all_metrics.py --results results_chroma_all_articles_test5`.




cd "/Users/htet/Desktop/ARLM/Sectors/NQ/RAG"
/Users/htet/anaconda3/bin/python run_wikipedia_rag.py --max-rows 5 --out-dir "results_test5_$(date +%Y%m%d_%H%M%S)"

cd "/Users/htet/Desktop/ARLM/Sectors/NQ/RAG"
/Users/htet/anaconda3/bin/python run_wikipedia_rag.py --max-rows 500 --out-dir results_chroma_all_articles_500
