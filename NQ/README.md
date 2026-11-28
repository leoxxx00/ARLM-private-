# Natural Questions CSV export

This folder contains a CSV export of only the downloaded ELOQUENCE Natural Questions dataset.

## Files

- `convert_nq_to_csv.py`: reusable conversion script.
- `natural_questions.csv`: exported dataset, with all original rows and columns in their original order.
- `natural_questions.conversion.json`: original Arrow column types, row/column counts, hashes and verification results.
- `RAG/`: separate evaluation folder, if present; this converter does not change it.

Source file:

```text
/Users/htet/Desktop/ARLM/ELOQUENCE-dataset/NaturalQuestions/train-00000-of-00001.parquet
```

The export contains 502 rows and 16 columns for the current download. The script reads actual source counts, so it also works with a replacement file of the same format.

## Future runs

Open Terminal:

```bash
cd "/Users/htet/Desktop/ARLM/Sectors/NQ"
python3 convert_nq_to_csv.py
```

If the CSV already exists, the script stops to protect it. To intentionally regenerate it:

```bash
python3 convert_nq_to_csv.py --overwrite
```

To keep a separate copy:

```bash
python3 convert_nq_to_csv.py --output "natural_questions_new.csv"
```

Specify another source location if needed:

```bash
python3 convert_nq_to_csv.py \
  --input "/path/to/NaturalQuestions/train-00000-of-00001.parquet" \
  --output "/path/to/natural_questions.csv"
```

Defaults are relative to the script's location, not Terminal's working folder.

## Requirements

Python 3.10 or newer and `pyarrow`. It is already available in the Python environment used for the initial conversion. If missing, install in a separate environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install pyarrow
python convert_nq_to_csv.py --overwrite
```

For future runs in that environment, activate it again with `source .venv/bin/activate`.

## How nested fields are stored

CSV stores text cells rather than native nested structures. Lists and records are serialized as valid JSON:

- `question`: JSON list of question strings.
- `ground_truth`: JSON object containing `short_answers` and `long_answers` lists.
- `llm_response`: JSON object with the stored model answers.
- `prompt`, `evaluation`, `source`, `graphs`: JSON text when populated with lists/records.
- Boolean fields: `true` or `false`.
- Top-level nulls: empty CSV cells.

Commas, quotation marks and line breaks are escaped by Python's CSV writer. JSON uses standard `json.loads`, not `eval` or NumPy `array(...)` text.

CSV cannot preserve every original type or distinguish a top-level null from an empty string. Keep the original Parquet as the authoritative dataset. The script never edits it and checks its SHA-256 hash before and after conversion.

## Read the CSV in Python

This example uses only Python's standard library:

```python
import csv
import json
from pathlib import Path

path = Path('/Users/htet/Desktop/ARLM/Sectors/NQ/natural_questions.csv')
csv.field_size_limit(100_000_000)
with path.open(encoding='utf-8', newline='') as stream:
    rows = list(csv.DictReader(stream))

first = rows[0]
questions = json.loads(first['question'])
gold = json.loads(first['ground_truth'])
print('Rows:', len(rows))
print('Question:', questions[0])
print('Short references:', gold['short_answers'])
print('Long references:', gold['long_answers'])
evaluation = json.loads(first['evaluation']) if first['evaluation'] else None
human_evaluated = first['Human_eval'] == 'true'
```

If using pandas, use `pd.read_csv(path, keep_default_na=False)` and then explicitly decode nested cells using `json.loads`.

## Verification and evaluation notes

The converter verifies the header, row count and every serialized CSV cell against the Parquet source before publishing the CSV. It also writes source/output hashes to the conversion report.

This is a format conversion, not a data-cleaning or answer-generation step. Existing missing annotations remain missing. All source columns are retained, including reference answers and previous model outputs. Keeping gold labels in the dataset is normal; control which columns reach your generation/retrieval prompts when evaluating.

Your older NQ scripts use Parquet by default. CSV readers must decode JSON cells explicitly. Do not assume the old NumPy-style CSV parser is suitable for every JSON field.

If interrupted, the final CSV is not published until verification succeeds. Check the success message and conversion report before using the result. A temporary file may remain after a forced termination.

cd /Users/htet/Desktop/ARLM/Sectors/NQ
export PYTHONHASHSEED=0
py=/Users/htet/anaconda3/bin/python

"$py" RAG/evaluate_nq_rag_bm25.py --max-rows 500 --top-k 4 \
  --out-dir RAG/results_bm25_500

"$py" GA/evaluate_nq_ga_rag_bm25.py --max-rows 500 --population 4 --generations 2 \
  --out-dir GA/results_bm25_500

"$py" ES/evaluate_nq_es_rag_bm25.py --max-rows 500 --population 4 --generations 2 \
  --out-dir ES/results_bm25_500

"$py" RLM/evaluate_nq_rlm_rag.py --max-rows 500 --prompt-rounds 2 --repl-max-steps 4 \
  --out-dir RLM/results_bm25_500

"$py" ARLM/evaluate_nq_arlm_rag.py --max-rows 500 --prompt-rounds 4 --repl-max-steps 4 \
  --out-dir ARLM/results_bm25_500

