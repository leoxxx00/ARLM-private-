#!/usr/bin/env python3
"""Convert only Natural Questions to UTF-8 CSV; preserve the Parquet source.

Run: python3 convert_nq_to_csv.py
Requires: pyarrow (python3 -m pip install pyarrow).
"""
import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import tempfile

import pyarrow.parquet as pq


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def encode(value):
    if value is None:
        return ''
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    if isinstance(value, bool):
        return 'true' if value else 'false'
    return str(value)


def source_rows(path):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
        yield from batch.to_pylist()


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path,
                        default=here.parent.parent / 'ELOQUENCE-dataset' / 'NaturalQuestions' / 'train-00000-of-00001.parquet')
    parser.add_argument('--output', type=Path, default=here / 'natural_questions.csv')
    parser.add_argument('--overwrite', action='store_true', help='Replace an existing exported CSV.')
    args = parser.parse_args()
    source, target = args.input.resolve(), args.output.resolve()
    if not source.is_file():
        parser.error(f'Source file not found: {source}')
    if source == target or target.suffix.lower() != '.csv':
        parser.error('Output must be a separate .csv file.')
    if target.exists() and not args.overwrite:
        parser.error(f'Output exists: {target}. Use --overwrite or a different --output.')
    before = digest(source)
    parquet = pq.ParquetFile(source)
    names = parquet.schema_arrow.names
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix='nq_export_', suffix='.tmp', dir=target.parent)
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=names)
            writer.writeheader()
            for row in source_rows(source):
                writer.writerow({key: encode(row[key]) for key in names})
        # Verify every cell against the source serialization before publishing.
        csv.field_size_limit(100_000_000)
        count = 0
        with temp.open(encoding='utf-8', newline='') as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != names:
                raise ValueError('Exported columns do not match the source.')
            sentinel = object()
            for actual, expected in itertools.zip_longest(reader, source_rows(source), fillvalue=sentinel):
                if actual is sentinel or expected is sentinel:
                    raise ValueError('Exported row count does not match the source.')
                if actual != {key: encode(expected[key]) for key in names}:
                    raise ValueError(f'Exported cell mismatch at row {count + 1}.')
                count += 1
        if count != parquet.metadata.num_rows or digest(source) != before:
            raise ValueError('Source changed during conversion or row count differs.')
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)
    report = {'source': str(source), 'csv': str(target), 'rows': count,
              'columns': len(names), 'source_sha256': before, 'csv_sha256': digest(target),
              'every_csv_cell_verified': True, 'original_unchanged': True,
              'schema': {field.name: str(field.type) for field in parquet.schema_arrow},
              'encoding': 'UTF-8; lists and records are JSON text; booleans true/false; top-level nulls empty.',
              'limitation': 'CSV does not preserve nested types or distinguish null from empty string; retain original Parquet.'}
    target.with_suffix('.conversion.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Saved: {target}\nVerified: {count:,} rows, {len(names)} columns. Original unchanged.')


if __name__ == '__main__':
    main()
