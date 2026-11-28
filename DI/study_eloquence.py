#!/usr/bin/env python3
"""Read-only ELOQUENCE profiling. Run: python study_eloquence.py

Requires: pyarrow, pandas, matplotlib, numpy.
Outputs are written under DI/results; source datasets are never changed.
"""
from __future__ import annotations
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

CONFIGS = {
    'NaturalQuestions': ('question', 'ground_truth'),
    'QAConv': ('dialogue', 'answer_info'),
    'SAMSum': ('transcript', 'gt_summary'),
    'Task-Oriented Dialogues': ('summary.dialogue', None),
    'WikiLingua': ('document', None),
}
COLORS = ['#2563eb', '#0d9488', '#9333ea', '#ea580c', '#475569']


def text_content(value):
    """Extract input text without counting speaker names or annotation keys."""
    if value is None:
        return ''
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return ' '.join(text_content(x) for x in value)
    if isinstance(value, dict):
        for key in ('dialogue', 'text'):
            if key in value:
                return text_content(value[key])
        return ''
    return ''


def empty(value):
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, tuple)):
        return len(value) == 0 or all(empty(x) for x in value)
    if isinstance(value, dict):
        return not value or all(empty(x) for x in value.values())
    return False


def type_family(dtype):
    if pa.types.is_struct(dtype):
        return 'Nested record'
    if pa.types.is_list(dtype) or pa.types.is_large_list(dtype):
        return 'List'
    if pa.types.is_boolean(dtype):
        return 'Boolean'
    if pa.types.is_integer(dtype):
        return 'Integer'
    if pa.types.is_floating(dtype):
        return 'Decimal'
    if pa.types.is_string(dtype) or pa.types.is_large_string(dtype):
        return 'Text'
    return str(dtype)


def read_column(files, name):
    values = []
    for file in files:
        table = pq.ParquetFile(file).read(columns=[name])
        # Selecting a nested path preserves its enclosing struct.
        top, *rest = name.split('.')
        if top not in table.column_names:
            raise ValueError(f'{file}: column {name!r} not found')
        for value in table[top].to_pylist():
            for key in rest:
                value = value.get(key) if isinstance(value, dict) else None
            values.append(value)
    return values


def save_plot(fig, output, name):
    fig.savefig(output / f'{name}.png', dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def make_plots(summary, schema, annotations, languages, lengths, output):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.titleweight': 'bold'})
    names = summary['dataset'].tolist()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars = ax.barh(names, summary['rows'], color=COLORS[:len(names)])
    ax.bar_label(bars, fmt='{:,.0f}', padding=5)
    ax.set(xlabel='Rows', title='ELOQUENCE dataset sizes')
    ax.set_xlim(0, summary['rows'].max() * 1.18)
    ax.invert_yaxis()
    save_plot(fig, output, '01_dataset_sizes')

    # Null and blank/empty counts are disjoint: null is excluded from blank count.
    missing = schema[schema['null_count'].gt(0) | schema['blank_or_empty_count'].gt(0)].copy()
    if not missing.empty:
        missing['label'] = missing['dataset'] + ' / ' + missing['column']
        fig, ax = plt.subplots(figsize=(11, max(4, len(missing) * .37)))
        ax.barh(missing['label'], missing['null_percent'], label='Null', color='#dc2626')
        ax.barh(missing['label'], missing['blank_or_empty_percent'],
                left=missing['null_percent'], label='Blank or empty', color='#f59e0b')
        ax.set(xlim=(0, 105), xlabel='Percentage of rows',
               title='Missing values by column (not recursive child-field nulls)')
        ax.invert_yaxis()
        ax.legend()
        save_plot(fig, output, '02_missing_values')

    families = pd.crosstab(schema['dataset'], schema['type_family']).reindex(names)
    fig, ax = plt.subplots(figsize=(10, 5))
    families.plot.barh(stacked=True, ax=ax, colormap='tab20')
    ax.set(xlabel='Number of top-level columns', ylabel='', title='Column type families')
    ax.invert_yaxis()
    ax.legend(title='Type', bbox_to_anchor=(1.02, 1), loc='upper left')
    save_plot(fig, output, '03_column_types')

    if not annotations.empty:
        pivot = annotations.pivot(index='dataset', columns='flag', values='true_percent')
        fig, ax = plt.subplots(figsize=(10, 5))
        pivot.plot.bar(ax=ax, color=['#2563eb', '#0d9488', '#9333ea'])
        ax.set(ylim=(0, 105), ylabel='Rows flagged True (%)', xlabel='',
               title='Existing annotation and evaluation coverage')
        ax.tick_params(axis='x', rotation=15)
        ax.legend(title='Stored flag')
        save_plot(fig, output, '04_annotation_coverage')

    if not languages.empty:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        x = np.arange(len(languages))
        ax.bar(x, languages['available'], label='Available', color='#0d9488')
        ax.bar(x, languages['missing'], bottom=languages['available'], label='Missing', color='#e2e8f0')
        ax.set_xticks(x, languages['language'])
        ax.set(ylabel='Rows', title='WikiLingua target-summary availability')
        ax.legend()
        save_plot(fig, output, '05_wikilingua_languages')

    fig, ax = plt.subplots(figsize=(11, 5))
    groups = [lengths.loc[lengths['dataset'].eq(name), 'input_characters'].to_numpy()
              for name in names]
    # +1 keeps zero-length inputs visible on a log scale.
    ax.boxplot([g + 1 for g in groups], tick_labels=names, showfliers=False)
    ax.set_yscale('log')
    ax.set(ylabel='Input characters + 1 (log scale)',
           title='Input length distributions (outliers hidden; all rows in CSV)')
    ax.tick_params(axis='x', rotation=15)
    save_plot(fig, output, '06_input_lengths')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path,
                        default=Path(__file__).resolve().parent.parent / 'ELOQUENCE-dataset')
    parser.add_argument('--output-dir', type=Path,
                        default=Path(__file__).resolve().parent / 'results')
    args = parser.parse_args()
    root, output = args.data_dir.resolve(), args.output_dir.resolve()
    if not root.is_dir():
        parser.error(f'Dataset folder does not exist: {root}')
    if output == root or root in output.parents:
        parser.error('Output directory must be outside the source dataset folder.')
    output.mkdir(parents=True, exist_ok=True)
    summaries, columns, annotation_rows, language_rows, length_rows, distributions = [], [], [], [], [], []
    inventory = []
    for name, (input_column, reference_column) in CONFIGS.items():
        files = sorted((root / name).glob('*.parquet'))
        if not files:
            raise FileNotFoundError(f'No Parquet files found in {root / name}')
        print(f'Profiling {name} ...', flush=True)
        metadata = [pq.ParquetFile(p) for p in files]
        schema = metadata[0].schema_arrow
        if any(not schema.equals(f.schema_arrow) for f in metadata[1:]):
            raise ValueError(f'{name}: inconsistent schemas across shards')
        n = sum(f.metadata.num_rows for f in metadata)
        ids = None
        for field in schema:
            # Process one column at a time. Never run dataset-supplied Python code.
            nulls = blanks = 0
            for file in files:
                column = pq.ParquetFile(file).read(columns=[field.name])[field.name]
                nulls += column.null_count
                if pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
                    blanks += pc.sum(pc.equal(pc.utf8_trim_whitespace(column), '')).as_py() or 0
                elif pa.types.is_list(field.type) or pa.types.is_large_list(field.type):
                    blanks += pc.sum(pc.equal(pc.list_value_length(column), 0)).as_py() or 0
                del column
            need_values = field.name in ('sample_id', 'sample_idx', 'Human_eval', 'Metrics',
                                         'Graphs_generated', 'dataset_name', 'lang', 'domain') or (
                                         name == 'WikiLingua' and field.name.startswith('summary_'))
            values = read_column(files, field.name) if need_values else []
            columns.append({'dataset': name, 'column': field.name,
                            'arrow_type': str(field.type), 'type_family': type_family(field.type),
                            'rows': n, 'null_count': nulls, 'null_percent': round(nulls / n * 100, 3) if n else 0,
                            'blank_or_empty_count': blanks,
                            'blank_or_empty_percent': round(blanks / n * 100, 3) if n else 0})
            if field.name in ('sample_id', 'sample_idx'):
                ids = [str(v) for v in values]
            if field.name in ('Human_eval', 'Metrics', 'Graphs_generated'):
                true = sum(v is True for v in values)
                annotation_rows.append({'dataset': name, 'flag': field.name, 'true_count': true,
                                        'rows': n, 'true_percent': round(true / n * 100, 3) if n else 0})
            if field.name in ('dataset_name', 'lang', 'domain'):
                for value, count in Counter(str(v) for v in values).items():
                    distributions.append({'dataset': name, 'column': field.name, 'value': value, 'rows': count})
            if name == 'WikiLingua' and field.name.startswith('summary_'):
                missing = sum(empty(v) for v in values)
                language_rows.append({'language': field.name.removeprefix('summary_'),
                                      'available': n - missing, 'missing': missing, 'rows': n})
            del values
        inputs = [text_content(v) for v in read_column(files, input_column)]
        input_counts = Counter(' '.join(s.split()) for s in inputs if s.strip())
        for i, text in enumerate(inputs):
            length_rows.append({'dataset': name, 'sample_id': ids[i] if ids else str(i),
                                'input_characters': len(text), 'input_words': len(text.split())})
        references = {}
        if reference_column:
            values = read_column(files, reference_column)
            if name == 'NaturalQuestions':
                for k in ('short_answers', 'long_answers'):
                    references['missing_' + k] = sum(empty((v or {}).get(k)) for v in values)
            elif name == 'QAConv':
                for k in ('answers', 'span'):
                    references['missing_' + k] = sum(empty((v or {}).get(k)) for v in values)
            else:
                references['missing_reference_summary'] = sum(empty(v) for v in values)
            del values
        if name == 'WikiLingua':
            values = [read_column(files, c) for c in schema.names if c.startswith('summary_')]
            references['all_four_languages_complete'] = sum(all(not empty(v) for v in row) for row in zip(*values))
            del values
        sizes = np.array([len(x) for x in inputs])
        summaries.append({'dataset': name, 'rows': n, 'columns': len(schema),
                          'parquet_files': len(files), 'file_size_mb': round(sum(p.stat().st_size for p in files) / 1e6, 3),
                          'missing_id_rows': sum(x == 'None' or not x.strip() for x in ids) if ids else n,
                          'duplicate_id_excess': n - len(set(ids)) if ids else None,
                          'empty_inputs': sum(not t.strip() for t in inputs),
                          'duplicate_input_excess': sum(c - 1 for c in input_counts.values()),
                          'input_characters_min': int(sizes.min()) if n else 0,
                          'input_characters_median': float(np.median(sizes)) if n else 0,
                          'input_characters_p95': float(np.percentile(sizes, 95)) if n else 0,
                          'input_characters_max': int(sizes.max()) if n else 0,
                          'reference_checks': json.dumps(references)})
        inventory += [{'dataset': name, 'file': str(p.relative_to(root)), 'bytes': p.stat().st_size} for p in files]
    summary, schema_df = pd.DataFrame(summaries), pd.DataFrame(columns)
    annotations = pd.DataFrame(annotation_rows)
    languages, lengths = pd.DataFrame(language_rows), pd.DataFrame(length_rows)
    tables = {'dataset_summary': summary, 'column_schema_and_missing': schema_df,
              'annotation_coverage': annotations, 'wikilingua_languages': languages,
              'input_lengths': lengths, 'source_distributions': pd.DataFrame(distributions),
              'file_inventory': pd.DataFrame(inventory)}
    for filename, frame in tables.items():
        frame.to_csv(output / f'{filename}.csv', index=False)
    make_plots(summary, schema_df, annotations, languages, lengths, output)
    report = ['# ELOQUENCE data overview', '', f'Source: {root}', '',
              f'Total rows: {int(summary.rows.sum()):,}', '',
              'Dataset | Rows | Columns | Empty inputs | Repeated inputs beyond first occurrence',
              '--- | ---: | ---: | ---: | ---:']
    for r in summaries:
        report.append(f"{r['dataset']} | {r['rows']:,} | {r['columns']} | {r['empty_inputs']} | {r['duplicate_input_excess']}")
    report += ['', '## Reference checks', '']
    for r in summaries:
        report.append(f"- {r['dataset']}: {r['reference_checks']}")
    report += ['', '## How to interpret the results', '',
               '- Each Parquet row is an example, not a training batch.',
               '- Nested lists/records preserve dialogue turns, answer lists, spans and scores.',
               '- Nulls and non-null blank strings/zero-length lists are counted separately. These are top-level counts, not recursive child-field checks; selected reference checks are above.',
               '- Annotation flags describe existing annotations. A True flag does not validate annotation quality.',
               '- Repeated inputs are compared after whitespace normalization. Repeated QA questions can have different conversations and are not automatically duplicates. Keep related examples together when splitting.',
               '- Lengths count extracted input text, not prompt length or model tokens. For Natural Questions, all question strings in the list are joined; for TOD, summary.dialogue is used.',
               '- Source data exposes train splits; this script does not create development/test splits.',
               '- Reference labels are normal dataset fields. Avoid exposing test labels through retrieval, revision feedback or answer selection.',
               '- Structural checks do not establish factual correctness or benchmark validity.', '', '## Charts', '']
    for p in sorted(output.glob('0*.png')):
        report += [f'### {p.stem}', '', f'![{p.stem}]({p.name})', '']
    (output / 'REPORT.md').write_text('\n'.join(report) + '\n')
    print(summary.drop(columns=['reference_checks']).to_string(index=False))
    print(f'\nSaved report, 7 CSV tables and charts to: {output}')


if __name__ == '__main__':
    main()
