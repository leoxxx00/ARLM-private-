#!/usr/bin/env python3
"""Evaluate questions against the full prebuilt persistent Wikipedia Chroma DB.
Run: python3 run_wikipedia_rag.py --max-rows 5 --out-dir results_chroma_test5
Build the database first with python3 build_chroma_db.py.
"""
from pathlib import Path
import argparse
import csv
import html
import json
import subprocess
import sys


def preflight(data,model,db_dir,max_rows):
    if not data.is_file():raise ValueError(f'NQ CSV missing: {data}')
    if not model.is_file():raise ValueError(f'Local model missing: {model}')
    from build_chroma_db import open_database
    store,manifest=open_database(db_dir)
    urls=set(manifest['source_urls']);ids=[];missing=[]
    csv.field_size_limit(100_000_000)
    with data.open(encoding='utf-8',newline='') as stream:
        for index,row in enumerate(csv.DictReader(stream)):
            if max_rows and index>=max_rows:break
            ids.append(row['sample_id'])
            sources={html.unescape(u).replace('wikipedia.org//','wikipedia.org/') for u in json.loads(row['source'])}
            if not sources or not sources.issubset(urls):missing.append(row['sample_id'])
    if not ids or len(ids)!=len(set(ids)):raise ValueError('Selected questions must have unique IDs and at least one row.')
    return len(ids),manifest,missing


def main():
    here=Path(__file__).resolve().parent;arlm=here.parents[2]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=here.parent/'natural_questions.csv')
    p.add_argument('--model-path',type=Path,default=arlm/'Model/Meta-Llama-3-8B-Instruct.Q4_K_M.gguf')
    p.add_argument('--db-dir',type=Path,default=here/'chroma_wikipedia')
    p.add_argument('--max-rows',type=int,default=500,help='0 = all dataset questions')
    p.add_argument('--out-dir',type=Path)
    p.add_argument('--top-k',type=int,default=4)
    p.add_argument('--n-ctx',type=int,default=4096)
    p.add_argument('--n-gpu-layers',type=int,default=-1)
    p.add_argument('--check-only',action='store_true')
    a=p.parse_args()
    if a.max_rows<0 or a.top_k<1:p.error('Invalid row count or top-k.')
    try:rows,manifest,missing=preflight(a.input,a.model_path,a.db_dir,a.max_rows)
    except (ValueError,KeyError,OSError) as error:p.error(str(error))
    print(f'Questions: {rows}; persistent database: {manifest["chunk_count"]:,} passages from {manifest["article_count"]} articles.',flush=True)
    if missing:print(f'Notice: {len(missing)} questions lack their known source article; they will still search the full database and be scored.',flush=True)
    print('Generation evidence: downloaded article text only. Ground truth: evaluation only.',flush=True)
    if a.check_only:
        print('Preflight passed; Llama not run.');return
    out=(a.out_dir or here/f'results_chroma_{rows}').resolve()
    command=[sys.executable,str(here/'evaluate_nq_rag.py'),'--input',str(a.input.resolve()),
             '--model-path',str(a.model_path.resolve()),'--db-dir',str(a.db_dir.resolve()),
             '--max-rows',str(a.max_rows),'--out-dir',str(out),'--top-k',str(a.top_k),
             '--n-ctx',str(a.n_ctx),'--n-gpu-layers',str(a.n_gpu_layers)]
    raise SystemExit(subprocess.run(command,check=False).returncode)


if __name__=='__main__':main()
