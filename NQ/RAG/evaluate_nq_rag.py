#!/usr/bin/env python3
"""Local Llama + RAG only. Search a prebuilt persistent Chroma DB of all downloaded Wikipedia article text.
Run python3 evaluate_nq_rag.py --help. No downloads, RLM, GA or ES.
"""
from __future__ import annotations
import argparse
import hashlib
import html
import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('ANONYMIZED_TELEMETRY', 'False')

import pandas as pd
import pyarrow.parquet as pq
from langchain_core.documents import Document
from legacy_helpers import automatic_metrics, normalize, parse_response, build_prompt
from build_chroma_db import open_database

SYSTEM = 'You are a helpful local AI assistant.'
JUDGE_SYSTEM = 'You are a strict but fair LLM-as-judge evaluator.'
JUDGE_SCHEMA = {'type':'object', 'properties': {
    'score_0_to_5': {'type':'number','enum':[0,0.5,1,1.5,2,2.5,3,3.5,4,4.5,5]},
    'verdict': {'type':'string','maxLength':60},
    'token_level_notes': {'type':'string','maxLength':120},
    'missing_facts': {'type':'array','items':{'type':'string','maxLength':100},'maxItems':1},
    'hallucinations': {'type':'array','items':{'type':'string','maxLength':100},'maxItems':1}},
    'required':['score_0_to_5','verdict','token_level_notes','missing_facts','hallucinations'],
    'additionalProperties':False}
ANSWER_SCHEMA = {'type':'object','properties':{
    'short_answer':{'type':'string'},
    'long_answer':{'type':'string'},
    'confidence':{'type':'number','enum':[0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1]},
    'evidence_sample_ids':{'type':'array','items':{'type':'string'},'maxItems':4}},
    'required':['short_answer','long_answer','confidence','evidence_sample_ids'],'additionalProperties':False}
PROTOCOL = 'Local Llama + persistent Chroma RAG over all available downloaded Wikipedia articles; ground truth only for evaluation.'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    os.replace(temp, path)


def extract_answering_instructions(prompt_records):
    """Whitelist generation instructions; never return the evaluation prompt."""
    if not isinstance(prompt_records,list) or not prompt_records or not isinstance(prompt_records[0],dict):
        raise ValueError('Missing original dataset prompt metadata.')
    entry=prompt_records[0]
    answering=entry.get('answering')
    if not isinstance(answering,dict) or any(not isinstance(answering.get(k),str) or not answering[k].strip()
                                           for k in ('short_answer','long_answer')):
        raise ValueError('Missing original short/long generation instructions.')
    # Multiple distinct generation records need an explicit choice rather than silently mixing runs.
    if any(not isinstance(x,dict) or x.get('answering')!=answering for x in prompt_records[1:]):
        raise ValueError('Ambiguous original generation prompts in this row.')
    return {k:answering[k] for k in ('short_answer','long_answer')},str(entry.get('model',''))


def build_generation_prompt(question,docs,answering):
    return (
        'Apply the original dataset instructions below to the corresponding answer string values. '
        'The outer response must still be the required JSON object; do not add prose outside JSON. '
        'Use the retrieved source passages as evidence.\n\n'
        'Original short-answer instruction:\n'+answering['short_answer']+'\n\n'
        'Original long-answer instruction:\n'+answering['long_answer']+'\n\n'
        +build_prompt(question,docs)
    )


def load_data(path, max_rows):
    if path.suffix.lower() == '.csv':
        frame = pd.read_csv(path, keep_default_na=False)
        rows = frame.to_dict('records')
        for r in rows:
            for key in ('question', 'ground_truth', 'llm_response', 'source', 'prompt'):
                r[key] = json.loads(r[key]) if r.get(key) else None
    else:
        rows = pq.ParquetFile(path).read().to_pylist()
    if max_rows:
        rows = rows[:max_rows]
    ids = []
    for r in rows:
        r['sample_id'] = str(r['sample_id'])
        q = r['question']
        r['question'] = q[0] if isinstance(q, list) and q else q
        gt = r.get('ground_truth')
        if not isinstance(r['question'], str) or not r['question'].strip():
            raise ValueError(f'Empty question: {r["sample_id"]}')
        if not isinstance(gt, dict) or any(not isinstance(gt.get(k), list) or not gt[k]
                                          or any(not isinstance(t, str) or not t.strip() for t in gt[k])
                                          for k in ('short_answers', 'long_answers')):
            raise ValueError(f'Invalid references: {r["sample_id"]}')
        r['answering_instructions'], r['original_prompt_model'] = extract_answering_instructions(r.get('prompt'))
        ids.append(r['sample_id'])
    if not rows or len(ids) != len(set(ids)):
        raise ValueError('Dataset must contain rows with unique sample IDs.')
    return rows


def source_urls(row):
    return {html.unescape(u).replace('wikipedia.org//','wikipedia.org/') for u in row.get('source',[])}


def prompt_tokens(llm, messages):
    text = '<|begin_of_text|>' + ''.join(
        '<|start_header_id|>' + m['role'] + '<|end_header_id|>\n\n' + m['content'] + '<|eot_id|>'
        for m in messages) + '<|start_header_id|>assistant<|end_header_id|>\n\n'
    return len(llm.tokenize(text.encode(), add_bos=False, special=True))


def fit_retrieval(llm, question, docs, n_ctx, reserve, answering):
    used = [Document(page_content=d.page_content, metadata=dict(d.metadata)) for d in docs]
    changed = False
    while True:
        prompt = build_generation_prompt(question, used, answering)
        messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt}]
        if prompt_tokens(llm, messages) + reserve + 32 <= n_ctx:
            return used, messages, changed
        lengths = [len(llm.tokenize(d.page_content.encode(), add_bos=False)) for d in used]
        index = max(range(len(lengths)), key=lengths.__getitem__)
        if lengths[index] < 64:
            raise ValueError('Question/template cannot fit in the context window.')
        tokens = llm.tokenize(used[index].page_content.encode(), add_bos=False)
        used[index].page_content = llm.detokenize(tokens[:max(32, len(tokens)-128)]).decode('utf-8', errors='ignore')
        changed = True


def judge(llm, row, answer, args):
    gt = {key: list(row['ground_truth'][key]) for key in ('short_answers','long_answers')}
    clipped = False
    while True:
        prompt = ('You are grading a question-answering response. Compare the response '
                  'to the reference answers. Return only valid JSON with keys '
                  'score_0_to_5, verdict, token_level_notes, missing_facts, hallucinations. '
                  'Keep notes brief, with at most one short item per list. No markdown or extra explanation.\n\n'
                  f'Question: {row["question"]}\n'
                  f'Reference short answers: {json.dumps(gt["short_answers"], ensure_ascii=False)}\n'
                  f'Reference long answers: {json.dumps(gt["long_answers"], ensure_ascii=False)}\n'
                  f'Model response: {json.dumps(answer, ensure_ascii=False)}\n')
        messages = [{'role':'system','content':JUDGE_SYSTEM}, {'role':'user','content':prompt}]
        if prompt_tokens(llm, messages) + args.judge_max_tokens + 32 <= args.n_ctx:
            break
        options = [(len(llm.tokenize(t.encode(), add_bos=False)), k, i)
                   for k, texts in gt.items() for i, t in enumerate(texts)]
        length, key, index = max(options)
        if length < 64:
            raise ValueError('Judge prompt cannot fit the context window.')
        tokens = llm.tokenize(gt[key][index].encode(), add_bos=False)
        gt[key][index] = llm.detokenize(tokens[:max(32, length-128)]).decode('utf-8', errors='ignore')
        clipped = True
    response = llm.create_chat_completion(messages=messages, temperature=0.0,
                                          max_tokens=args.judge_max_tokens, seed=args.seed,
                                          response_format={'type':'json_object','schema':JUDGE_SCHEMA})
    raw = response['choices'][0]['message']['content'] or ''
    parsed = parse_response(raw)
    value = parsed.get('score_0_to_5')
    try:
        score = float(value)
        if isinstance(value, bool) or not math.isfinite(score) or not 0 <= score <= 5:
            score = None
    except (ValueError, TypeError):
        score = None
    return {'llm_judge_score_0_to_5': score, 'llm_judge_json': json.dumps(parsed),
            'raw_judge_response': raw, 'judge_prompt': prompt,
            'judge_references_truncated': clipped,
            'judge_parse_ok': score is not None,
            'judge_finish_reason': response['choices'][0].get('finish_reason'),
            'judge_completion_tokens': response.get('usage', {}).get('completion_tokens')}


def assess(row, answer):
    gt = row['ground_truth']
    short = answer['short_answer']; long = answer['long_answer']
    result = {'short_exact_match': int(bool(normalize(short)) and normalize(short) in [normalize(s) for s in gt['short_answers']]),
              'short_contains_any_gt': int(any(r.lower() in short.lower() for r in gt['short_answers']))}
    for prefix, text, refs in [('rag_short', short, gt['short_answers']), ('rag_long', long, gt['long_answers'])]:
        result.update(automatic_metrics(text, refs, prefix))
    historical = row.get('llm_response') or {}
    for kind in ('short','long'):
        result.update(automatic_metrics(str(historical.get(kind + '_answer', '')), gt[kind + '_answers'], 'baseline_' + kind))
    return result


def export(out, rows, planned, *, method='LLAMA3_RAG_PERSISTENT_WIKIPEDIA_CHROMA',
           protocol=PROTOCOL):
    frame = pd.DataFrame(rows)
    temp = out / 'traces.csv.tmp'
    frame.to_csv(temp, index=False)
    os.replace(temp, out / 'nq_rag_llama_assessment_traces.csv')
    ok = frame[frame['status'].eq('ok')]
    summary = {'method': method, 'protocol': protocol,
               'rows_planned': planned, 'rows_evaluated': len(ok), 'rows_failed': len(frame)-len(ok),
               'complete': len(frame) == planned and len(ok) == planned}
    judge_required = bool(frame.get('judge_required', pd.Series(False,index=frame.index)).any())
    valid_judges = int(pd.to_numeric(ok.get('llm_judge_score_0_to_5', pd.Series(dtype=float)),errors='coerce').notna().sum())
    summary['judge_required'] = judge_required
    summary['judge_valid_rows'] = valid_judges
    summary['judge_missing_rows'] = len(ok)-valid_judges if judge_required else 0
    summary['complete'] = summary['complete'] and (not judge_required or valid_judges == planned)
    metrics = [c for c in ok if c.startswith(('rag_', 'baseline_')) and c.endswith(
        ('token_f1','token_precision','token_recall','bleu','rouge1','rouge2','rougeL'))]
    metrics += [c for c in ['short_exact_match','short_contains_any_gt','own_source_retrieved', 'source_article_available', 'answer_json_valid', 'evidence_ids_valid',
                           'elapsed_seconds','generation_seconds','judge_seconds','estimated_lm_calls',
                           'faithfulness_fused_score','llm_judge_score_0_to_5'] if c in ok]
    for c in metrics:
        values = pd.to_numeric(ok[c], errors='coerce')
        summary[c] = values.mean()
        summary[c + '_valid_rows'] = values.count()
    pd.DataFrame([summary]).to_csv(out/'nq_rag_llama_summary.csv', index=False)


def main(*, open_store=open_database, protocol=PROTOCOL,
         method='LLAMA3_RAG_PERSISTENT_WIKIPEDIA_CHROMA',
         default_out='results_chroma', retrieval_sources=()):
    here = Path(__file__).resolve().parent
    arlm = here.parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=arlm/'Sectors/NQ/natural_questions.csv')
    parser.add_argument('--model-path', type=Path, default=arlm/'Model/Meta-Llama-3-8B-Instruct.Q4_K_M.gguf')
    parser.add_argument('--out-dir', type=Path, default=None)
    parser.add_argument('--db-dir', type=Path, default=here/'chroma_wikipedia')
    parser.add_argument('--max-rows', type=int, default=0, help='0 = all rows. Every selected question searches the same full persistent database.')
    parser.add_argument('--top-k', type=int, default=4)
    parser.add_argument('--n-ctx', type=int, default=4096)
    parser.add_argument('--n-threads', type=int, default=8)
    parser.add_argument('--n-gpu-layers', type=int, default=-1)
    parser.add_argument('--temperature', type=float, default=0.2)
    parser.add_argument('--max-tokens', type=int, default=512)
    parser.add_argument('--judge-max-tokens', type=int, default=320)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--skip-llm-judge', action='store_true')
    args = parser.parse_args()
    if args.max_rows < 0 or args.top_k < 1 or args.max_tokens < 1 or args.judge_max_tokens < 1:
        parser.error('Invalid row count, top-k or token budget.')
    if args.n_ctx <= max(args.max_tokens,args.judge_max_tokens)+256:
        parser.error('Context window is too small for the token budgets.')
    if not args.input.is_file() or not args.model_path.is_file():
        parser.error('Dataset or local model missing. This evaluator downloads nothing.')
    rows = load_data(args.input, args.max_rows)
    store,index_manifest = open_store(args.db_dir)
    indexed_urls=set(index_manifest['source_urls'])
    missing_sources=[r['sample_id'] for r in rows if not source_urls(r) or not source_urls(r).issubset(indexed_urls)]
    if missing_sources:
        print(f'Notice: {len(missing_sources)} selected questions lack their known source article in the database; they will still be evaluated.',flush=True)
    out = (args.out_dir or here/default_out).resolve(); out.mkdir(parents=True, exist_ok=True)
    (out/'rows').mkdir(exist_ok=True)
    settings = {k:str(v.resolve()) if isinstance(v,Path) else v for k,v in vars(args).items() if k != 'out_dir'}
    settings.update({'input_sha256':sha(args.input), 'db_manifest_sha256':sha(args.db_dir/'manifest.json'), 'db_fingerprint':index_manifest['index_fingerprint'], 'model_bytes':args.model_path.stat().st_size,
                     'model_mtime_ns':args.model_path.stat().st_mtime_ns,
                     'runner_sha256':sha(__file__), 'helpers_sha256':sha(here/'legacy_helpers.py'),
                     'protocol':protocol, 'system_prompt':SYSTEM})
    if retrieval_sources:
        settings['retrieval_sha256'] = {source.name: sha(source) for source in retrieval_sources}
    config_path = out/'run_config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != settings:
        parser.error('Settings/data/code differ from this output folder. Choose a new --out-dir.')
    atomic_json(config_path, settings)
    ids = [r['sample_id'] for r in rows]
    results = {}
    for p in (out/'rows').glob('*.json'):
        record = json.loads(p.read_text())
        if record['sample_id'] in ids and record['status'] == 'ok':
            results[record['sample_id']] = record
    pd.DataFrame([{'sample_id':r['sample_id'],'question':r['question'],
                   'short_reference_count':len(r['ground_truth']['short_answers']),
                   'long_reference_count':len(r['ground_truth']['long_answers']),
                   'source_article_available':bool(source_urls(r)) and source_urls(r).issubset(indexed_urls)} for r in rows]).to_csv(out/'dataset_profile.csv',index=False)
    print(protocol, flush=True)
    print(f'Rows: {len(rows)}; completed checkpoints: {len(results)}', flush=True)
    if len(results) == len(rows):
        export(out, [results[sid] for sid in ids], len(rows), method=method, protocol=protocol)
    else:
        from llama_cpp import Llama
        print('Loading local GGUF (no downloads) ...', flush=True)
        llm = Llama(model_path=str(args.model_path), n_ctx=args.n_ctx, n_threads=args.n_threads,
                    n_gpu_layers=args.n_gpu_layers, seed=args.seed, chat_format='llama-3', verbose=False)
        failures = 0
        try:
            for index, row in enumerate(rows, 1):
                sid = row['sample_id']
                if sid in results:
                    continue
                start = time.perf_counter()
                print(f'[{index}/{len(rows)}] {sid}: {row["question"]}', flush=True)
                record = {'sample_id':sid,'question':row['question'],'protocol':protocol,
                          'generation_corpus_contains_gold':False,
                          'source_article_available':bool(source_urls(row)) and source_urls(row).issubset(indexed_urls),'judge_required':not args.skip_llm_judge,'status':'error'}
                try:
                    retrieved = store.similarity_search(row['question'], k=min(args.top_k,index_manifest['chunk_count']))
                    used, messages, clipped = fit_retrieval(llm,row['question'],retrieved,args.n_ctx,args.max_tokens,row['answering_instructions'])
                    generation_schema = json.loads(json.dumps(ANSWER_SCHEMA))
                    generation_schema['properties']['evidence_sample_ids']['items'] = {
                        'type':'string','enum':sorted(d.metadata['sample_id'] for d in used)}
                    record.update({
                        'original_answering_prompts_json':json.dumps(row['answering_instructions'],ensure_ascii=False),
                        'original_prompt_model':row['original_prompt_model'],
                        'generation_messages_json':json.dumps(messages,ensure_ascii=False),
                        'generation_schema_json':json.dumps(generation_schema,ensure_ascii=False),
                        'prompt':messages[-1]['content']})
                    gstart = time.perf_counter()
                    response = llm.create_chat_completion(messages=messages,temperature=args.temperature,
                                                          max_tokens=args.max_tokens,seed=args.seed,
                                                          response_format={'type':'json_object','schema':generation_schema})
                    generation_seconds = time.perf_counter()-gstart
                    raw = response['choices'][0]['message']['content'] or ''
                    record.update({'raw_llm_response':raw,
                                   'answer_finish_reason':response['choices'][0].get('finish_reason')})
                    parsed=json.loads(raw)
                    parse_ok = isinstance(parsed,dict) and all(isinstance(parsed.get(k),str) for k in ['short_answer','long_answer'])
                    parse_ok = parse_ok and isinstance(parsed.get('evidence_sample_ids'),list) and all(isinstance(x,str) for x in parsed['evidence_sample_ids'])
                    confidence=parsed.get('confidence')
                    parse_ok = parse_ok and isinstance(confidence,(int,float)) and not isinstance(confidence,bool) and math.isfinite(confidence) and 0<=confidence<=1
                    record['answer_json_valid']=parse_ok
                    if not parse_ok or response['choices'][0].get('finish_reason')!='stop':
                        raise ValueError('Invalid or truncated answer JSON; row not scored as an empty answer.')
                    answer = {k:parsed[k] for k in ['short_answer','long_answer']}
                    allowed_ids={d.metadata['sample_id'] for d in used}
                    citation_ids=parsed['evidence_sample_ids']
                    retrieved_urls={d.metadata['source_url'] for d in retrieved}
                    record['own_source_retrieved']=int(bool(source_urls(row) & retrieved_urls))
                    record.update({'rag_short_answer':answer['short_answer'],'rag_long_answer':answer['long_answer'],
                                   'raw_llm_response':raw,'answer_json_valid':parse_ok,
                                   'answer_finish_reason':response['choices'][0].get('finish_reason'),
                                   'prompt':messages[-1]['content'], 'prompt_tokens':response.get('usage',{}).get('prompt_tokens'),
                                   'completion_tokens':response.get('usage',{}).get('completion_tokens'),
                                   'retrieved_sample_ids':json.dumps([d.metadata['sample_id'] for d in retrieved]),
                                   'retrieved_context':json.dumps([d.page_content for d in used]),
                                   'retrieval_truncated':clipped,
                                   'retrieved_source_urls':json.dumps([d.metadata['source_url'] for d in used]),
                                   'answer_evidence_ids':json.dumps(citation_ids),
                                   'evidence_ids_valid':all(x in allowed_ids for x in citation_ids),
                                   'rag_confidence':parsed['confidence'],
                                   'ground_truth_short_answers':json.dumps(row['ground_truth']['short_answers']),
                                   'ground_truth_long_answers':json.dumps(row['ground_truth']['long_answers']),
                                   'generation_seconds':generation_seconds, **assess(row,answer)})
                    jstart = time.perf_counter()
                    if not args.skip_llm_judge:
                        record.update(judge(llm,row,answer,args))
                    else:
                        record['llm_judge_score_0_to_5'] = None
                    record['judge_seconds'] = time.perf_counter()-jstart if not args.skip_llm_judge else 0.0
                    # Exact legacy arithmetic fusion; this is overlap/judge fusion, not validated faithfulness.
                    fusion = [record[k] for k in ['rag_short_token_f1','rag_long_token_f1','rag_short_rouge1','rag_long_rouge1']]
                    score = record.get('llm_judge_score_0_to_5')
                    if score is not None:
                        fusion.append(score/5)
                    record['faithfulness_fused_score'] = sum(fusion)/len(fusion)
                    record.update(status='ok', elapsed_seconds=time.perf_counter()-start,
                                  estimated_lm_calls=1+int(not args.skip_llm_judge))
                    failures = 0
                except Exception as error:
                    record['error'] = f'{type(error).__name__}: {error}'
                    failures += 1
                    print(record['error'],flush=True)
                atomic_json(out/'rows'/f'{hashlib.sha256(sid.encode()).hexdigest()}.json',record)
                results[sid] = record
                export(out,[results[i] for i in ids if i in results],len(rows), method=method, protocol=protocol)
                if failures >= 3:
                    raise RuntimeError('Three consecutive failures; checkpoints saved. Fix the error and rerun.')
        finally:
            llm.close()

    from plot_nq_rag import plot_results
    plot_results(out)
    from plot_all_metrics import plot_all
    plot_all(out)
    errors = sum(r['status'] != 'ok' for r in results.values())
    print(f'Done: {len(results)-errors}/{len(rows)} successful rows. Results: {out}',flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
