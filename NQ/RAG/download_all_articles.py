#!/usr/bin/env python3
"""Download all source Wikipedia revisions required by the NQ CSV.

Run: python3 download_all_articles.py
Plan only: python3 download_all_articles.py --dry-run
No model is loaded and no ground-truth answer fields enter the corpus.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import re
import time
from urllib.parse import parse_qs, urlsplit

import requests
from bs4 import BeautifulSoup

def source_url(value):
    value=html.unescape(value).replace('wikipedia.org//','wikipedia.org/')
    parts=urlsplit(value)
    if parts.scheme != 'https' or parts.hostname != 'en.wikipedia.org':
        raise ValueError(f'Unsupported source URL: {value}')
    return value

def article_text(markup):
    soup=BeautifulSoup(markup,'html.parser')
    body=soup.select_one('#mw-content-text .mw-parser-output') or soup.select_one('.mw-parser-output')
    if body is None:
        raise ValueError('Wikipedia article body missing; not indexing this response.')
    for tag in body.select('script,style,sup.reference,table,.navbox,.reflist,.toc,.metadata,.mw-editsection,.hatnote'):
        tag.decompose()
    paragraphs=[]
    for tag in body.find_all(['p','li','h2','h3']):
        if tag.name=='li' and tag.find_parent('li') is not None:
            continue
        text=re.sub(r'\s+',' ',tag.get_text(' ',strip=True)).strip()
        if len(text)>20:
            paragraphs.append(text)
    text='\n'.join(paragraphs)
    if len(text)<200:
        raise ValueError('Article text is too short; refusing to create empty evidence.')
    return text

def chunks(text,size,overlap):
    words=text.split()
    for start in range(0,len(words),size-overlap):
        part=words[start:start+size]
        if part:yield ' '.join(part)
        if start+size>=len(words):break


def atomic_json(path, value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    os.replace(temp,path)


def checksum(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def plan(path, max_rows):
    csv.field_size_limit(100_000_000)
    selected=[]
    with path.open(encoding='utf-8',newline='') as stream:
        reader=csv.DictReader(stream)
        if not {'sample_id','source'}.issubset(reader.fieldnames or []):
            raise ValueError('CSV must have sample_id and source columns.')
        for index,row in enumerate(reader):
            if max_rows and index>=max_rows:break
            sources=json.loads(row['source'])
            if not isinstance(sources,list) or not sources or any(not isinstance(s,str) for s in sources):
                raise ValueError(f'Missing/invalid source URLs: {row["sample_id"]}')
            selected.append({'sample_id':row['sample_id'],'sources':[source_url(s) for s in sources]})
    if not selected:raise ValueError('No dataset rows selected.')
    return selected,sorted({u for r in selected for u in r['sources']})


def valid_cache(path,url):
    if not path.is_file():return None
    try:
        item=json.loads(path.read_text(encoding='utf-8'))
        revision=parse_qs(urlsplit(url).query).get('oldid',[None])[0]
        if (item['requested_url']!=url or item.get('revision_id')!=revision
            or not isinstance(item['text'],str) or len(item['text'])<200
            or hashlib.sha256(item['text'].encode()).hexdigest()!=item['text_sha256']):
            return None
        return item
    except (ValueError,KeyError,TypeError,OSError):return None


def fetch(session,url,attempts,delay):
    expected_revision=parse_qs(urlsplit(url).query).get('oldid',[None])[0]
    if not expected_revision:
        raise ValueError('Source URL lacks a historical oldid; refusing silent current-page substitution.')
    last=None
    for attempt in range(1,attempts+1):
        response=None
        try:
            response=session.get(url,timeout=(15,60))
            response.raise_for_status()
            if urlsplit(response.url).hostname!='en.wikipedia.org':
                raise ValueError('Response redirected outside official English Wikipedia.')
            match=re.search(r'"wgRevisionId"\s*:\s*(\d+)',response.text)
            server_revision=match.group(1) if match else None
            if server_revision!=expected_revision:
                raise ValueError(f'Revision mismatch: requested {expected_revision}, returned {server_revision}.')
            text=article_text(response.text)
            return {'requested_url':url,'fetched_url':response.url,'revision_id':expected_revision,
                    'server_revision_id':server_revision,'text':text,
                    'text_sha256':hashlib.sha256(text.encode()).hexdigest(),
                    'downloaded_unix':time.time(),
                    'provenance':'Wikipedia article; no dataset answer fields'}
        except (requests.RequestException,ValueError) as error:
            last=error
            # Retrying a permanent missing/forbidden revision does not recover it.
            if isinstance(error,requests.HTTPError) and error.response is not None and error.response.status_code in (400,401,403,404,410):break
            if attempt<attempts:
                retry_after=response.headers.get('Retry-After','') if response is not None else ''
                wait=min(float(retry_after),60) if retry_after.isdigit() else min(max(delay,1)*2**(attempt-1),30)
                print(f'  Attempt {attempt} failed; retry in {wait:g}s: {error}',flush=True)
                time.sleep(wait)
    raise RuntimeError(str(last))


def main():
    here=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=here.parent/'natural_questions.csv')
    parser.add_argument('--out-dir',type=Path,default=here/'corpus_wikipedia_all')
    parser.add_argument('--reuse-cache',type=Path,default=here/'corpus_wikipedia',help='Reuse previously downloaded pilot articles.')
    parser.add_argument('--max-rows',type=int,default=0,help='0 = all rows, including both extra rows beyond 500.')
    parser.add_argument('--attempts',type=int,default=3)
    parser.add_argument('--delay',type=float,default=1.0,help='Seconds between new article downloads.')
    parser.add_argument('--chunk-words',type=int,default=220)
    parser.add_argument('--overlap-words',type=int,default=40)
    parser.add_argument('--dry-run',action='store_true',help='Show counts without network requests or output writes.')
    args=parser.parse_args()
    if args.max_rows<0 or args.attempts<1 or args.delay<0 or not 0<=args.overlap_words<args.chunk_words:
        parser.error('Invalid row/retry/delay/chunk settings.')
    selected,urls=plan(args.input,args.max_rows)
    out=args.out_dir.resolve();articles=out/'articles'
    reuse=args.reuse_cache.resolve()/'articles'
    print(f'Selected questions: {len(selected):,}; unique source revisions: {len(urls):,}',flush=True)
    count=sum(valid_cache(articles/f'{hashlib.sha256(u.encode()).hexdigest()[:20]}.json',u) is not None or
              valid_cache(reuse/f'{hashlib.sha256(u.encode()).hexdigest()[:20]}.json',u) is not None for u in urls)
    print(f'Valid cached articles: {count:,}; to download: {len(urls)-count:,}',flush=True)
    print(f'Output: {out}',flush=True)
    if args.dry_run:return
    # One writer per corpus. OS releases the lock on interruption/crash; no stale-lock cleanup needed.
    import fcntl
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/'.download.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('Another downloader is already using this output folder.')
    articles.mkdir(exist_ok=True)
    session=requests.Session();session.headers['User-Agent']='ARLM-NQ-research/1.0 (local academic source retrieval)'
    succeeded=[];failures=[];downloaded=reused=0
    status={'complete':False,'selected_questions':len(selected),'required_articles':len(urls),
            'started_utc':datetime.now(timezone.utc).isoformat(),'input_sha256':checksum(args.input)}
    atomic_json(out/'download_status.json',status)
    for index,url in enumerate(urls,1):
        ident=hashlib.sha256(url.encode()).hexdigest()[:20];target=articles/f'{ident}.json'
        try:
            item=valid_cache(target,url)
            if item is None:
                item=valid_cache(reuse/f'{ident}.json',url)
                if item is not None:atomic_json(target,item)
            if item is None:
                print(f'[{index}/{len(urls)}] Download: {url}',flush=True)
                try:item=fetch(session,url,args.attempts,args.delay)
                finally:time.sleep(args.delay)
                atomic_json(target,item);downloaded+=1
            else:reused+=1
            succeeded.append(url)
        except (requests.RequestException,RuntimeError,ValueError,OSError) as error:
            print(f'[{index}/{len(urls)}] FAILED: {url}: {error}',flush=True)
            failures.append({'url':url,'error':f'{type(error).__name__}: {error}'})
        status.update(processed=index,successful_articles=len(succeeded),downloaded=downloaded,
                      reused_cached=reused,failed_articles=len(failures))
        atomic_json(out/'download_status.json',status)
        atomic_json(out/'failures.json',failures)
    if failures:
        raise SystemExit(f'{len(failures)} source revisions failed. Successful downloads are cached. Rerun the SAME command to retry; no complete corpus was published.')
    # Publish a corpus only after every required source is available.
    target=out/'corpus.jsonl';temp=target.with_suffix('.jsonl.tmp');provenance=[];chunk_count=0
    with temp.open('w',encoding='utf-8') as stream:
        for url in urls:
            ident=hashlib.sha256(url.encode()).hexdigest()[:20]
            item=valid_cache(articles/f'{ident}.json',url)
            if item is None:raise RuntimeError(f'Article cache changed during build: {url}')
            provenance.append({k:v for k,v in item.items() if k!='text'})
            for number,text in enumerate(chunks(item['text'],args.chunk_words,args.overlap_words)):
                stream.write(json.dumps({'doc_id':f'wiki_{ident}_{number:04d}','text':text,
                                         'source_url':url,'revision_id':item['revision_id'],
                                         'chunk_index':number,'provenance':'wikipedia_revision'},ensure_ascii=False)+'\n')
                chunk_count+=1
    manifest={'articles':len(urls),'chunks':chunk_count,'sample_ids':[r['sample_id'] for r in selected],
              'source_urls':urls,'chunk_words':args.chunk_words,'overlap_words':args.overlap_words,
              'corpus_sha256':checksum(temp),'corpus_contains_dataset_answer_annotations':False,
              'sources':provenance,'complete':True,'input_sha256':status['input_sha256'],
              'scope':'Known-source historical Wikipedia corpus, not unrestricted web search.',
              'license_note':'Preserve Wikipedia attribution/share-alike terms; source URLs and revisions are retained.'}
    os.replace(temp,target);atomic_json(out/'manifest.json',manifest)
    status.update(complete=True,chunks=chunk_count,finished_utc=datetime.now(timezone.utc).isoformat())
    atomic_json(out/'download_status.json',status)
    print(f'Done: {len(urls):,} articles, {chunk_count:,} passages -> {target}',flush=True)


if __name__=='__main__':main()
