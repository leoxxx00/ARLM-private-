#!/usr/bin/env python3
"""Build a persistent Chroma database from every downloaded article JSON.
Does not read the NQ CSV, reference answers, or historical model outputs.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import html
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

os.environ.setdefault('ANONYMIZED_TELEMETRY','False')
import chromadb
from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from legacy_helpers import HashEmbeddings
from download_all_articles import chunks

COLLECTION='wikipedia_nq'
EMBEDDING='original-signed-word-hashing-blake2b-384-l2-v1'


def sha_text(text):return hashlib.sha256(text.encode('utf-8')).hexdigest()


def atomic_json(path,value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    os.replace(temp,path)


def inventory(articles_dir):
    files=sorted(Path(articles_dir).glob('*.json'))
    if not files:raise ValueError(f'No article JSON files found: {articles_dir}')
    articles=[];seen=set()
    for path in files:
        item=json.loads(path.read_text(encoding='utf-8'))
        url=html.unescape(item['requested_url']).replace('wikipedia.org//','wikipedia.org/')
        if urlsplit(url).hostname!='en.wikipedia.org':raise ValueError(f'Non-Wikipedia provenance: {path}')
        text=item.get('text')
        if not isinstance(text,str) or not text.strip() or sha_text(text)!=item.get('text_sha256'):
            raise ValueError(f'Article text missing or checksum mismatch: {path}')
        if url in seen:raise ValueError(f'Duplicate article source URL: {url}')
        seen.add(url)
        articles.append({'file':str(path.resolve()),'source_url':url,'revision_id':str(item['revision_id']),
                         'text_sha256':item['text_sha256'],'text':text})
    return articles


def prepare(articles_dir,chunk_words,overlap_words):
    articles=inventory(articles_dir)
    provenance=[{k:v for k,v in a.items() if k!='text'} for a in articles]
    settings={'embedding':EMBEDDING,'chunk_words':chunk_words,'overlap_words':overlap_words,
              'helper_sha256':sha_text(Path(__file__).with_name('legacy_helpers.py').read_text()),
              'sources':[{k:a[k] for k in ['source_url','revision_id','text_sha256']} for a in articles]}
    fingerprint=sha_text(json.dumps(settings,sort_keys=True))
    docs=[]
    for article in articles:
        ident=sha_text(article['source_url'])[:20]
        for index,text in enumerate(chunks(article['text'],chunk_words,overlap_words)):
            doc_id=f'wiki_{ident}_{index:04d}'
            docs.append(Document(page_content=text,metadata={'sample_id':doc_id,'source_url':article['source_url'],
                        'revision_id':article['revision_id'],'chunk_index':index,'content_sha256':sha_text(text),
                        'provenance':'downloaded_wikipedia_article'}))
    return provenance,docs,fingerprint


def open_database(db_dir):
    """Open an existing completed database. Never builds, populates or deletes it."""
    root=Path(db_dir).resolve();path=root/'manifest.json'
    if not path.is_file():raise ValueError(f'Chroma manifest missing: {path}. Run build_chroma_db.py first.')
    manifest=json.loads(path.read_text())
    if manifest.get('complete') is not True or manifest.get('contains_dataset_answer_annotations') is not False:
        raise ValueError('Database is incomplete or does not identify article-only evidence.')
    if manifest.get('embedding')!=EMBEDDING:
        raise ValueError('Database embedding definition differs from current query embeddings.')
    helper_hash=sha_text(Path(__file__).with_name('legacy_helpers.py').read_text())
    if manifest.get('helper_sha256')!=helper_hash:raise ValueError('Embedding helpers changed; rebuild the index.')
    persist=(root/manifest['version_directory']).resolve()
    if persist.parent!=root or not persist.is_dir():raise ValueError('Invalid database version directory.')
    client=chromadb.PersistentClient(path=str(persist),settings=Settings(anonymized_telemetry=False))
    collection=client.get_collection(manifest['collection'])
    if collection.count()!=manifest['chunk_count'] or (collection.metadata or {}).get('index_fingerprint')!=manifest['index_fingerprint']:
        raise ValueError('Database count or fingerprint does not match manifest.')
    store=Chroma(client=client,collection_name=manifest['collection'],embedding_function=HashEmbeddings(),
                 create_collection_if_not_exists=False)
    return store,manifest


def main():
    here=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--articles-dir',type=Path,default=here/'corpus_wikipedia_all/articles')
    p.add_argument('--db-dir',type=Path,default=here/'chroma_wikipedia')
    p.add_argument('--chunk-words',type=int,default=220)
    p.add_argument('--overlap-words',type=int,default=40)
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    if a.batch_size<1 or not 0<=a.overlap_words<a.chunk_words:p.error('Invalid chunk or batch settings.')
    provenance,docs,fingerprint=prepare(a.articles_dir,a.chunk_words,a.overlap_words)
    print(f'Article files: {len(provenance):,}; passages: {len(docs):,}; database: {a.db_dir.resolve()}',flush=True)
    if a.dry_run:return
    import fcntl
    root=a.db_dir.resolve();root.mkdir(parents=True,exist_ok=True)
    lock=(root/'.build.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('Another builder is writing to this database.')
    old=root/'manifest.json'
    if old.exists() and json.loads(old.read_text()).get('index_fingerprint')==fingerprint:
        store,manifest=open_database(root)
        print('Existing database already matches all downloaded articles. No rebuild needed.');return
    version='db_'+fingerprint[:20];persist=root/version
    client=chromadb.PersistentClient(path=str(persist),settings=Settings(anonymized_telemetry=False))
    collection=client.get_or_create_collection(COLLECTION,metadata={'hnsw:space':'l2','index_fingerprint':fingerprint,
                                                                  'provenance':'article_text_only'})
    store=Chroma(client=client,collection_name=COLLECTION,embedding_function=HashEmbeddings(),create_collection_if_not_exists=False)
    for start in range(0,len(docs),a.batch_size):
        batch=docs[start:start+a.batch_size]
        store.add_documents(batch,ids=[d.metadata['sample_id'] for d in batch])
        if start==0 or start//a.batch_size%10==0 or start+len(batch)==len(docs):
            print(f'Indexed {min(start+len(batch),len(docs)):,}/{len(docs):,}',flush=True)
    if collection.count()!=len(docs):raise ValueError('Final Chroma passage count mismatch.')
    # Verify persisted IDs and hashes, not just counts, before making this version active.
    exported=collection.get(include=['documents','metadatas'])
    expected={d.metadata['sample_id']:d.metadata['content_sha256'] for d in docs}
    if set(exported['ids'])!=set(expected):raise ValueError('Stored IDs differ from expected article chunks.')
    for ident,text,meta in zip(exported['ids'],exported['documents'],exported['metadatas']):
        if sha_text(text)!=expected[ident] or meta.get('provenance')!='downloaded_wikipedia_article':
            raise ValueError('Persisted article passage content mismatch.')
    status_path=a.articles_dir.parent/'download_status.json'
    download_status=json.loads(status_path.read_text()) if status_path.exists() else None
    manifest={'complete':True,'scope':'All available downloaded article files; missing source articles do not block evaluation.',
              'contains_dataset_answer_annotations':False,'article_count':len(provenance),'chunk_count':len(docs),
              'source_urls':[a['source_url'] for a in provenance],'sources':provenance,
              'index_fingerprint':fingerprint,'embedding':EMBEDDING,
              'helper_sha256':sha_text(here.joinpath('legacy_helpers.py').read_text()),
              'version_directory':version,'collection':COLLECTION,
              'chunk_words':a.chunk_words,'overlap_words':a.overlap_words,
              'download_status_at_build':download_status,'built_utc':datetime.now(timezone.utc).isoformat()}
    atomic_json(root/'manifest.json',manifest)
    print(f'Done: persistent Chroma database contains {collection.count():,} passages from {len(provenance):,} articles.',flush=True)
    print('Ground-truth annotations and question/answer records were not indexed.',flush=True)


if __name__=='__main__':main()
