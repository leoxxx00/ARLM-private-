#!/usr/bin/env python3
"""Plot saved local Llama + RAG results without loading or running the model."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_results(out):
    out = Path(out)
    source = out / 'nq_rag_llama_assessment_traces.csv'
    if not source.is_file():
        raise FileNotFoundError(f'No results found: {source}. Run the evaluator first.')
    all_rows = pd.read_csv(source)
    df = all_rows[all_rows['status'].eq('ok')].copy()
    if df.empty:
        raise ValueError('No successful evaluated rows to plot.')
    plots = out / 'plots'
    plots.mkdir(exist_ok=True)
    n = len(df)
    clean = 'own_source_retrieved' in df
    retrieval_metric = 'own_source_retrieved' if clean else 'retrieved_self_hit'
    protocol = str(df['protocol'].iloc[0])
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})

    def values(column):
        return pd.to_numeric(df.get(column, pd.Series(index=df.index, dtype=float)), errors='coerce')

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(plots / name, dpi=180, bbox_inches='tight')
        plt.close(fig)

    families = [('token_precision','Precision'), ('token_recall','Recall'), ('token_f1','F1'), ('bleu','BLEU-4'), ('rouge1','ROUGE-1 recall'),
                ('rouge2','ROUGE-2 recall'), ('rougeL','ROUGE-L recall')]
    x = np.arange(len(families)+1)
    fig, ax = plt.subplots(figsize=(15, 6))
    for offset, kind, color in [(-.18,'short','#4c78a8'),(.18,'long','#f58518')]:
        bars=ax.bar(x[:-1]+offset, [values(f'rag_{kind}_{key}').mean() for key,_ in families],
               width=.36, color=color, label=kind.title())
        ax.bar_label(bars,fmt='%.3f',padding=3)
    judge_scores=values('llm_judge_score_0_to_5').dropna()
    if not judge_scores.empty:
        bars=ax.bar([x[-1]],[judge_scores.mean()/5],width=.5,color='#59a14f',label='LLM judge (joint answer)')
        ax.bar_label(bars,fmt='%.3f',padding=3)
    ax.set_xticks(x, [label for _,label in families]+['LLM-as-judge\n(score ÷ 5)'],rotation=15)
    ax.set(ylim=(0,1.12), ylabel='Mean score (0–1; judge divided by 5)', title=f'Local Llama + RAG: all answer metrics and LLM judge (n={n})')
    ax.legend(); ax.grid(axis='y', alpha=.2)
    fig.text(.5,.01,f'Judge: {judge_scores.mean():.2f}/5; valid {len(judge_scores)}/{n}. One joint-answer score.',ha='center')
    fig.subplots_adjust(bottom=.22)
    save(fig,'01_quality_metrics.png')

    fig, axes = plt.subplots(1, 3, figsize=(13,4), sharey=True)
    for ax,(key,label) in zip(axes,[(key,label) for key,label in families if key in ('token_f1','bleu','rouge1')]):
        bars = ax.bar(['Short','Long'],[values(f'rag_short_{key}').mean(),values(f'rag_long_{key}').mean()],color=['#4c78a8','#f58518'])
        ax.bar_label(bars,fmt='%.3f',padding=4)
        ax.set(title=label,ylim=(0,1.1))
    axes[0].set_ylabel('Mean score');fig.suptitle(f'Short vs long answers (n={n})')
    save(fig,'02_short_long_comparison.png')

    fig,ax=plt.subplots(figsize=(6,5))
    ax.scatter(values('rag_short_token_f1'),values('rag_long_token_f1'),alpha=.55,color='#4c78a8')
    ax.set(xlim=(-.03,1.03),ylim=(-.03,1.03),xlabel='Short-answer F1',ylabel='Long-answer F1',title=f'F1 by question (n={n})')
    save(fig,'03_short_vs_long_f1.png')

    fig,axes=plt.subplots(1,2,figsize=(11,4))
    axes[0].hist(values('elapsed_seconds').dropna(),bins=min(20,n),color='#4c78a8',edgecolor='white')
    axes[0].set(xlabel='Seconds per question',ylabel='Questions',title='Runtime distribution')
    axes[1].plot(np.arange(1,n+1),values('elapsed_seconds').cumsum(),color='#f58518')
    axes[1].set(xlabel='Completed question',ylabel='Cumulative seconds',title='Evaluation time (excludes initial loading)')
    save(fig,'04_runtime.png')

    judge=values('llm_judge_score_0_to_5').dropna()
    if not judge.empty:
        fig,ax=plt.subplots(figsize=(7,4))
        ax.hist(judge,bins=np.arange(-.25,5.51,.5),color='#59a14f',edgecolor='white')
        ax.set(xlim=(-.25,5.25),xlabel='Same-model reference-aware judge score (0–5)',ylabel='Questions',title=f'LLM judge scores (valid n={len(judge)})')
        save(fig,'05_judge_scores.png')

    fig,ax=plt.subplots(figsize=(7,5))
    quality=(values('rag_short_token_f1')+values('rag_long_token_f1'))/2
    ax.scatter(values('elapsed_seconds'),quality,color='#9467bd',alpha=.6)
    ax.set(xlabel='Seconds per question',ylabel='Mean of short/long F1',ylim=(-.03,1.03),title=f'Answer overlap vs runtime (n={n})')
    save(fig,'06_quality_vs_runtime.png')

    fig,ax=plt.subplots(figsize=(8,4))
    ax.plot(np.arange(1,n+1),values('rag_short_token_f1').expanding().mean(),label='Short F1',color='#4c78a8')
    ax.plot(np.arange(1,n+1),values('rag_long_token_f1').expanding().mean(),label='Long F1',color='#f58518')
    ax.set(xlabel='Completed question',ylabel='Running mean F1',ylim=(0,1.05),title='Metric stability across evaluated rows')
    ax.legend();save(fig,'07_running_f1.png')

    fig,ax=plt.subplots(figsize=(7,4))
    rate=values(retrieval_metric).mean()
    ax.bar(['Relevant source retrieved','Relevant source not retrieved'] if clean else ['Own example retrieved','Own example not retrieved'],[rate,1-rate],color=['#e15759','#76b7b2'])
    ax.set(ylim=(0,1.05),ylabel='Fraction of questions',title='Source-passage retrieval coverage' if clean else 'Answer-containing corpus: self-hit diagnostic')
    save(fig,'08_retrieval_self_hits.png')

    means={f'{kind}_{key}':values(f'rag_{kind}_{key}').mean() for kind in ['short','long'] for key,_ in families}
    report=['# Local Llama + RAG — Natural Questions','',f'Successful rows: {n}',
            f'Failed rows in trace: {len(all_rows)-n}', '',
            f'**Protocol: {protocol}**','',
            f'{retrieval_metric}: {rate:.3%}',
            f'Answer JSON valid: {int(values("answer_json_valid").fillna(0).sum())}/{n}',
            f'Valid judge scores: {len(judge)}/{n}', '',
            'Metric | Short | Long','--- | ---: | ---:']
    report += [f'{label} | {means["short_"+key]:.4f} | {means["long_"+key]:.4f}' for key,label in families]
    report += ['', 'Metrics use the original ASCII normalization, unsmoothed BLEU-4 and recall-based ROUGE. BLEU-4 is especially harsh on answers under four tokens. These are lexical overlap metrics, not standalone factuality measures.', '',
               'The optional judge is the same local model, sees references only after generation, and never feeds scores back into generation. It is not an independent judge.', '',
               'Dataset llm_response columns are stored historical outputs, not fresh local model results. They are scored separately in baseline_* columns and never sent to generation.', '',
               'The legacy faithfulness_fused_score is a mean of short/long F1, short/long ROUGE-1 and available normalized judge score. It is not a validated faithfulness measure. No retrieval-hit reward or runtime penalty is added.', '',
               'See run_config.json for settings, hashes and the source/model paths. Plots show only successful rows. Confirm complete=True in the summary before treating a run as complete.', '']
    (out/'REPORT.md').write_text('\n'.join(report))
    print(f'Plots saved: {plots}',flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=Path(__file__).resolve().parent/'results')
    plot_results(parser.parse_args().results)
