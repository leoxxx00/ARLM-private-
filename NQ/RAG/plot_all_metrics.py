#!/usr/bin/env python3
"""Plot every numeric metric in an existing NQ trace; never runs the model."""
from pathlib import Path
import argparse
import csv
import json
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def historical_judges(out,df):
    """Read historical judge scores from dataset metadata, never borrow current-answer scores."""
    result=pd.DataFrame(np.nan,index=df.index,columns=['historical_judge_short_0_to_5','historical_judge_long_0_to_5',
                                                      'historical_judge_confidence_short','historical_judge_confidence_long'])
    path=out/'run_config.json'
    if not path.is_file():return result,'Original dataset path unavailable; historical judge scores are missing.'
    source=Path(json.loads(path.read_text())['input'])
    if source.suffix.lower()!='.csv' or not source.is_file():
        return result,'Original CSV unavailable; historical judge scores are missing.'
    csv.field_size_limit(100_000_000)
    targets={str(row.sample_id):i for i,row in df.iterrows()}
    mismatches=0
    with source.open(encoding='utf-8',newline='') as stream:
        for row in csv.DictReader(stream):
            index=targets.get(row.get('sample_id'))
            if index is None:continue
            q=json.loads(row['question']);q=q[0] if isinstance(q,list) and q else q
            if q!=df.loc[index,'question']:
                mismatches+=1;continue
            evaluation=json.loads(row['evaluation']) if row.get('evaluation') else {}
            llm=(evaluation or {}).get('LLM') or {}
            for kind in ['short','long']:
                score=llm.get(f'Llama_3.1_8B_Instruct_Likert_{kind.title()}_Answer')
                confidence=llm.get(f'Llama_3.1_8B_Instruct_Confidence_{kind.title()}_Answer')
                for column,value,upper in [(f'historical_judge_{kind}_0_to_5',score,5),
                                            (f'historical_judge_confidence_{kind}',confidence,1)]:
                    if isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and 0<=value<=upper:
                        result.loc[index,column]=value
    return result,f'Historical judge values are recorded dataset Llama 3.1 scores, not newly judged scores. Question mismatches excluded: {mismatches}.'

def plot_all(out):
    out=Path(out)
    frame=pd.read_csv(out/'nq_rag_llama_assessment_traces.csv')
    df=frame[frame.status.eq('ok')].copy()
    if df.empty:raise ValueError('No successful rows to plot.')
    plots=out/'plots';plots.mkdir(exist_ok=True)
    n=len(df);ids=df.sample_id.astype(str).tolist()
    history,history_note=historical_judges(out,df)
    history.to_csv(out/'historical_judge_scores.csv',index=False)
    clean='own_source_retrieved' in df
    retrieval_metric='own_source_retrieved' if clean else 'retrieved_self_hit'
    numeric={}
    for col in df:
        v=pd.to_numeric(df[col],errors='coerce')
        if v.notna().any():numeric[col]=v.astype(float)
    vals=pd.DataFrame(numeric,index=df.index)
    stats=pd.DataFrame([{'metric':c,'valid_rows':int(v.count()),'missing_rows':int(n-v.count()),
                         'mean':v.mean(),'median':v.median(),'min':v.min(),'max':v.max(),
                         'std':v.std(ddof=0)} for c,v in numeric.items()])
    stats.to_csv(out/'all_numeric_metrics_summary.csv',index=False)
    pd.concat([df[['sample_id','question']],vals],axis=1).to_csv(out/'all_numeric_metrics_by_question.csv',index=False)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    produced=[]
    def save(fig,name):
        fig.tight_layout();fig.savefig(plots/name,dpi=180,bbox_inches='tight');plt.close(fig);produced.append(name)
    families=[('token_precision','Precision'),('token_recall','Recall'),('token_f1','F1'),
              ('bleu','BLEU-4'),('rouge1','ROUGE-1 recall'),('rouge2','ROUGE-2 recall'),('rougeL','ROUGE-L recall')]
    def quality(prefix,name,title):
        fig,ax=plt.subplots(figsize=(15,5.8));x=np.arange(len(families)+1)
        for kind,offset,color in [('short',-.18,'#4c78a8'),('long',.18,'#f58518')]:
            means=[vals[f'{prefix}_{kind}_{key}'].mean() for key,_ in families]
            positions=x[:len(families)]+offset
            if prefix=='baseline':
                means.append(history[f'historical_judge_{kind}_0_to_5'].mean()/5)
                positions=np.append(positions,x[-1]+offset)
            bars=ax.bar(positions,means,width=.36,label=kind.title(),color=color)
            ax.bar_label(bars,fmt='%.3f',padding=3,fontsize=9)
        if prefix=='rag':
            judges=pd.to_numeric(df.get('llm_judge_score_0_to_5'),errors='coerce')
            bar=ax.bar([x[-1]],[judges.mean()/5],width=.5,color='#59a14f',label='LLM judge (joint answer)')
            ax.bar_label(bar,fmt='%.3f',padding=3,fontsize=9)
            note=f'Judge = {judges.mean():.2f}/5; valid {judges.count()}/{n}. Green bar is one joint-answer score, not separate short/long scores.'
        else:
            short=history['historical_judge_short_0_to_5'];long=history['historical_judge_long_0_to_5']
            note=f'Recorded historical judges: short {short.mean():.2f}/5 (n={short.count()}), long {long.mean():.2f}/5 (n={long.count()}). Different grader/protocol from current RAG.'
        ax.set_xticks(x,[label for _,label in families]+['LLM-as-judge\n(score ÷ 5)'],rotation=15)
        ax.set(ylim=(0,1.12),ylabel='Mean score (0–1; judge normalized by ÷ 5)',title=title)
        ax.legend(loc='upper right');ax.grid(axis='y',alpha=.2)
        fig.text(.5,-.015,note,ha='center',fontsize=9)
        save(fig,name)
    quality('rag','09_all_answer_quality_metrics.png',f'Local Llama + RAG: answer metrics and LLM-as-judge (n={n})')
    if all(f'baseline_{kind}_{key}' in vals for kind in ['short','long'] for key,_ in families):
        quality('baseline','10_stored_output_metrics.png',f'Stored historical outputs: metrics and recorded LLM judges (n={n})')
    cols=[f'rag_{kind}_{key}' for kind in ['short','long'] for key,_ in families]
    # Paginate the heatmap so the full dataset remains legible and memory bounded.
    for page,start in enumerate(range(0,n,40),1):
        data=vals[cols].iloc[start:start+40].to_numpy()
        labels=ids[start:start+40]
        fig,ax=plt.subplots(figsize=(15,max(4,len(labels)*.38)))
        im=ax.imshow(data,vmin=0,vmax=1,cmap='YlGnBu',aspect='auto')
        ax.set_xticks(range(len(cols)),[c.replace('rag_','').replace('token_','') for c in cols],rotation=45,ha='right')
        ax.set_yticks(range(len(labels)),labels)
        ax.set_title(f'Per-question quality — {"source-passage" if clean else "answer-containing"} RAG (page {page})')
        if len(labels)<=25:
            for i in range(len(labels)):
                for j in range(len(cols)):
                    ax.text(j,i,f'{data[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if data[i,j]>.6 else 'black')
        fig.colorbar(im,ax=ax,label='Score')
        save(fig,f'11_per_question_quality_heatmap_page_{page:02d}.png')

    flags=[c for c in ['short_exact_match','short_contains_any_gt',retrieval_metric,'answer_json_valid',
                       'judge_parse_ok','evidence_ids_valid','retrieval_truncated','judge_references_truncated'] if c in vals]
    fig,ax=plt.subplots(figsize=(11,5));bars=ax.barh(flags,[vals[c].mean()*100 for c in flags],color='#59a14f')
    ax.bar_label(bars,fmt='%.1f%%',padding=4);ax.set(xlim=(0,115),xlabel='Percent of successful generation rows',title=f'Answer, retrieval and parsing diagnostics (n={n})')
    ax.invert_yaxis();save(fig,'12_rates_and_diagnostics.png')

    fig,axes=plt.subplots(1,2,figsize=(13,5));x=np.arange(n);width=.26
    timings=[c for c in ['generation_seconds','judge_seconds','elapsed_seconds'] if c in vals]
    for i,c in enumerate(timings):axes[0].bar(x+(i-1)*width,vals[c],width,label=c.replace('_seconds',''))
    axes[0].set_xticks(x[::max(1,math.ceil(n/12))],ids[::max(1,math.ceil(n/12))],rotation=45);axes[0].set(ylabel='Seconds',title='Per-question timing');axes[0].legend()
    tokens=[c for c in ['prompt_tokens','completion_tokens','judge_completion_tokens'] if c in vals]
    for i,c in enumerate(tokens):axes[1].bar(x+(i-1)*width,vals[c],width,label=c)
    axes[1].set_xticks(x[::max(1,math.ceil(n/12))],ids[::max(1,math.ceil(n/12))],rotation=45);axes[1].set(ylabel='Tokens',title='Recorded token use');axes[1].legend(fontsize=8)
    save(fig,'13_runtime_and_token_use.png')

    fig,axes=plt.subplots(1,3,figsize=(13,4));judge=vals.get('llm_judge_score_0_to_5',pd.Series(np.nan,index=df.index))
    axes[0].bar(ids,judge,color='#59a14f');axes[0].set(ylim=(0,5.6),title=f'Judge score — valid {judge.count()}/{n}',ylabel='Score (0–5)')
    for i,v in enumerate(judge):
        if pd.isna(v) and n<=25:axes[0].text(i,.15,'Missing',ha='center',rotation=90,color='#b91c1c')
    axes[1].bar(ids,vals['faithfulness_fused_score'],color='#9467bd');axes[1].set(ylim=(0,1.1),title='Legacy fusion (varying judge coverage)',ylabel='Overlap/judge aggregate')
    axes[2].bar(ids,vals['estimated_lm_calls'],color='#4c78a8');axes[2].set(title='LM calls per question',ylabel='Calls')
    for ax in axes:
        ax.set_xticks(np.arange(n)[::max(1,math.ceil(n/12))],ids[::max(1,math.ceil(n/12))],rotation=45)
    save(fig,'14_judge_fusion_and_calls.png')

    def correlation_plot(data, name, title, annotate=False):
        # Pairwise complete observations; constant columns remain undefined.
        corr=data.corr(method='pearson',min_periods=3)
        valid=data.notna().astype(int)
        pairs=valid.T.dot(valid)
        corr.to_csv(out/(name+'.csv'))
        pairs.to_csv(out/(name+'_pair_counts.csv'))
        size=max(10,len(data.columns)*.29)
        fig,ax=plt.subplots(figsize=(size+2,size))
        cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('#dedede')
        im=ax.imshow(np.ma.masked_invalid(corr.to_numpy()),vmin=-1,vmax=1,cmap=cmap)
        ax.set_xticks(range(len(corr)),corr.columns,rotation=90,fontsize=8)
        ax.set_yticks(range(len(corr)),corr.columns,fontsize=8)
        if annotate:
            for i in range(len(corr)):
                for j in range(len(corr)):
                    v=corr.iloc[i,j]
                    ax.text(j,i,'N/A' if pd.isna(v) else f'{v:.2f}',ha='center',va='center',fontsize=7,
                            color='white' if pd.notna(v) and abs(v)>.65 else 'black')
        ax.set_title(title+f' (n={n})\nPearson correlation; minimum 3 paired scores',pad=14)
        fig.colorbar(im,ax=ax,shrink=.75,label='Pearson r (−1 to +1)')
        fig.text(.5,.005,'Gray = undefined (constant values or insufficient pairs). Five-question correlations are exploratory.',ha='center',fontsize=9)
        save(fig,name+'.png')

    quality_columns=[f'rag_{kind}_{key}' for kind in ['short','long'] for key,_ in families]
    quality_data=vals[[c for c in quality_columns+['llm_judge_score_0_to_5'] if c in vals]].copy()
    quality_data.columns=[c.replace('rag_','').replace('llm_judge_score_0_to_5','LLM judge (joint)') for c in quality_data]
    correlation_plot(quality_data,'16_answer_metric_correlations','Current RAG answer metrics + LLM judge',True)
    correlation_plot(pd.concat([vals,history],axis=1),'17_all_numeric_metric_correlations',
                     'All numeric fields (current, historical and diagnostics)')

    # Include every numeric column, even new diagnostic columns added in later runs.
    for page,start in enumerate(range(0,len(vals.columns),12),1):
        subset=list(vals.columns)[start:start+12]
        fig,axes=plt.subplots(math.ceil(len(subset)/3),3,figsize=(15,math.ceil(len(subset)/3)*3.0),squeeze=False)
        for ax,c in zip(axes.flat,subset):
            v=vals[c];ax.plot(range(1,n+1),v,marker='o',markersize=3,linewidth=1,color='#2563eb')
            ax.set_title(f'{c}\nvalid {v.count()}/{n}',fontsize=9);ax.set_xlabel('Question order');ax.grid(alpha=.2)
        for ax in list(axes.flat)[len(subset):]:ax.set_visible(False)
        save(fig,f'15_all_numeric_metrics_page_{page:02d}.png')

    review=[]
    for _,r in df.iterrows():
        parsed=json.loads(r['llm_judge_json']) if pd.notna(r.get('llm_judge_json')) else {}
        review.append({'sample_id':r.sample_id,'question':r.question,
                       'reference_short_answers':r.ground_truth_short_answers,
                       'generated_short_answer':r.rag_short_answer,'generated_long_answer':r.rag_long_answer,
                       'answer_json_valid':r.get('answer_json_valid'),
                       'short_f1':r.rag_short_token_f1,'long_f1':r.rag_long_token_f1,
                       'judge_score':r.get('llm_judge_score_0_to_5'),
                       'judge_valid':r.get('judge_parse_ok'),
                       'judge_output_tokens':r.get('judge_completion_tokens'),
                       retrieval_metric:r[retrieval_metric]})
    pd.DataFrame(review).to_csv(out/'generated_answers_review.csv',index=False)
    count=int(judge.count());mean=judge.mean()
    lines=['# All-metrics and generated-answer inspection','',f'Generation rows inspected: {n}. Numeric fields plotted: {len(vals.columns)}.',
           f'Valid judge scores: {count}/{n}. Mean judge score: {mean:.3f}/5 over valid scores only.',
           f'{retrieval_metric}: {int(vals[retrieval_metric].sum())}/{n}.','',
           'Missing judge scores are shown as missing, never zero. No model calls were made by this plotting script.',
           'Legacy fusion averages four overlap measures plus a normalized judge when present; its denominator differs for rows with missing judge scores. Interpret it cautiously.',
           history_note,
           'Stored baseline_* values describe historical ELOQUENCE outputs, not a matched fresh no-RAG experiment. They have their own chart.',
           'Exact-match and max-over-alternative-reference F1 may penalize answers listing several valid names or combined alternatives. Recall-heavy ROUGE can look high despite extra text.',
           ('High overlap can reflect copying source passages. This is source-selected RAG, not closed-book or open-web QA.' if clean else 'High overlap can reflect copying reference-containing documents. These scores are not closed-book performance.'),'',
           '## Metric coverage','','Metric | Valid rows | Missing | Mean','--- | ---: | ---: | ---:']
    for _,r in stats.iterrows():lines.append(f'{r.metric} | {r.valid_rows} | {r.missing_rows} | {r["mean"]:.6f}')
    lines+=['','## New plots','']
    for name in produced:lines += [f'![{name}](plots/{name})','']
    (out/'ALL_METRICS_REPORT.md').write_text('\n'.join(lines)+'\n')
    print(f'Plotted {len(vals.columns)} numeric fields into {len(produced)} new charts. Judge coverage {count}/{n}.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=Path(__file__).resolve().parent/'results_first5')
    plot_all(parser.parse_args().results)
