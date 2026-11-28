"""Fixed-action RLM with recursive passage subcalls for Natural Questions."""
import argparse
import csv
import difflib
import fcntl
import json
import random
import re
import math
from collections import Counter
import sys
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
RAG = HERE.parent / "RAG"
sys.path.insert(0, str(RAG))
import evaluate_nq_rag as base

KINDS = ("short_answer", "long_answer")
METRICS = ("token_precision", "token_recall", "token_f1", "bleu", "rouge1", "rouge2", "rougeL")
MUTATION_SCHEMA = {"type": "object", "properties": {k: {"type": "string"} for k in KINDS},
                   "required": list(KINDS), "additionalProperties": False}


def dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def complete(llm, messages, schema, temperature, budget, seed):
    response = llm.create_chat_completion(messages=messages, temperature=temperature,
                max_tokens=budget, seed=seed, response_format={"type": "json_object", "schema": schema})
    choice = response["choices"][0]
    if choice["finish_reason"] != "stop":
        raise ValueError("Truncated completion")
    return json.loads(choice["message"]["content"])


class LexicalStore:
    """BM25 ranking over saved Chroma passages, using question words only."""
    def __init__(self, store):
        data = store.get(include=["documents", "metadatas"])
        self.docs = [base.Document(page_content=text, metadata=metadata)
                     for text, metadata in zip(data["documents"], data["metadatas"])]
        self.terms = [Counter(self.tokens(doc.page_content)) for doc in self.docs]
        self.lengths = [sum(terms.values()) for terms in self.terms]
        if not self.docs or not sum(self.lengths):
            raise ValueError("The passage collection is empty")
        self.average = sum(self.lengths) / len(self.lengths)
        self.frequency = Counter(word for terms in self.terms for word in terms)

    @staticmethod
    def tokens(text):
        stop = {"the", "a", "an", "is", "was", "were", "are", "of", "in", "at",
                "to", "by", "for", "and", "who", "what", "where", "when", "this"}
        return [word for word in re.findall(r"[a-z0-9]+", text.lower()) if word not in stop]

    def similarity_search(self, question, k):
        query = set(self.tokens(question))
        scores = []
        for index, terms in enumerate(self.terms):
            score = 0.0
            for word in query:
                frequency = terms[word]
                if frequency:
                    inverse_frequency = math.log(
                        1 + (len(self.docs) - self.frequency[word] + .5) / (self.frequency[word] + .5))
                    score += inverse_frequency * frequency * 2.5 / (
                        frequency + 1.5 * (.25 + .75 * self.lengths[index] / self.average))
            scores.append(score)
        order = sorted(range(len(scores)),
                       key=lambda index: (-scores[index], self.docs[index].metadata["sample_id"]))
        return [self.docs[index] for index in order[:k]]


EVIDENCE_RULES = 'Use only evidence about the exact entities and event in the question. Absence of a fact from a passage does not establish that the fact is false. Never infer that a person did not write a song merely because the retrieved passages discuss other songs. Do not transfer dates or places from unrelated events. If evidence is insufficient, explicitly say the retrieved passages do not establish the answer. In extraction subcalls, mark unrelated passages irrelevant and leave answer candidates empty. In aggregation, discard irrelevant subresults. Factual correctness takes precedence over matching words.'

class LoggedModel:
    def __init__(self, llm, cfg, instructions, schema):
        self.llm, self.cfg, self.instructions = llm, cfg, instructions
        self.schema = schema
        self.calls = []

    def ask(self, messages, temperature, max_tokens):
        messages = deepcopy(messages)
        messages[0]["content"] += "\n" + EVIDENCE_RULES
        is_root = messages[0]["content"].startswith("You are the root recursive language model aggregator.")
        if is_root or "Algorithm 1" in messages[0]["content"]:
            messages[-1]["content"] += "\nAnswer instructions:\n" + dump(self.instructions)
        if base.prompt_tokens(self.llm, messages) + max_tokens + 32 > self.cfg.n_ctx:
            raise ValueError("RLM context budget exceeded; reduce --repl-max-steps")
        extraction = "evidence extraction sub-call" in messages[0]["content"]
        response_schema = self.schema if is_root else None
        if extraction:
            response_schema = {"type":"object","properties":{
                "relevant":{"type":"boolean"},
                "short_answer_candidate":{"type":"string","maxLength":80},
                "long_answer_evidence":{"type":"string","maxLength":240},
                "confidence":{"type":"number","enum":[0,.5,1]}},
                "required":["relevant","short_answer_candidate","long_answer_evidence","confidence"],
                "additionalProperties":False}
        response = self.llm.create_chat_completion(messages=messages, temperature=temperature,
                    max_tokens=max_tokens, seed=self.cfg.seed,
                    response_format={"type":"json_object", **({"schema":response_schema} if response_schema else {})})
        choice = response["choices"][0]
        raw = choice["message"]["content"] or ""
        self.calls.append({"messages":messages,"response":raw,"usage":response.get("usage",{}),
                           "finish_reason":choice.get("finish_reason")})
        if choice.get("finish_reason") != "stop":
            raise ValueError("RLM call truncated")
        json.loads(raw)
        return raw


def optimize(llm, store, manifest, row, cfg, options):
    import rlm_engine
    docs = store.similarity_search(row["question"], k=min(cfg.top_k, manifest["chunk_count"]))
    used, messages, _ = base.fit_retrieval(llm,row["question"],docs,cfg.n_ctx,cfg.max_tokens,row["answering_instructions"])
    schema = deepcopy(base.ANSWER_SCHEMA)
    allowed = [d.metadata["sample_id"] for d in used]
    schema["properties"]["evidence_sample_ids"]["items"]["enum"] = sorted(allowed)
    initial = complete(llm,messages,schema,cfg.temperature,cfg.max_tokens,cfg.seed)
    sid, question = row["sample_id"], row["question"]
    evidence = [{"id":d.metadata["sample_id"],"text":d.page_content} for d in used]
    history, attempts = [], []
    counts = {"baseline_generation":1,"mutation":0,"rlm_calls":0,"final_judge":0}

    def candidate(identifier, instructions, answer, generation_messages):
        if not all(isinstance(answer.get(k),str) for k in KINDS):
            raise ValueError("Invalid answer strings")
        if not isinstance(answer.get("evidence_sample_ids"),list) or any(x not in allowed for x in answer["evidence_sample_ids"]):
            raise ValueError("Invalid evidence IDs")
        scores = {k:v for k,v in base.assess(row,answer).items() if k.startswith("rag_")}
        return {"id":identifier,"instructions":instructions,"answer":{k:answer[k] for k in KINDS},
                "generation_messages":generation_messages,"scores":scores,
                "fitness":(scores["rag_short_token_f1"]+scores["rag_long_token_f1"])/2}

    first = candidate(0,row["answering_instructions"],initial,messages)
    history.append(first)
    winner = first
    engine_cfg = SimpleNamespace(**{**vars(cfg),"dry_run":False,
                 "repl_max_steps":options.repl_max_steps,"repl_code_max_tokens":256,
                 "subcall_max_tokens":256,"final_max_tokens":cfg.max_tokens})
    for iteration in range(1,options.prompt_rounds+1):
        mutation_messages = [
            {"role":"system","content":"Refine reusable short and long QA instructions. Return two JSON strings short_answer and long_answer. Never insert answers or examples."},
            {"role":"user","content":"Make these instructions clearer for evidence-based answering. Preserve the task.\n"+dump(winner["instructions"])}]
        counts["mutation"] += 1
        instructions = complete(llm,mutation_messages,MUTATION_SCHEMA,.7,320,cfg.seed+iteration)
        if not all(isinstance(instructions.get(k),str) and instructions[k].strip() for k in KINDS):
            raise ValueError("Invalid revised instructions")
        runner = LoggedModel(llm,cfg,instructions,schema)
        recursive = rlm_engine.run_recursive_answer(runner,row["question"],used,engine_cfg)
        counts["rlm_calls"] += len(runner.calls)
        current = candidate(iteration,instructions,recursive["parsed_response"],runner.calls[-1]["messages"])
        current.update(parents=[winner["id"]],generation=iteration,mutation_messages=mutation_messages)
        history.append(current)
        attempts.append({"candidate_id":iteration,"calls":runner.calls,"repl":recursive})
        if current["fitness"] > winner["fitness"]:
            winner = current
    summary = {"sample_id":sid, "question":question, "passage_ids":dump([d["id"] for d in evidence]),
               "winner_id":winner["id"], "original_retained":winner is first,
               "selection":"Per-question reference-guided RLM prompt revision"}
    judgments = {}
    for label, candidate in (("initial",first), ("final",winner)):
        key = str(candidate["id"])
        if key not in judgments:
            counts["final_judge"] += 1
            judgments[key] = base.judge(llm, row, candidate["answer"], cfg)
        raw = judgments[key]["llm_judge_score_0_to_5"]
        summary.update({label+"_record_id":f"{sid}/{key}", label+"_instructions":dump(candidate["instructions"]),
                        label+"_prompt":candidate["generation_messages"][-1]["content"],
                        label+"_fitness":candidate["fitness"],label+"_judge_raw":raw,
                        label+"_judge_normalized":None if raw is None else raw/5})
        for name,value in {**candidate["answer"], **candidate["scores"]}.items():
            summary[label+"_"+name] = value
    def lines(candidate):
        return json.dumps(candidate["instructions"],ensure_ascii=False,indent=2).splitlines()
    summary["prompt_diff"] = "\n".join(difflib.unified_diff(lines(first),lines(winner),"initial","final",lineterm=""))
    return {"summary":summary,"evidence":evidence,"history":history,"judgments":judgments,"calls":counts,"repl_attempts":attempts}



def export(out):
    rows = [json.loads(p.read_text()) for p in sorted((out/"rows").glob("*.json"))]
    if not rows:
        raise ValueError("No completed questions")
    summaries = [row["summary"] for row in rows]
    with (out/"comparison.csv").open("w",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=summaries[0].keys())
        writer.writeheader()
        writer.writerows(summaries)
    with (out/"generation_records.jsonl").open("w") as file:
        for row in rows:
            for candidate in row["history"]:
                file.write(dump({"record_id":f'{row["summary"]["sample_id"]}/{candidate["id"]}',**candidate})+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    frame = pd.DataFrame(summaries)
    labels = ["Precision", "Recall", "F1", "BLEU-4", "ROUGE-1 recall",
              "ROUGE-2 recall", "ROUGE-L recall", "LLM-as-judge\n(score ÷ 5)"]
    fig, axes = plt.subplots(2, 1, figsize=(15, 10), layout="constrained")
    for ax, stage, title in zip(axes, ("initial", "final"), ("Original RAG prompt", "RLM final answer")):
        for kind, offset, color in (("short", -.18, "#4c78a8"), ("long", .18, "#f58518")):
            scores = [frame[f"{stage}_rag_{kind}_{metric}"].mean() for metric in METRICS]
            bars = ax.bar([i + offset for i in range(7)], scores, .36, color=color, label=kind.title())
            ax.bar_label(bars, fmt="%.3f", padding=3)
        judges = pd.to_numeric(frame[stage + "_judge_normalized"], errors="coerce").dropna()
        if len(judges):
            bar = ax.bar([7], [judges.mean()], .5, color="#59a14f", label="LLM judge (joint answer)")
            ax.bar_label(bar, fmt="%.3f", padding=3)
        ax.set_xticks(range(8), labels, rotation=12)
        ax.set(ylim=(0, 1.15), ylabel="Mean score (0–1)", title=f"{title}  ·  valid judges {len(judges)}/{len(frame)}")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
        ax.legend(loc="upper right", ncol=3)
    fig.suptitle(f"Local Llama + RAG: initial RAG and RLM (n={len(frame)})")
    fig.savefig(out / "quality_metrics.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-rows",type=int,default=1)
    parser.add_argument("--repl-max-steps",type=int,default=4)
    parser.add_argument("--prompt-rounds",type=int,default=2)
    parser.add_argument("--out-dir",type=Path,required=True)
    parser.add_argument("--plot-only",action="store_true")
    args = parser.parse_args()
    if args.max_rows<1 or args.repl_max_steps<1 or args.prompt_rounds<1:
        parser.error("Use positive row and step counts")
    out = args.out_dir.resolve()
    out.mkdir(parents=True,exist_ok=True)
    with (out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.plot_only:
            export(out)
            return
        config = json.loads((RAG/"results_chroma_all_articles_500/run_config.json").read_text())
        cfg = SimpleNamespace(**config)
        rows = base.load_data(Path(cfg.input),args.max_rows)
        fingerprints = {"dataset":base.sha(cfg.input),"db":base.sha(Path(cfg.db_dir)/"manifest.json"),
                        "evaluator":base.sha(__file__),"baseline":base.sha(base.__file__),
                        "helpers":base.sha(RAG/"legacy_helpers.py")}
        if fingerprints["dataset"]!=cfg.input_sha256 or fingerprints["db"]!=cfg.db_manifest_sha256:
            raise ValueError("Data or database differs from baseline")
        settings = {"retrieval":"BM25 over existing Chroma passages","judge":"baseline reference-aware joint judge","algorithm":"fixed-action RLM", "baseline":config,"fingerprints":fingerprints,
                    "engine_sha":base.sha(HERE/"rlm_engine.py"),
                    "prompt_rounds":args.prompt_rounds,"repl_max_steps":args.repl_max_steps,"ids":[r["sample_id"] for r in rows]}
        path = out/"settings.json"
        if path.exists() and json.loads(path.read_text()) != settings:
            raise ValueError("Different settings: use a new output folder")
        base.atomic_json(path,settings)
        checkpoints = out/"rows"; checkpoints.mkdir(exist_ok=True)
        pending = [(i,r) for i,r in enumerate(rows,1) if not (checkpoints/f"{i:06}.json").exists()]
        if pending:
            from llama_cpp import Llama
            store,manifest = base.open_database(Path(cfg.db_dir))
            store = LexicalStore(store)
            with closing(Llama(model_path=cfg.model_path,n_ctx=cfg.n_ctx,n_threads=cfg.n_threads,n_gpu_layers=cfg.n_gpu_layers,
                       seed=cfg.seed,chat_format="llama-3",verbose=False)) as llm:
                for i,row in pending:
                    print(f"[{i}/{len(rows)}] {row['sample_id']}",flush=True)
                    result = optimize(llm,store,manifest,row,cfg,args)
                    base.atomic_json(checkpoints/f"{i:06}.json",result)
        export(out)
        print(f"Results: {out}",flush=True)


if __name__ == "__main__":
    main()
