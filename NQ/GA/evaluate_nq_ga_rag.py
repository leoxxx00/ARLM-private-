"""Sequential, reference-guided prompt selection for Natural Questions."""
import argparse
import csv
import difflib
import fcntl
import json
import random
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


def optimize(llm, store, manifest, row, cfg, options):
    sid, question = row["sample_id"], row["question"]
    rng = random.Random(f"{cfg.seed}/{sid}")
    initial = row["answering_instructions"]
    retrieved = store.similarity_search(question, k=min(cfg.top_k, manifest["chunk_count"]))
    docs, original_messages, _ = base.fit_retrieval(llm, question, retrieved, cfg.n_ctx, cfg.max_tokens, initial)
    evidence = [{"id": d.metadata["sample_id"], "text": d.page_content} for d in docs]
    schema = deepcopy(base.ANSWER_SCHEMA)
    schema["properties"]["evidence_sample_ids"]["items"]["enum"] = sorted(d["id"] for d in evidence)
    history, valid = [], []
    counts = {"baseline_generation": 0, "mutation": 0, "candidate_generation": 0, "final_judge": 0}
    seen = set()

    def evaluate(instructions, record, original=False):
        messages = original_messages if original else [
            {"role": "system", "content": base.SYSTEM},
            {"role": "user", "content": base.build_generation_prompt(question, docs, instructions)}]
        record.update(instructions=instructions, generation_messages=messages)
        if base.prompt_tokens(llm, messages) + cfg.max_tokens + 32 > cfg.n_ctx:
            raise ValueError("Candidate exceeds fixed evidence budget")
        counts["baseline_generation" if original else "candidate_generation"] += 1
        parsed = complete(llm, messages, schema, cfg.temperature, cfg.max_tokens, cfg.seed)
        answer = {k: parsed[k] for k in KINDS}
        if not all(isinstance(v, str) for v in answer.values()):
            raise ValueError("Invalid answer strings")
        scores = {k:v for k,v in base.assess(row, answer).items() if k.startswith("rag_")}
        fitness = (scores["rag_short_token_f1"] + scores["rag_long_token_f1"]) / 2
        record.update(answer=answer, response=parsed, scores=scores, fitness=fitness)
        valid.append(record)

    first = {"id": 0, "parents": [], "generation": 1}
    history.append(first)
    evaluate(initial, first, True)
    seen.add(dump(initial))
    parents = [first]
    for generation in range(1, options.generations + 1):
        for _ in range(options.population - len(parents)):
            a, b = rng.sample(parents, 2) if len(parents) >= 2 else (parents[0], parents[0])
            child = {KINDS[0]: a["instructions"][KINDS[0]], KINDS[1]: b["instructions"][KINDS[1]]}
            focus = rng.choice(["precision of the short answer", "coverage of the long answer",
                                "faithful use of evidence", "directness of both answers"])
            messages = [{"role":"system","content":"Edit reusable QA instructions. Return only two JSON string fields, short_answer and long_answer. Preserve the task. Never insert answers or examples."},
                        {"role":"user","content":f"Refine these instructions for {focus}. Keep them concise.\n{dump(child)}"}]
            seed = rng.randrange(2**31)
            record = {"id":len(history), "parents":[a["id"], b["id"]], "generation":generation,
                      "mutation_messages":messages, "mutation_seed":seed}
            history.append(record)
            counts["mutation"] += 1
            try:
                instructions = complete(llm, messages, MUTATION_SCHEMA, 0.7, 320, seed)
                record["instructions"] = instructions
                if not all(isinstance(instructions.get(k), str) and instructions[k].strip() for k in KINDS):
                    raise ValueError("Empty mutation")
                if dump(instructions) in seen:
                    raise ValueError("Duplicate instructions")
                seen.add(dump(instructions))
                evaluate(instructions, record)
            except ValueError as exc:
                record["excluded"] = str(exc)
        parents = sorted(valid, key=lambda c:(-c["fitness"], c["id"]))[:2]
    winner = parents[0]
    if len(valid) == 1:
        raise RuntimeError(f"{sid}: no valid distinct offspring; inspect the mutation budget and candidate constraints")
    summary = {"sample_id":sid, "question":question, "passage_ids":dump([d["id"] for d in evidence]),
               "winner_id":winner["id"], "original_retained":winner is first,
               "selection":"Per-question reference-guided F1"}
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
    return {"summary":summary,"evidence":evidence,"history":history,"judgments":judgments,"calls":counts}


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
    for ax, stage, title in zip(axes, ("initial", "final"), ("Original RAG prompt", "GA-selected prompt")):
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
    fig.suptitle(f"Local Llama + RAG: per-question reference-guided selection (n={len(frame)})")
    fig.savefig(out / "quality_metrics.png", dpi=180)
    plt.close(fig)


def main(*, retrieval="hash", entrypoint=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-rows",type=int,default=1)
    parser.add_argument("--population",type=int,default=4)
    parser.add_argument("--generations",type=int,default=2)
    parser.add_argument("--out-dir",type=Path,required=True)
    parser.add_argument("--plot-only",action="store_true")
    args = parser.parse_args()
    if args.max_rows<1 or args.population<3 or args.generations<1:
        parser.error("Use positive row/generation counts and a population of at least 3")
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
        settings = {"baseline":config,"fingerprints":fingerprints,"population":args.population,
                    "generations":args.generations,"ids":[r["sample_id"] for r in rows],
                    "tie_break":"earliest candidate, original first"}
        open_store = base.open_database
        if retrieval == "bm25":
            from evaluate_nq_rag_bm25 import ARLM, open_bm25

            open_store = open_bm25
            settings["retrieval"] = "BM25 over existing Chroma passages"
            fingerprints.update(
                bm25_entrypoint=base.sha(entrypoint),
                bm25_adapter=base.sha(RAG/"evaluate_nq_rag_bm25.py"),
                bm25_ranker=base.sha(ARLM/"evaluate_nq_arlm_rag.py"),
            )
        path = out/"settings.json"
        if path.exists():
            previous = json.loads(path.read_text())
            if previous["fingerprints"]["evaluator"] == "dd3b1ba49aaeaec47df14d02326f5b5f5da6bbe4f9ffd17b7a459ea3aeefb6dc":
                previous["fingerprints"]["evaluator"] = fingerprints["evaluator"]
        if path.exists() and previous != settings:
            raise ValueError("Different settings: use a new output folder")
        base.atomic_json(path,settings)
        checkpoints = out/"rows"; checkpoints.mkdir(exist_ok=True)
        pending = [(i,r) for i,r in enumerate(rows,1) if not (checkpoints/f"{i:06}.json").exists()]
        if pending:
            from llama_cpp import Llama
            store,manifest = open_store(Path(cfg.db_dir))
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
