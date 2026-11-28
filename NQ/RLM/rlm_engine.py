"""Action-loop functions adapted from RLM-main/nq_rlm_repl_rag_eval.py."""
from __future__ import annotations
import json
import re
from typing import Any, Dict, List
from legacy_helpers import parse_response

def compact_json(value):
    return json.dumps(value, ensure_ascii=False)

def ask_llm(llm, messages, temperature, max_tokens):
    return llm.ask(messages, temperature, max_tokens)

def make_environment(question: str, docs: list[Any]) -> Dict[str, Any]:
    snippets = []
    for index, doc in enumerate(docs, start=1):
        snippets.append(
            {
                "handle": f"P.snippets[{index - 1}]",
                "snippet_id": index,
                "sample_id": doc.metadata.get("sample_id", ""),
                "source": doc.metadata.get("source", ""),
                "text": doc.page_content,
                "chars": len(doc.page_content),
            }
        )
    prompt = {
        "question": question,
        "snippets": snippets,
        "instruction": (
            "Answer using recursive sub-results over snippets. Return JSON with "
            "long_answer, short_answer, confidence, and evidence_sample_ids."
        ),
    }
    return {
        "P": prompt,
        "metadata": {
            "P_handle": "P",
            "question_chars": len(question),
            "snippet_count": len(snippets),
            "total_snippet_chars": sum(item["chars"] for item in snippets),
            "available_handles": [item["handle"] for item in snippets],
        },
    }

def subcall_prompt(question: str, snippet: Dict[str, Any]) -> str:
    return (
        "You are a recursive sub-call in an RLM scaffold. Inspect only this snippet "
        "and extract evidence relevant to the question. Return only valid JSON with "
        "keys snippet_id, sample_id, relevant, short_answer_candidate, "
        "long_answer_evidence, confidence.\n\n"
        f"Question: {question}\n\n"
        f"Snippet handle: {snippet['handle']}\n"
        f"Sample id: {snippet['sample_id']}\n"
        f"Source: {snippet['source']}\n\n"
        f"Snippet text:\n{snippet['text']}"
    )

def final_prompt(question: str, environment_metadata: Dict[str, Any], sub_results: List[Dict[str, Any]]) -> str:
    return (
        "You are the root RLM call. The full prompt/evidence is stored outside your "
        "context as variable P. You have only metadata plus recursive sub-call "
        "results. Aggregate the sub-results and answer the original question. "
        "Return only valid JSON with keys long_answer, short_answer, confidence, "
        "and evidence_sample_ids.\n\n"
        f"Question: {question}\n\n"
        f"External environment metadata:\n{json.dumps(environment_metadata, ensure_ascii=False)}\n\n"
        f"Recursive sub-call results:\n{json.dumps(sub_results, ensure_ascii=False)}"
    )

def metadata_for_repl(state: Dict[str, Any]) -> Dict[str, Any]:
    env = state["environment"]
    return {
        "P_handle": env["metadata"].get("P_handle", "P"),
        "available_handles": env["metadata"].get("available_handles", []),
        "snippet_count": env["metadata"].get("snippet_count", 0),
        "sub_result_count": len(state.get("sub_results", [])),
        "last_hits_count": len(state.get("last_hits", [])),
        "final_is_set": state.get("final") is not None,
        "allowed_functions": [
            "find_snippets(keyword, window=400, max_hits=5)",
            "batch_classify_snippets()",
            "sub_RLM(handles)",
            "root_aggregate()",
            "FINAL_VAR(value)",
        ],
    }

def build_repl_code_prompt(question: str, state: Dict[str, Any], history: List[Dict[str, Any]]) -> str:
    compact_history = history[-2:]
    return (
        "You are controlling a safe REPL for a Recursive Language Model. "
        "The full prompt and retrieved evidence are stored in external variable P. "
        "Choose exactly one next action. Return only valid JSON, no markdown.\n\n"
        "Allowed actions:\n"
        '{"action":"find_snippets","keyword":"...","window":400,"max_hits":5}\n'
        '{"action":"batch_classify_snippets"}\n'
        '{"action":"sub_RLM","handles":["P.snippets[0]"]}\n'
        '{"action":"root_aggregate"}\n'
        '{"action":"FINAL_VAR","value":{"long_answer":"...","short_answer":"...",'
        '"confidence":0.0,"evidence_sample_ids":[]}}\n\n'
        "Rules:\n"
        "- First search/classify if you are unsure which snippets matter.\n"
        "- Use sub_RLM before root_aggregate unless useful sub-results already exist.\n"
        "- Use root_aggregate to create the final answer from sub-results.\n"
        "- Use FINAL_VAR only when the answer JSON is already available.\n\n"
        f"Question:\n{question}\n\n"
        f"Current metadata:\n{json.dumps(metadata_for_repl(state), ensure_ascii=False)}\n\n"
        f"Recent REPL history:\n{json.dumps(compact_history, ensure_ascii=False)}"
    )

def parse_repl_code(code: str) -> Dict[str, Any]:
    text = str(code).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    find_match = re.search(r"find_snippets\(\s*['\"](.+?)['\"]", text, flags=re.S)
    if find_match:
        return {"action": "find_snippets", "keyword": find_match.group(1)}

    if "batch_classify_snippets" in text:
        return {"action": "batch_classify_snippets"}

    if "root_aggregate" in text:
        return {"action": "root_aggregate"}

    if "FINAL_VAR" in text:
        return {"action": "FINAL_VAR", "value": parse_response(text)}

    return {"action": "unknown", "raw_code": text}

def find_snippets_action(state: Dict[str, Any], keyword: str, window: int = 400, max_hits: int = 5) -> Dict[str, Any]:
    hits = []
    for snippet in state["environment"]["P"]["snippets"]:
        text = snippet.get("text", "")
        start = 0
        while True:
            idx = text.lower().find(str(keyword).lower(), start)
            if idx == -1:
                break
            left = max(0, idx - window)
            right = min(len(text), idx + len(str(keyword)) + window)
            hits.append(
                {
                    "handle": snippet["handle"],
                    "sample_id": snippet.get("sample_id", ""),
                    "keyword": keyword,
                    "snippet": text[left:right],
                }
            )
            if len(hits) >= max_hits:
                return {"hits": hits, "hit_count": len(hits)}
            start = idx + 1
    return {"hits": hits, "hit_count": len(hits)}

def batch_classify_snippets_action(question: str, state: Dict[str, Any]) -> Dict[str, Any]:
    question_tokens = set(re.findall(r"[a-z0-9]+", question.lower()))
    labels = []
    for snippet in state["environment"]["P"]["snippets"]:
        text_tokens = set(re.findall(r"[a-z0-9]+", snippet.get("text", "").lower()))
        overlap = sorted(question_tokens & text_tokens)
        score = len(overlap)
        labels.append(
            {
                "handle": snippet["handle"],
                "sample_id": snippet.get("sample_id", ""),
                "category": "likely_relevant" if score else "unknown",
                "overlap_score": score,
                "overlap_terms": overlap[:20],
            }
        )
    labels.sort(key=lambda item: item["overlap_score"], reverse=True)
    return {"classifications": labels}

def handles_from_action(action: Dict[str, Any], state: Dict[str, Any]) -> List[str]:
    handles = action.get("handles") or action.get("handle") or []
    if isinstance(handles, str):
        handles = [handles]
    if not handles:
        hits = state.get("last_hits", [])
        handles = [hit.get("handle", "") for hit in hits if hit.get("handle")]
    if not handles:
        labels = state.get("snippet_classifications", [])
        handles = [item["handle"] for item in labels[: state["top_k"]] if item.get("handle")]
    if not handles:
        handles = state["environment"]["metadata"].get("available_handles", [])
    return list(dict.fromkeys(handles))

def sub_rlm_one(
    llm: Llama | None,
    question: str,
    snippet: Dict[str, Any],
    cfg: RlmConfig,
) -> tuple[Dict[str, Any], str, str]:
    prompt = subcall_prompt(question, snippet)
    if cfg.dry_run:
        raw = json.dumps(
            {
                "snippet_id": snippet["snippet_id"],
                "sample_id": snippet["sample_id"],
                "relevant": True,
                "short_answer_candidate": "",
                "long_answer_evidence": snippet["text"][:700],
                "confidence": 0.0,
            }
        )
    else:
        assert llm is not None
        raw = ask_llm(
            llm,
            [
                {
                    "role": "system",
                    "content": "You are a precise recursive evidence extraction sub-call.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=cfg.subcall_max_tokens,
        )
    parsed = parse_response(raw)
    parsed.setdefault("snippet_id", snippet["snippet_id"])
    parsed.setdefault("sample_id", snippet["sample_id"])
    parsed.setdefault("handle", snippet["handle"])
    return parsed, raw, prompt

def root_aggregate_action(
    llm: Llama | None,
    question: str,
    state: Dict[str, Any],
    cfg: RlmConfig,
) -> tuple[Dict[str, Any], str, str]:
    root_prompt = final_prompt(
        question,
        state["environment"]["metadata"],
        state.get("sub_results", []),
    )
    if cfg.dry_run:
        raw = json.dumps(
            {
                "long_answer": " ".join(
                    str(item.get("long_answer_evidence", ""))
                    for item in state.get("sub_results", [])
                )[:900],
                "short_answer": "",
                "confidence": 0.0,
                "evidence_sample_ids": [
                    item.get("sample_id", "") for item in state.get("sub_results", [])
                ],
            }
        )
    else:
        assert llm is not None
        raw = ask_llm(
            llm,
            [
                {
                    "role": "system",
                    "content": "You are the root recursive language model aggregator.",
                },
                {"role": "user", "content": root_prompt},
            ],
            temperature=cfg.temperature,
            max_tokens=cfg.final_max_tokens,
        )
    return parse_response(raw), raw, root_prompt

def execute_repl_action(
    llm: Llama | None,
    question: str,
    state: Dict[str, Any],
    code: str,
    cfg: RlmConfig,
) -> tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    action = parse_repl_code(code)
    name = str(action.get("action", "")).strip()
    stdout: Dict[str, Any] = {"action": name}
    trace_events: List[Dict[str, Any]] = []

    if name == "find_snippets":
        result = find_snippets_action(
            state,
            keyword=str(action.get("keyword", question.split()[0] if question.split() else "")),
            window=int(action.get("window", 400) or 400),
            max_hits=int(action.get("max_hits", 5) or 5),
        )
        state["last_hits"] = result["hits"]
        stdout.update(result)
        print(
            f"[repl-action] find_snippets keyword={action.get('keyword', '')} "
            f"hits={result['hit_count']}",
            flush=True,
        )

    elif name == "batch_classify_snippets":
        result = batch_classify_snippets_action(question, state)
        state["snippet_classifications"] = result["classifications"]
        stdout.update(result)
        top_label = result["classifications"][0] if result["classifications"] else {}
        print(
            "[repl-action] batch_classify_snippets "
            f"count={len(result['classifications'])} "
            f"top_handle={top_label.get('handle', '')} "
            f"top_score={top_label.get('overlap_score', '')}",
            flush=True,
        )

    elif name == "sub_RLM":
        handles = handles_from_action(action, state)
        print(
            f"[repl-action] sub_RLM handles={', '.join(handles)}",
            flush=True,
        )
        snippets = {
            snippet["handle"]: snippet for snippet in state["environment"]["P"]["snippets"]
        }
        new_results = []
        for handle in handles:
            snippet = snippets.get(handle)
            if not snippet:
                continue
            print(
                f"[sub_RLM] Calling evidence extractor handle={handle} "
                f"sample_id={snippet.get('sample_id', '')}",
                flush=True,
            )
            parsed, raw, prompt = sub_rlm_one(llm, question, snippet, cfg)
            state["sub_results"].append(parsed)
            new_results.append(parsed)
            print(
                f"[sub_RLM] Done handle={handle} "
                f"relevant={parsed.get('relevant', '')} "
                f"confidence={parsed.get('confidence', '')}",
                flush=True,
            )
            trace_events.append(
                {
                    "event": "sub_RLM",
                    "handle": handle,
                    "prompt_chars": len(prompt),
                    "raw_response": raw,
                    "parsed_response": parsed,
                }
            )
        stdout.update({"handles": handles, "new_sub_result_count": len(new_results)})

    elif name == "root_aggregate":
        if not state.get("sub_results"):
            print("[repl-action] root_aggregate requested with no sub_results; auto-running sub_RLM", flush=True)
            for snippet in state["environment"]["P"]["snippets"]:
                print(
                    f"[sub_RLM] Auto before root handle={snippet['handle']} "
                    f"sample_id={snippet.get('sample_id', '')}",
                    flush=True,
                )
                parsed, raw, prompt = sub_rlm_one(llm, question, snippet, cfg)
                state["sub_results"].append(parsed)
                trace_events.append(
                    {
                        "event": "sub_RLM_auto_before_root",
                        "handle": snippet["handle"],
                        "prompt_chars": len(prompt),
                        "raw_response": raw,
                        "parsed_response": parsed,
                    }
                )
        print(
            f"[root] Aggregating sub_results={len(state.get('sub_results', []))}",
            flush=True,
        )
        parsed_final, raw_final, root_prompt = root_aggregate_action(llm, question, state, cfg)
        state["root_prompt"] = root_prompt
        state["raw_response"] = raw_final
        state["parsed_response"] = parsed_final
        state["final"] = parsed_final
        stdout.update({"final_set": True, "parsed_response": parsed_final})
        trace_events.append(
            {
                "event": "root_aggregate",
                "prompt_chars": len(root_prompt),
                "raw_response": raw_final,
                "parsed_response": parsed_final,
            }
        )
        print(
            f"[root] Done short_answer={str(parsed_final.get('short_answer', ''))[:120]} "
            f"confidence={parsed_final.get('confidence', '')}",
            flush=True,
        )

    elif name == "FINAL_VAR":
        value = action.get("value", {})
        if not isinstance(value, dict):
            value = {"long_answer": str(value), "short_answer": "", "confidence": None}
        state["final"] = value
        state["parsed_response"] = value
        state["raw_response"] = json.dumps(value, ensure_ascii=False)
        stdout.update({"final_set": True, "parsed_response": value})
        print("[repl-action] FINAL_VAR set directly", flush=True)

    else:
        stdout.update(
            {
                "error": "Unknown action; expected find_snippets, batch_classify_snippets, sub_RLM, root_aggregate, or FINAL_VAR.",
                "raw_code": code,
            }
        )
        print(f"[repl-action] Unknown action raw={str(code)[:160]}", flush=True)

    return state, stdout, trace_events

def run_recursive_answer(
    llm: Llama | None,
    question: str,
    docs: list[Any],
    cfg: RlmConfig,
) -> Dict[str, Any]:
    env = make_environment(question, docs)
    state: Dict[str, Any] = {
        "environment": env,
        "sub_results": [],
        "last_hits": [],
        "snippet_classifications": [],
        "final": None,
        "top_k": cfg.top_k,
    }
    history: List[Dict[str, Any]] = [
        {
            "type": "metadata",
            "value": metadata_for_repl(state),
        }
    ]
    trace: List[Dict[str, Any]] = [
        {
            "node": "init_repl_environment",
            "paper_principle": "P is kept as an external variable; root sees metadata/handles.",
            "metadata": env["metadata"],
        }
    ]
    print(
        "[repl] InitREPL(P): "
        f"snippets={env['metadata']['snippet_count']} "
        f"chars={env['metadata']['total_snippet_chars']} "
        f"handles={', '.join(env['metadata']['available_handles'])}",
        flush=True,
    )

    fallback_actions = [
        {"action": "batch_classify_snippets"},
        {"action": "sub_RLM", "handles": env["metadata"]["available_handles"]},
        {"action": "root_aggregate"},
    ]
    code_call_count = 0
    for step in range(1, cfg.repl_max_steps + 1):
        if cfg.dry_run:
            action = fallback_actions[min(step - 1, len(fallback_actions) - 1)]
            code = json.dumps(action, ensure_ascii=False)
        else:
            assert llm is not None
            code_prompt = build_repl_code_prompt(question, state, history)
            print(
                f"[repl] Step {step}/{cfg.repl_max_steps}: asking LLM for next REPL action",
                flush=True,
            )
            code = ask_llm(
                llm,
                [
                    {
                        "role": "system",
                        "content": (
                            "You are the LLM in Algorithm 1 of a Recursive "
                            "Language Model. Return only the next safe REPL "
                            "action as JSON."
                        ),
                    },
                    {"role": "user", "content": code_prompt},
                ],
                temperature=0.0,
                max_tokens=cfg.repl_code_max_tokens,
            )
            code_call_count += 1

        proposed = parse_repl_code(code)
        prior = [parse_repl_code(item["value"]).get("action") for item in history if item.get("type") == "code"]
        if proposed.get("action") in prior:
            forced = {"action":"root_aggregate"} if state.get("sub_results") else {"action":"sub_RLM","handles":env["metadata"]["available_handles"]}
            trace.append({"node":"progress_guard","proposed":proposed,"executed":forced})
            code = json.dumps(forced)
        action_preview = parse_repl_code(code)
        print(
            f"[repl] Step {step}/{cfg.repl_max_steps}: action={action_preview.get('action')} "
            f"sub_results_before={len(state.get('sub_results', []))}",
            flush=True,
        )
        state, stdout, extra_events = execute_repl_action(llm, question, state, code, cfg)
        print(
            f"[repl] Step {step}/{cfg.repl_max_steps}: stdout_keys={list(stdout.keys())} "
            f"sub_results_after={len(state.get('sub_results', []))} "
            f"final_set={state.get('final') is not None}",
            flush=True,
        )
        history.append({"type": "code", "step": step, "value": code})
        history.append(
            {
                "type": "stdout_metadata",
                "step": step,
                "value": {
                    "stdout": stdout,
                    "metadata": metadata_for_repl(state),
                },
            }
        )
        trace.append(
            {
                "node": "repl_step",
                "step": step,
                "code": code,
                "parsed_action": parse_repl_code(code),
                "stdout": stdout,
                "metadata_after": metadata_for_repl(state),
            }
        )
        trace.extend(extra_events)
        if state.get("final") is not None:
            print(f"[repl] Final set at step {step}", flush=True)
            break

    if state.get("final") is None:
        print(
            "[repl] No FINAL from REPL loop; running fallback sub_RLM calls and root aggregation",
            flush=True,
        )
        trace.append(
            {
                "node": "repl_fallback",
                "reason": "REPL loop ended without FINAL; running all sub_RLM calls then root_aggregate.",
            }
        )
        for snippet in env["P"]["snippets"]:
            print(
                f"[repl] Fallback sub_RLM: handle={snippet['handle']} "
                f"sample_id={snippet.get('sample_id', '')}",
                flush=True,
            )
            parsed, raw, prompt = sub_rlm_one(llm, question, snippet, cfg)
            state["sub_results"].append(parsed)
            trace.append(
                {
                    "node": "sub_RLM_fallback",
                    "snippet_handle": snippet["handle"],
                    "prompt_chars": len(prompt),
                    "raw_response": raw,
                    "parsed_response": parsed,
                }
            )
        parsed_final, raw_final, root_prompt = root_aggregate_action(llm, question, state, cfg)
        state["root_prompt"] = root_prompt
        state["raw_response"] = raw_final
        state["parsed_response"] = parsed_final
        state["final"] = parsed_final
        trace.append(
            {
                "node": "root_rlm_aggregate_fallback",
                "prompt_chars": len(root_prompt),
                "raw_response": raw_final,
                "parsed_response": parsed_final,
            }
        )

    print(
        "[repl] Complete: "
        f"steps={sum(1 for item in trace if item.get('node') == 'repl_step')} "
        f"code_calls={code_call_count} "
        f"sub_results={len(state.get('sub_results', []))}",
        flush=True,
    )
    return {
        "environment": env,
        "sub_results": state.get("sub_results", []),
        "root_prompt": state.get("root_prompt", ""),
        "raw_response": state.get("raw_response", compact_json(state.get("final", {}))),
        "parsed_response": state.get("parsed_response", state.get("final", {})),
        "trace": trace,
        "repl_history": history,
        "repl_final_state": {
            "metadata": metadata_for_repl(state),
            "last_hits": state.get("last_hits", []),
            "snippet_classifications": state.get("snippet_classifications", []),
            "final": state.get("final"),
        },
        "repl_code_call_count": code_call_count,
        "repl_step_count": sum(1 for item in trace if item.get("node") == "repl_step"),
    }