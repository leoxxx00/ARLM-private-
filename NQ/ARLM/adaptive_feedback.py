from __future__ import annotations
from typing import Any, Dict, List

def default_p_loop() -> Dict[str, Any]:
    return {
        "loop_index": 1,
        "best_loop": 0,
        "best_score": 0.0,
        "metric_targets": {
            "short_f1": 0.80,
            "long_f1": 0.45,
            "short_bleu": 0.20,
            "long_bleu": 0.20,
            "short_rouge1": 0.80,
            "long_rouge1": 0.35,
            "judge_norm": 0.80,
            "quality": 0.50,
        },
        "reward_signal": {
            "summary": "No prior reward yet. First loop should gather evidence, answer compactly, and aggregate.",
            "metrics": {},
            "actions": [],
        },
        "punishment_signal": {
            "summary": "No prior punishment yet.",
            "metrics": {},
            "actions": [],
        },
        "reward_history": [],
        "punishment_history": [],
        "previous_attempts": [],
        "policy_rules": [
            "Use P_loop feedback to avoid repeating failed REPL action patterns.",
            "If previous loop had low short F1, force a compact exact short_answer.",
            "If previous loop had low long F1, include direct evidence text in long_answer.",
            "If P_loop contains punished metrics, explicitly repair those metrics in the next answer.",
            "If P_loop contains rewarded actions, reuse that strategy only when it still fits the evidence.",
            "Do not spend all short REPL steps only classifying snippets.",
            "After one classify/search, call sub_RLM on the best handles, then aggregate.",
        ],
        "avoid_patterns": [],
    }

def metric_breakdown(metrics, judge):
    values = {
        "short_f1":metrics["rag_short_token_f1"], "long_f1":metrics["rag_long_token_f1"],
        "short_bleu":metrics["rag_short_bleu"], "long_bleu":metrics["rag_long_bleu"],
        "short_rouge1":metrics["rag_short_rouge1"], "long_rouge1":metrics["rag_long_rouge1"],
        "judge_norm":judge["llm_judge_score_0_to_5"]/5,
    }
    weights = dict(short_f1=.15,long_f1=.20,short_bleu=.10,long_bleu=.10,
                   short_rouge1=.10,long_rouge1=.10,judge_norm=.20)
    values["quality"] = sum(values[key]*weight for key,weight in weights.items())
    return values

def build_reward_punishment(
    p_loop: Dict[str, Any],
    parsed: Dict[str, Any],
    metrics: Dict[str, Any],
    judge: Dict[str, Any],
    action_counts: Dict[str, int],
    final_set: bool,
) -> Dict[str, Dict[str, Any]]:
    values = metric_breakdown(metrics, judge)
    targets = p_loop.get("metric_targets", default_p_loop()["metric_targets"])
    rewards: Dict[str, float] = {}
    punishments: Dict[str, float] = {}
    for key, target in targets.items():
        value = values.get(key, 0.0)
        target_value = float(target)
        if value >= target_value:
            rewards[key] = round(value - target_value, 3)
        else:
            punishments[key] = round(target_value - value, 3)

    rewarded_actions: List[str] = []
    punished_actions: List[str] = []
    if parsed.get("short_answer"):
        rewarded_actions.append("returned_non_empty_short_answer")
    else:
        punished_actions.append("empty_short_answer")
    if final_set:
        rewarded_actions.append("set_final_inside_repl")
    else:
        punished_actions.append("missed_FINAL_or_root_aggregate_before_step_limit")
    if action_counts.get("sub_RLM", 0) > 0:
        rewarded_actions.append("used_sub_RLM_evidence_extraction")
    else:
        punished_actions.append("no_sub_RLM_before_fallback")
    if action_counts.get("batch_classify_snippets", 0) >= 3:
        punished_actions.append("overused_batch_classify_without_extraction")
    if action_counts.get("find_snippets", 0) >= 3 and action_counts.get("sub_RLM", 0) == 0:
        punished_actions.append("repeated_search_without_evidence_extraction")

    strongest_reward = sorted(rewards, key=rewards.get, reverse=True)[:3]
    strongest_punishment = sorted(punishments, key=punishments.get, reverse=True)[:4]
    reward_summary = (
        "Reward: preserve " + ", ".join(strongest_reward + rewarded_actions[:2])
        if strongest_reward or rewarded_actions
        else "Reward: no strong positive signal yet."
    )
    punishment_summary = (
        "Punishment: repair " + ", ".join(strongest_punishment + punished_actions[:3])
        if strongest_punishment or punished_actions
        else "Punishment: no major failure signal."
    )
    return {
        "reward_signal": {
            "summary": reward_summary,
            "metrics": {key: round(values.get(key, 0.0), 3) for key in rewards},
            "margins": rewards,
            "actions": rewarded_actions,
        },
        "punishment_signal": {
            "summary": punishment_summary,
            "metrics": {key: round(values.get(key, 0.0), 3) for key in punishments},
            "gaps": punishments,
            "actions": punished_actions,
        },
    }
