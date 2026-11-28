#!/usr/bin/env python3
"""Compare the five Natural Questions BM25 runs over 500 matched questions."""
"""
/Users/htet/anaconda3/bin/python 
"/Users/htet/Desktop/ARLM/Sectors/NQ/500BM25/compare_bm25_models.py"
"""

import argparse
import csv
from math import isclose
from pathlib import Path
from statistics import fmean

MODELS = {
    "RAG": ("RAGB.csv", "#2ca02c"),
    "GA": ("GAAB.csv", "#ff7f0e"),
    "ES": ("ES.csv", "#d62728"),
    "RLM": ("RLMB.csv", "#9467bd"),
    "ARLM": ("ARLMB.csv", "#8a920f"),
}
METRICS = {
    "Short F1": "rag_short_token_f1",
    "Long F1": "rag_long_token_f1",
    "Short BLEU-4": "rag_short_bleu",
    "Long BLEU-4": "rag_long_bleu",
    "Short ROUGE-1": "rag_short_rouge1",
    "Long ROUGE-1": "rag_long_rouge1",
}
JUDGE = "LLM judge"
COMBINED = "Combined score"
COMPONENTS = [*METRICS, JUDGE]
LABELS = [*COMPONENTS, COMBINED]
QUESTION_COUNT = 500
DEFAULT_INPUT = Path("/Users/htet/Desktop/ARLM/Sectors/NQ/500BM25")
RAG_TRACE = Path("RAG/results_bm25_500/nq_rag_llama_assessment_traces.csv")


def read_rows(path, columns):
    rows = {}
    required = {"sample_id", "question", *columns}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        missing = required.difference(fields)
        if missing:
            raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
        if len(fields) != len(set(fields)):
            raise ValueError(f"{path}: duplicate column names")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path}: malformed record near line {reader.line_num}")
            sample_id = row["sample_id"]
            if not sample_id.strip() or sample_id in rows or not row["question"].strip():
                raise ValueError(f"{path}: blank question or blank/duplicate ID near line {reader.line_num}")
            rows[sample_id] = row
    if len(rows) != QUESTION_COUNT:
        raise ValueError(f"{path}: expected {QUESTION_COUNT} unique questions, found {len(rows)}")
    return rows


def match_questions(reference, rows, path):
    if reference.keys() != rows.keys():
        missing = sorted(reference.keys() - rows.keys())
        extra = sorted(rows.keys() - reference.keys())
        raise ValueError(f"{path}: question IDs differ (missing {missing[:5]}, extra {extra[:5]})")
    for sample_id, row in rows.items():
        if row["question"] != reference[sample_id]["question"]:
            raise ValueError(f"{path}: question text differs for {sample_id}")


def score(row, column, path, upper=1):
    try:
        value = float(row[column])
    except ValueError:
        value = float("nan")
    if not 0 <= value <= upper:
        raise ValueError(f"{path}: {row['sample_id']} has a missing or invalid {column}: {row[column]!r}")
    return value


def mean_scores(records):
    means = {label: fmean(values) for label, values in zip(COMPONENTS, zip(*records.values()))}
    means[COMBINED] = fmean(means.values())
    return means


def rag_scores(rows, rag_path, trace_path):
    pairs = {
        "short_f1": "rag_short_token_f1",
        "long_f1": "rag_long_token_f1",
        "judge_score": "llm_judge_score_0_to_5",
    }
    trace = read_rows(trace_path, {
        *METRICS.values(), *pairs.values(), "protocol", "status", "judge_parse_ok",
        "rag_short_answer", "rag_long_answer",
    })
    match_questions(rows, trace, trace_path)
    records = {}
    for sample_id, row in rows.items():
        original = trace[sample_id]
        if "bm25" not in original["protocol"].casefold() or original["status"] != "ok":
            raise ValueError(f"{trace_path}: {sample_id} is not a successful BM25 result")
        if row["judge_valid"] != "True" or original["judge_parse_ok"] != "True":
            raise ValueError(f"{rag_path}: invalid judge for {sample_id}")
        for length in ("short", "long"):
            if row[f"generated_{length}_answer"] != original[f"rag_{length}_answer"]:
                raise ValueError(f"{trace_path}: generated {length} answer differs for {sample_id}")
        matched = {}
        for column, trace_column in pairs.items():
            upper = 5 if column == "judge_score" else 1
            value = score(row, column, rag_path, upper)
            if not isclose(value, score(original, trace_column, trace_path, upper), rel_tol=1e-12):
                raise ValueError(f"{trace_path}: {trace_column} differs for {sample_id}")
            matched[trace_column] = value
        records[sample_id] = [
            matched[column] if column in matched else score(original, column, trace_path)
            for column in METRICS.values()
        ] + [matched["llm_judge_score_0_to_5"] / 5]
    return records


def final_scores(rows, path):
    records = {}
    for sample_id, row in rows.items():
        if row.get("status", "ok") != "ok":
            raise ValueError(f"{path}: unsuccessful result for {sample_id}")
        judge = score(row, "final_judge_normalized", path)
        raw_judge = score(row, "final_judge_raw", path, upper=5)
        if not isclose(judge, raw_judge / 5, rel_tol=1e-12):
            raise ValueError(f"{path}: normalized judge differs from raw score / 5 for {sample_id}")
        records[sample_id] = [score(row, f"final_{column}", path) for column in METRICS.values()] + [judge]
    return records


def plot(summary, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(16, 6), layout="constrained")
    positions = range(len(LABELS))
    width = 0.145
    ax.axvspan(6.57, 7.43, color="#eef2f6", zorder=0)
    for index, (model, (_, color)) in enumerate(MODELS.items()):
        offset = (index - (len(MODELS) - 1) / 2) * width
        values = [summary[model][label] for label in LABELS]
        bars = ax.bar([x + offset for x in positions], values, width=width, color=color, label=model)
        ax.bar_label(bars, labels=[""] * (len(values) - 1) + [f"{values[-1]:.3f}"],
                     padding=4 + 16 * (index % 2), fontsize=8)
    ax.set_xticks(list(positions), LABELS, rotation=25, ha="right")
    ax.set(ylim=(0, 1), ylabel="Mean score (0–1)",
           title=f"Natural Questions | Final BM25 mean scores ({QUESTION_COUNT} questions)")
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=5, loc="upper right", frameon=False)
    fig.supxlabel("Each of the seven metrics contributes 1/7 to the combined score. "
                  "ROUGE-1 is recall.", fontsize=10)
    fig.savefig(path, dpi=190)
    plt.close(fig)


def plot_baseline_gains(summary, path):
    import matplotlib.pyplot as plt
    import numpy as np

    models = [model for model in MODELS if model != "RAG"]
    gains = np.array([[100 * (summary[model][label] - summary["RAG"][label])
                       for label in LABELS] for model in models])
    limit = max(np.abs(gains).max(), 1)
    fig, ax = plt.subplots(figsize=(12, 4.2), layout="constrained")
    image = ax.imshow(gains, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    for (row, column), gain in np.ndenumerate(gains):
        ax.text(column, row, f"{gain:+.2f}", ha="center", va="center",
                color="white" if abs(gain) > 0.65 * limit else "#172434")
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=25, ha="right")
    ax.set_yticks(range(len(models)), models)
    ax.axvline(len(COMPONENTS) - 0.5, color="white", linewidth=2)
    ax.set_title(f"Metric gains over RAG | {QUESTION_COUNT} matched BM25 questions")
    fig.colorbar(image, ax=ax, label="Difference from RAG (percentage points)")
    fig.savefig(path, dpi=190)
    plt.close(fig)


def plot_answer_tradeoff(summary, path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    offsets = {"RAG": (9, -1), "GA": (9, 9), "ES": (-10, -13),
               "RLM": (-10, -11), "ARLM": (9, 4)}
    for model, (_, color) in MODELS.items():
        short = fmean(summary[model][label] for label in METRICS if label.startswith("Short"))
        long = fmean(summary[model][label] for label in METRICS if label.startswith("Long"))
        ax.scatter(short, long, s=105, color=color, edgecolor="white", zorder=3)
        offset = offsets[model]
        ax.annotate(model, (short, long), xytext=offset, textcoords="offset points",
                    ha="left" if offset[0] > 0 else "right", va="center")
    ax.set(xlabel="Short-answer mean", ylabel="Long-answer mean",
           title=f"Short- and long-answer performance | {QUESTION_COUNT} matched BM25 questions")
    ax.margins(x=0.20, y=0.24)
    ax.set_axisbelow(True)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("Each axis averages F1, BLEU-4 and ROUGE-1 recall.", fontsize=10)
    fig.savefig(path, dpi=190)
    plt.close(fig)


def plot_combined_intervals(summary, records, path):
    import matplotlib.pyplot as plt
    import numpy as np

    ranking = sorted(summary, key=lambda model: summary[model][COMBINED], reverse=True)
    leader = ranking[0]
    models = ranking[1:]
    ids = list(records[leader])
    combined = np.array([[fmean(records[model][sample_id]) for model in models + [leader]]
                         for sample_id in ids])
    differences = 100 * (combined[:, :-1] - combined[:, -1:])
    rng = np.random.default_rng(42)
    boot = np.concatenate([
        differences[rng.integers(len(ids), size=(1000, len(ids)))].mean(axis=1)
        for _ in range(10)
    ])
    lower, upper = np.quantile(boot, [0.025, 0.975], axis=0)
    means = differences.mean(axis=0)

    fig, ax = plt.subplots(figsize=(9, 4.4), layout="constrained")
    ax.axvline(0, color="#657284", linestyle="--", linewidth=1)
    for index, model in enumerate(models):
        color = MODELS[model][1]
        ax.hlines(index, lower[index], upper[index], color=color, linewidth=2)
        ax.scatter(means[index], index, color=color, s=55, zorder=3)
    ax.set_yticks(range(len(models)), models)
    ax.invert_yaxis()
    ax.set(xlabel=f"Combined score difference from {leader} (percentage points)",
           title=f"Combined score gaps | {QUESTION_COUNT} matched BM25 questions")
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("Dots show observed gaps. Lines show 95% paired bootstrap intervals (10,000 resamples).",
                  fontsize=10)
    fig.savefig(path, dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT, help="Folder with the five model CSVs")
    parser.add_argument("--rag-trace", type=Path, help="Full RAG trace CSV (default: sibling RAG run)")
    parser.add_argument("--out-dir", type=Path, help="Output folder (default: comparison_plots in the input folder)")
    args = parser.parse_args()
    input_dir = args.input_dir.resolve()
    trace_path = args.rag_trace or input_dir.parent / RAG_TRACE
    out_dir = args.out_dir or input_dir / "comparison_plots"
    csv.field_size_limit(100_000_000)

    try:
        rag_path = input_dir / MODELS["RAG"][0]
        rag = read_rows(rag_path, {
            "generated_short_answer", "generated_long_answer", "short_f1", "long_f1",
            "judge_score", "judge_valid",
        })
        records = {"RAG": rag_scores(rag, rag_path, trace_path)}
        columns = {f"final_{column}" for column in METRICS.values()}
        columns.update(("final_judge_raw", "final_judge_normalized"))
        for model in list(MODELS)[1:]:
            path = input_dir / MODELS[model][0]
            rows = read_rows(path, columns)
            match_questions(rag, rows, path)
            records[model] = final_scores(rows, path)
        summary = {model: mean_scores(scores) for model, scores in records.items()}

        out_dir.mkdir(parents=True, exist_ok=True)
        png_path = out_dir / "bm25_equal_weight_mean_scores.png"
        csv_path = out_dir / "bm25_equal_weight_summary.csv"
        plot(summary, png_path)
        extra_plots = (
            out_dir / "bm25_metric_gains_vs_rag.png",
            out_dir / "bm25_short_long_tradeoff.png",
            out_dir / "bm25_combined_score_intervals.png",
        )
        plot_baseline_gains(summary, extra_plots[0])
        plot_answer_tradeoff(summary, extra_plots[1])
        plot_combined_intervals(summary, records, extra_plots[2])
        with csv_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["Model", "Questions scored", *LABELS])
            for model, means in summary.items():
                writer.writerow([model, QUESTION_COUNT, *(means[label] for label in LABELS)])
    except (OSError, ValueError, csv.Error, ImportError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    print(f"Verified {QUESTION_COUNT} matched questions and judges for each model.")
    print(f"RAG BLEU-4 and ROUGE-1 source: {trace_path}")
    print(f"PNG: {png_path}\nCSV: {csv_path}")
    for path in extra_plots:
        print(f"PNG: {path}")


if __name__ == "__main__":
    main()
