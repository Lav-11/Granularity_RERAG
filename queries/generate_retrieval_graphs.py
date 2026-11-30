"""Generate thesis-ready retrieval figures from retrieval_analysis.json.

Place this file in the queries directory and run:
    python generate_retrieval_graphs.py

Default inputs and outputs:
    input:  queries/hyperparameter_results/retrieval_analysis.json
    output: queries/retrieval_graphs/

The default output is intentionally compact: three combined thesis figures and
one summary CSV. Use --include-details to also generate the complete eight-
pattern charts for audit and appendix use.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

SYSTEM_LABELS = {
    "sentence_rag": "Sentence-RAG",
    "factoid_rag": "Factoid-RAG",
}
SYSTEM_COLORS = {
    "sentence_rag": "#1f77b4",
    "factoid_rag": "#ff7f0e",
}
TASK_LABELS = {
    "relation_centric": "Relation-Centric",
    "object_centric": "Object-Centric",
    "subject_centric": "Subject-Centric",
}
PATTERN_ORDER = ["SRO", "SR_", "S_O", "_RO", "S__", "_R_", "__O", "___"]
PATTERN_LABELS = {
    "SRO": "Gold triple (SRO)",
    "SR_": "Wrong object (SR_)",
    "S_O": "Wrong relation (S_O)",
    "_RO": "Wrong subject (_RO)",
    "S__": "Subject only (S__)",
    "_R_": "Relation only (_R_)",
    "__O": "Object only (__O)",
    "___": "No component match (___)",
}
PATTERN_COLORS = {
    "SRO": "#2ca02c", "SR_": "#d62728", "S_O": "#ff7f0e",
    "_RO": "#9467bd", "S__": "#8c564b", "_R_": "#1f77b4",
    "__O": "#17becf", "___": "#7f7f7f",
}
WRONG_TARGET_PATTERN = {
    "object_centric": "SR_",
    "relation_centric": "S_O",
    "subject_centric": "_RO",
}
AGGREGATED_ORDER = ["gold", "wrong_target", "partial", "no_match"]
AGGREGATED_LABELS = {
    "gold": "Complete gold evidence",
    "wrong_target": "Wrong-target evidence",
    "partial": "Other partial match",
    "no_match": "No component match",
}
AGGREGATED_COLORS = {
    "gold": "#2E8B57",
    "wrong_target": "#D62728",
    "partial": "#4C78A8",
    "no_match": "#8C8C8C",
}


def parse_args():
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default=str(base / "hyperparameter_results" / "retrieval_analysis.json"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(base / "retrieval_graphs"),
    )
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument(
        "--include-details",
        action="store_true",
        help="Also create complete eight-pattern appendix figures.",
    )
    parser.add_argument(
        "--include-diagnostic",
        action="store_true",
        help="Also create the known-input pair diagnostic figure.",
    )
    return parser.parse_args()


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def available_k(system_data):
    return sorted(
        (int(key.split("_", 1)[1]), key)
        for key in system_data
        if key.startswith("k_")
    )


def format_percent_axis(ax, maximum=1.0):
    ax.set_ylim(0, maximum)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(axis="y", alpha=0.28)


def save_figure(fig, path, dpi):
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def get_no_context_score(input_path):
    path = input_path.parent / "best_config.json"
    if not path.is_file():
        return None
    try:
        return float(load_json(path)["no_context"]["task_aware_score"])
    except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError):
        return None


def aggregate_patterns(task, rates):
    gold = float(rates.get("SRO", 0.0))
    wrong = float(rates.get(WRONG_TARGET_PATTERN[task], 0.0))
    no_match = float(rates.get("___", 0.0))
    return {
        "gold": gold,
        "wrong_target": wrong,
        "partial": max(0.0, 1.0 - gold - wrong - no_match),
        "no_match": no_match,
    }


def known_input_outcomes(task, rates):
    correct = float(rates.get("SRO", 0.0))
    wrong = float(rates.get(WRONG_TARGET_PATTERN[task], 0.0))
    return {
        "correct": correct,
        "wrong": wrong,
        "not_found": max(0.0, 1.0 - correct - wrong),
    }


def annotate_series(ax, xs, ys, color, y_offset_points, x_offset_points=0):
    """Use line-matched colors and two-dimensional offsets to avoid overlap."""
    for x, y in zip(xs, ys):
        ax.annotate(
            f"{100 * y:.2f}%",
            (x, y),
            xytext=(x_offset_points, y_offset_points),
            textcoords="offset points",
            ha="center",
            va="bottom" if y_offset_points >= 0 else "top",
            fontsize=8,
            fontweight="bold",
            color=color,
            bbox={
                "boxstyle": "round,pad=0.14",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.82,
            },
        )


def annotate_paired_series(ax, xs, first_values, second_values, first_color, second_color):
    """Place the higher value above and the lower value below at every k.

    This prevents collisions when the two series cross or become very close.
    """
    minimum_gap = 0.0035
    for x, first, second in zip(xs, first_values, second_values):
        close = abs(first - second) < minimum_gap

        if first > second:
            first_offset = (0, 14 if not close else 20)
            second_offset = (0, -16 if not close else -22)
        elif second > first:
            first_offset = (0, -16 if not close else -22)
            second_offset = (0, 14 if not close else 20)
        else:
            first_offset = (-14, 16)
            second_offset = (14, -18)

        for value, color, (x_offset, y_offset) in (
            (first, first_color, first_offset),
            (second, second_color, second_offset),
        ):
            ax.annotate(
                f"{100 * value:.2f}%",
                (x, value),
                xytext=(x_offset, y_offset),
                textcoords="offset points",
                ha="center",
                va="bottom" if y_offset >= 0 else "top",
                fontsize=8,
                fontweight="bold",
                color=color,
                bbox={
                    "boxstyle": "round,pad=0.18",
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.94,
                },
                zorder=10,
            )


def plot_stacked(ax, x, rows, order, labels, colors, annotate=False):
    bottom = np.zeros(len(x))
    for category in order:
        values = np.array([row[category] for row in rows])
        ax.bar(x, values, bottom=bottom, color=colors[category], label=labels[category])
        if annotate and category in {"wrong_target", "no_match"}:
            for index, value in enumerate(values):
                if value >= 0.01:
                    ax.text(
                        index,
                        bottom[index] + value / 2,
                        f"{100 * value:.1f}%",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white",
                        fontweight="bold",
                    )
        bottom += values


def figure_1a_task_aware_score(analysis, input_path, output_dir, dpi):
    """Plot validation task-aware score by configured k."""
    fig, ax = plt.subplots(figsize=(8.8, 5.5))
    series = {}
    ks = None

    for system in ("sentence_rag", "factoid_rag"):
        system_data = analysis.get("systems", {}).get(system, {})
        pairs = available_k(system_data)
        current_ks = [k for k, _ in pairs]
        values = [
            float(system_data[key]["answer_performance"].get("task_aware_score", 0.0))
            for _, key in pairs
        ]
        if ks is None:
            ks = current_ks
        series[system] = values
        ax.plot(
            current_ks,
            values,
            marker="o",
            linewidth=2.2,
            color=SYSTEM_COLORS[system],
            label=SYSTEM_LABELS[system],
            zorder=4,
        )

    annotate_paired_series(
        ax,
        ks,
        series["sentence_rag"],
        series["factoid_rag"],
        SYSTEM_COLORS["sentence_rag"],
        SYSTEM_COLORS["factoid_rag"],
    )

    all_scores = series["sentence_rag"] + series["factoid_rag"]
    no_context = get_no_context_score(input_path)
    if no_context is not None:
        all_scores.append(no_context)
        ax.axhline(
            no_context,
            color="#444444",
            linestyle="--",
            linewidth=2,
            label=f"No-Context ({100 * no_context:.2f}%)",
            zorder=2,
        )
        ax.annotate(
            f"No-Context: {100 * no_context:.2f}%",
            xy=(5, no_context),
            xytext=(-4, 5),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color="#444444",
            bbox={
                "boxstyle": "round,pad=0.16",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.90,
            },
        )

    ax.set_title("Validation task-aware score by configured k")
    ax.set_xlabel("k")
    ax.set_ylabel("Task-aware score")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xlim(0.72, 5.28)
    format_percent_axis(ax, max(0.085, max(all_scores, default=0.08) * 1.15))
    ax.legend(fontsize=9, loc="lower left")
    fig.tight_layout()
    save_figure(fig, output_dir / "thesis_figure_1a_task_aware_score.png", dpi)


def figure_1b_object_wrong_target(analysis, output_dir, dpi):
    """Plot Object-Centric wrong-target exposure by configured k."""
    fig, ax = plt.subplots(figsize=(8.8, 5.5))
    maximum = 0.0
    label_offsets = {
        "sentence_rag": {"x": -9, "y": 10},
        "factoid_rag": {"x": 9, "y": -15},
    }

    for system, system_data in analysis.get("systems", {}).items():
        pairs = available_k(system_data)
        ks = [k for k, _ in pairs]
        values = [
            float(system_data[key]["tasks"]["object_centric"].get("wrong_target_query_rate", 0.0))
            for _, key in pairs
        ]
        maximum = max(maximum, max(values, default=0.0))
        color = SYSTEM_COLORS.get(system)
        ax.plot(
            ks, values, marker="o", linewidth=2.2,
            color=color, label=SYSTEM_LABELS.get(system, system),
        )
        offset = label_offsets.get(system, {"x": 0, "y": 8})
        annotate_series(
            ax,
            ks,
            values,
            color,
            offset["y"],
            offset["x"],
        )

    ax.set_title(
        "Object-Centric wrong-target exposure by configured k\n"
        "Gold-triple recall is 0% for both systems at every k"
    )
    ax.set_xlabel("k")
    ax.set_ylabel("Queries with at least one wrong-target retrieval")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xlim(0.72, 5.28)
    format_percent_axis(ax, max(0.12, maximum * 1.35))
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    save_figure(fig, output_dir / "thesis_figure_1b_object_wrong_target.png", dpi)


def figure_2_object_evidence_by_rank(analysis, output_dir, dpi):
    """Place Sentence-RAG and Factoid-RAG Object-Centric evidence side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.7), sharey=True)
    for ax, system in zip(axes, ["sentence_rag", "factoid_rag"]):
        system_data = analysis["systems"][system]
        largest_k, key = available_k(system_data)[-1]
        by_rank = system_data[key]["tasks"]["object_centric"]["by_rank"]
        ranks = sorted((int(name.split("_", 1)[1]), name) for name in by_rank)
        rows = [
            aggregate_patterns("object_centric", by_rank[name].get("pattern_rates", {}))
            for _, name in ranks
        ]
        x = np.arange(len(ranks))
        plot_stacked(
            ax, x, rows, AGGREGATED_ORDER,
            AGGREGATED_LABELS, AGGREGATED_COLORS, annotate=True,
        )
        ax.set_title(f"{SYSTEM_LABELS[system]} · k={largest_k} run")
        ax.set_xlabel("Retrieval rank")
        ax.set_xticks(x, [str(rank) for rank, _ in ranks])
        format_percent_axis(ax, 1.0)
    axes[0].set_ylabel("Retrieval rate")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle(
        "Object-Centric retrieval evidence by rank\n"
        "Complete gold evidence is 0% at every rank",
        fontsize=15,
    )
    fig.tight_layout(rect=(0, 0.10, 1, 0.90))
    save_figure(fig, output_dir / "thesis_figure_2_object_evidence_by_rank.png", dpi)


def figure_3_known_inputs_by_rank(analysis, output_dir, dpi):
    """Directly show whether the known query pair was retrieved at each rank."""
    colors = {"correct": "#2E8B57", "wrong": "#D62728", "not_found": "#8C8C8C"}
    labels = {
        "correct": "Known inputs + correct target",
        "wrong": "Known inputs + wrong target",
        "not_found": "Known input pair not retrieved",
    }
    order = ["correct", "wrong", "not_found"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.7), sharey=True)
    for ax, system in zip(axes, ["sentence_rag", "factoid_rag"]):
        system_data = analysis["systems"][system]
        largest_k, key = available_k(system_data)[-1]
        by_rank = system_data[key]["tasks"]["object_centric"]["by_rank"]
        ranks = sorted((int(name.split("_", 1)[1]), name) for name in by_rank)
        rows = [
            known_input_outcomes("object_centric", by_rank[name].get("pattern_rates", {}))
            for _, name in ranks
        ]
        x = np.arange(len(ranks))
        bottom = np.zeros(len(ranks))
        for category in order:
            values = np.array([row[category] for row in rows])
            ax.bar(x, values, bottom=bottom, color=colors[category], label=labels[category])
            if category == "wrong":
                for index, value in enumerate(values):
                    if value >= 0.005:
                        ax.text(
                            index, bottom[index] + value / 2,
                            f"{100 * value:.1f}%", ha="center", va="center",
                            fontsize=8, color="white", fontweight="bold",
                        )
            bottom += values
        ax.set_title(f"{SYSTEM_LABELS[system]} · k={largest_k} run")
        ax.set_xlabel("Retrieval rank")
        ax.set_xticks(x, [str(rank) for rank, _ in ranks])
        format_percent_axis(ax, 1.0)
    axes[0].set_ylabel("Retrieval rate")
    handles, legend_labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Object-Centric known-input pair retrieval outcome", fontsize=15)
    fig.tight_layout(rect=(0, 0.10, 1, 0.94))
    save_figure(fig, output_dir / "thesis_figure_3_known_inputs_by_rank.png", dpi)


def write_summary_csv(analysis, output_dir):
    path = output_dir / "retrieval_summary_by_k.csv"
    fields = [
        "system", "task", "k", "task_aware_score", "gold_recall_at_k",
        "wrong_target_query_rate", "queries_without_gold_rate",
        "any_component_match_rate", "known_input_pair_rate",
        "known_inputs_correct_target_rate", "known_inputs_wrong_target_rate",
    ]
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for system, system_data in analysis.get("systems", {}).items():
            for k, key in available_k(system_data):
                run = system_data[key]
                score = float(run["answer_performance"].get("task_aware_score", 0.0))
                for task, task_data in run.get("tasks", {}).items():
                    rates = task_data.get("pattern_rates", {})
                    known = known_input_outcomes(task, rates)
                    writer.writerow({
                        "system": system,
                        "task": task,
                        "k": k,
                        "task_aware_score": score,
                        "gold_recall_at_k": task_data.get("gold_recall_at_k", 0.0),
                        "wrong_target_query_rate": task_data.get("wrong_target_query_rate", 0.0),
                        "queries_without_gold_rate": task_data.get("only_noise_query_rate", 0.0),
                        "any_component_match_rate": 1.0 - float(rates.get("___", 0.0)),
                        "known_input_pair_rate": known["correct"] + known["wrong"],
                        "known_inputs_correct_target_rate": known["correct"],
                        "known_inputs_wrong_target_rate": known["wrong"],
                    })
    return path


def generate_detail_figures(analysis, output_dir, dpi):
    detail_dir = output_dir / "appendix_details"
    detail_dir.mkdir(parents=True, exist_ok=True)
    for system, system_data in analysis.get("systems", {}).items():
        largest_k, key = available_k(system_data)[-1]
        for task in TASK_LABELS:
            by_rank = system_data[key]["tasks"][task].get("by_rank", {})
            ranks = sorted((int(name.split("_", 1)[1]), name) for name in by_rank)
            if not ranks:
                continue
            x = np.arange(len(ranks))
            bottom = np.zeros(len(ranks))
            fig, ax = plt.subplots(figsize=(10.5, 6))
            for pattern in PATTERN_ORDER:
                values = np.array([
                    by_rank[name].get("pattern_rates", {}).get(pattern, 0.0)
                    for _, name in ranks
                ])
                ax.bar(
                    x, values, bottom=bottom,
                    color=PATTERN_COLORS[pattern], label=PATTERN_LABELS[pattern],
                )
                bottom += values
            ax.set_title(
                f"Full retrieval pattern distribution by rank\n"
                f"{SYSTEM_LABELS[system]} · {TASK_LABELS[task]} · k={largest_k} run"
            )
            ax.set_xlabel("Retrieval rank")
            ax.set_ylabel("Retrieval rate")
            ax.set_xticks(x, [str(rank) for rank, _ in ranks])
            format_percent_axis(ax, 1.0)
            ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
            fig.tight_layout()
            save_figure(fig, detail_dir / f"full_by_rank_{system}_{task}.png", dpi)


def write_readme(output_dir):
    text = """# Thesis-ready retrieval figures

## Main figures

- `thesis_figure_1a_task_aware_score.png`: validation task-aware score by configured k, including the No-Context baseline when `best_config.json` is available.
- `thesis_figure_1b_object_wrong_target.png`: Object-Centric wrong-target exposure, with the 0% gold-triple recall stated explicitly.
- `thesis_figure_2_object_evidence_by_rank.png`: Sentence-RAG and Factoid-RAG aggregated evidence distributions by rank.
- `retrieval_summary_by_k.csv`: compact numerical summary.

## Optional diagnostic figure

Run with `--include-diagnostic` to generate:

- `thesis_figure_3_known_inputs_by_rank.png`: whether the Object-Centric known input pair was retrieved with the correct target, a wrong target, or not retrieved together.

## Optional appendix figures

Run with `--include-details` to generate complete eight-pattern figures in `appendix_details/`.

Line-label colors match their corresponding series. Sentence-RAG labels are placed above points and Factoid-RAG labels below points to avoid overlap.
"""
    (output_dir / "README.md").write_text(text, encoding="utf-8")


def main():
    args = parse_args()
    input_path = Path(args.input).resolve()
    output_dir = Path(args.output_dir).resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Retrieval analysis not found: {input_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    analysis = load_json(input_path)
    figure_1a_task_aware_score(analysis, input_path, output_dir, args.dpi)
    figure_1b_object_wrong_target(analysis, output_dir, args.dpi)
    figure_2_object_evidence_by_rank(analysis, output_dir, args.dpi)
    if args.include_diagnostic:
        figure_3_known_inputs_by_rank(analysis, output_dir, args.dpi)
    summary_path = write_summary_csv(analysis, output_dir)
    if args.include_details:
        generate_detail_figures(analysis, output_dir, args.dpi)
    write_readme(output_dir)

    print(f"Input: {input_path}")
    print(f"Output directory: {output_dir}")
    print(f"Summary CSV: {summary_path}")
    if args.include_diagnostic:
        print("Generated the known-input diagnostic figure.")
    if args.include_details:
        print("Generated complete appendix figures in appendix_details/.")


if __name__ == "__main__":
    main()
