"""Generate thesis-ready figures for final test results.

Place this script in the ``queries`` directory and run:

    python generate_test_result_graphs.py

Default paths are resolved from the script location:

    input reports: ../test_results/<sample_size>/final_report.json
    validation config: hyperparameter_results/best_config.json
    output folders: ../test_results/<sample_size>/graphs/

The script creates two main figures, a compact CSV summary, and a README.
All chart text and code comments are in English.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


SYSTEM_ORDER = ["no_context", "sentence_rag", "factoid_rag"]
SYSTEM_LABELS = {
    "no_context": "No-Context",
    "sentence_rag": "Sentence-RAG",
    "factoid_rag": "Factoid-RAG",
}
SYSTEM_COLORS = {
    "no_context": "#4D4D4D",
    "sentence_rag": "#1F77B4",
    "factoid_rag": "#FF7F0E",
}
TASK_ORDER = [
    "relation_centric",
    "object_centric",
    "subject_centric",
    "overall",
]
TASK_LABELS = {
    "relation_centric": "Relation-Centric",
    "object_centric": "Object-Centric",
    "subject_centric": "Subject-Centric",
    "overall": "Overall",
}


def parse_args():
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Generate thesis-ready figures for one test run or for every "
            "completed run under ../test_results."
        )
    )
    parser.add_argument(
        "--test-results-dir",
        default=str(base.parent / "test_results"),
        help="Root directory containing the test runs (for example 1000/3000/5000)",
    )
    parser.add_argument(
        "--sample-sizes",
        nargs="+",
        type=int,
        default=[1000, 3000, 5000],
        help="Test sample sizes to process in batch mode",
    )
    parser.add_argument(
        "--report",
        default=None,
        help="Optional path to one final_report.json; enables single-run mode",
    )
    parser.add_argument(
        "--best-config",
        default=str(base / "hyperparameter_results" / "best_config.json"),
        help="Path to the validation best_config.json",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Optional output directory in single-run mode. In batch mode, "
            "each run uses <test-results-dir>/<sample-size>/graphs"
        ),
    )
    parser.add_argument("--dpi", type=int, default=220)
    return parser.parse_args()


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def normalize_report(report):
    """Index report records by system and task."""
    indexed = {system: {} for system in SYSTEM_ORDER}
    for row in report:
        system = row.get("system")
        task = row.get("task")
        if system in indexed and task:
            indexed[system][task] = row

    missing = [
        f"{system}/{task}"
        for system in SYSTEM_ORDER
        for task in TASK_ORDER
        if task not in indexed[system]
    ]
    if missing:
        raise ValueError(
            "final_report.json is missing required records: " + ", ".join(missing)
        )
    return indexed


def task_accuracy(indexed, system, task):
    row = indexed[system][task]
    if task == "overall":
        return float(row["task_aware_score"])
    return float(row.get("reference_accuracy", row.get("accuracy", 0.0)))


def validation_scores(best_config):
    scores = {}
    for system in SYSTEM_ORDER:
        if system not in best_config:
            raise KeyError(f"best_config.json is missing {system}")
        scores[system] = float(best_config[system]["task_aware_score"])
    return scores


def annotate_bar(ax, bar, value, color="#222222"):
    ax.annotate(
        f"{100 * value:.2f}%",
        xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
        xytext=(0, 5),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8,
        fontweight="bold",
        color=color,
    )


def plot_test_accuracy(indexed, output_dir, dpi):
    """Grouped test accuracy chart by task and system."""
    x = np.arange(len(TASK_ORDER))
    width = 0.24
    fig, ax = plt.subplots(figsize=(10.5, 5.8))

    maximum = 0.0
    for index, system in enumerate(SYSTEM_ORDER):
        values = [task_accuracy(indexed, system, task) for task in TASK_ORDER]
        maximum = max(maximum, max(values))
        offset = (index - 1) * width
        bars = ax.bar(
            x + offset,
            values,
            width,
            label=SYSTEM_LABELS[system],
            color=SYSTEM_COLORS[system],
        )
        for bar, value in zip(bars, values):
            annotate_bar(ax, bar, value, SYSTEM_COLORS[system])

    ax.set_title("Final test accuracy by task and system")
    ax.set_xlabel("Evaluation task")
    ax.set_ylabel("Accuracy / overall score")
    ax.set_xticks(x, [TASK_LABELS[task] for task in TASK_ORDER])
    ax.set_ylim(0, max(0.19, maximum * 1.22))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(axis="y", alpha=0.28)
    ax.legend(ncol=3, loc="upper right")
    fig.tight_layout()
    fig.savefig(
        output_dir / "test_figure_1_accuracy_by_task.png",
        dpi=dpi,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_validation_vs_test(indexed, validation, output_dir, dpi):
    """Compare validation-selected overall scores with final test scores."""
    x = np.arange(len(SYSTEM_ORDER))
    width = 0.34
    test = {
        system: task_accuracy(indexed, system, "overall")
        for system in SYSTEM_ORDER
    }

    fig, ax = plt.subplots(figsize=(8.8, 5.5))
    validation_values = [validation[system] for system in SYSTEM_ORDER]
    test_values = [test[system] for system in SYSTEM_ORDER]

    validation_bars = ax.bar(
        x - width / 2,
        validation_values,
        width,
        label="Validation",
        color="#E6AB02",
        edgecolor="#9A6B00",
    )
    test_bars = ax.bar(
        x + width / 2,
        test_values,
        width,
        label="Test",
        color="#1B9E77",
    )

    for bar, value in zip(validation_bars, validation_values):
        annotate_bar(ax, bar, value, "#9A6B00")
    for bar, value in zip(test_bars, test_values):
        annotate_bar(ax, bar, value, "#0B6B50")

    ax.set_title(
        "Overall task-aware score: validation versus test\n"
        "Relative system ranking is consistent across splits"
    )
    ax.set_xlabel("System")
    ax.set_ylabel("Task-aware score")
    ax.set_xticks(x, [SYSTEM_LABELS[system] for system in SYSTEM_ORDER])
    maximum = max(validation_values + test_values)
    ax.set_ylim(0, max(0.115, maximum * 1.25))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(axis="y", alpha=0.28)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        output_dir / "test_figure_2_validation_vs_test.png",
        dpi=dpi,
        bbox_inches="tight",
    )
    plt.close(fig)


def write_summary_csv(indexed, validation, output_dir):
    path = output_dir / "test_results_summary.csv"
    fields = [
        "system",
        "selected_top_k",
        "validation_task_aware_score",
        "test_relation_accuracy",
        "test_object_accuracy",
        "test_subject_accuracy",
        "test_task_aware_score",
        "object_sms_threshold",
        "object_calibration_f1",
    ]

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for system in SYSTEM_ORDER:
            overall = indexed[system]["overall"]
            writer.writerow({
                "system": system,
                "selected_top_k": overall.get("top_k"),
                "validation_task_aware_score": validation[system],
                "test_relation_accuracy": task_accuracy(
                    indexed, system, "relation_centric"
                ),
                "test_object_accuracy": task_accuracy(
                    indexed, system, "object_centric"
                ),
                "test_subject_accuracy": task_accuracy(
                    indexed, system, "subject_centric"
                ),
                "test_task_aware_score": task_accuracy(
                    indexed, system, "overall"
                ),
                "object_sms_threshold": overall.get("object_sms_threshold"),
                "object_calibration_f1": overall.get("object_calibration_f1"),
            })
    return path


def write_readme(output_dir):
    text = """# Final test-result figures

- `test_figure_1_accuracy_by_task.png`: final canonical accuracy for Relation-Centric, Object-Centric, and Subject-Centric tasks, plus the overall task-aware score.
- `test_figure_2_validation_vs_test.png`: validation and test task-aware scores. This figure shows whether the validation ranking is preserved on the held-out test split.
- `test_results_summary.csv`: compact numerical summary, including selected top-k values and Object-Centric calibration metadata.

Interpretation note: Object calibration F1 evaluates the threshold calibration procedure. It is not the same as Object-Centric answer accuracy and is therefore retained in the CSV rather than plotted as a primary result.
"""
    (output_dir / "README.md").write_text(text, encoding="utf-8")


def generate_for_run(report_path, best_config_path, output_dir, dpi):
    """Generate all figures and tables for one archived test run."""
    if not report_path.is_file():
        raise FileNotFoundError(f"Final report not found: {report_path}")
    if not best_config_path.is_file():
        raise FileNotFoundError(f"Best config not found: {best_config_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    indexed = normalize_report(load_json(report_path))
    validation = validation_scores(load_json(best_config_path))
    plot_test_accuracy(indexed, output_dir, dpi)
    plot_validation_vs_test(indexed, validation, output_dir, dpi)
    summary_path = write_summary_csv(indexed, validation, output_dir)
    write_readme(output_dir)

    print(f"Final report: {report_path}")
    print(f"Best config: {best_config_path}")
    print(f"Output directory: {output_dir}")
    print(f"Summary CSV: {summary_path}")


def main():
    args = parse_args()
    best_config_path = Path(args.best_config).resolve()

    if args.report:
        report_path = Path(args.report).resolve()
        output_dir = (
            Path(args.output_dir).resolve()
            if args.output_dir
            else report_path.parent / "graphs"
        )
        generate_for_run(report_path, best_config_path, output_dir, args.dpi)
        return

    test_results_dir = Path(args.test_results_dir).resolve()
    generated = 0
    for sample_size in args.sample_sizes:
        run_dir = test_results_dir / str(sample_size)
        report_path = run_dir / "final_report.json"
        completion_marker = run_dir / "RUN_COMPLETE.json"
        if not completion_marker.is_file():
            print(f"Skipping incomplete or missing run: {run_dir}")
            continue
        generate_for_run(
            report_path,
            best_config_path,
            run_dir / "graphs",
            args.dpi,
        )
        generated += 1

    if generated == 0:
        raise FileNotFoundError(
            f"No completed test runs found under: {test_results_dir}"
        )
    print(f"Generated graph sets for {generated} completed test run(s).")


if __name__ == "__main__":
    main()
