"""
launcher_pipeline.py

End-to-end orchestrator for the Granularity RerAG evaluation pipeline.
The fuzzy SMS threshold is calibrated only for Object-Centric predictions.
Canonical disease/synonym matches bypass the fuzzy threshold.
Relation-Centric and Subject-Centric correctness is evaluated canonically.
"""

import os
import sys
import re
import json
import shutil
import subprocess
import matplotlib.pyplot as plt


try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    SENTENCE_DIR = os.path.join(BASE_DIR, "sentence")
    FACTOID_DIR = os.path.join(BASE_DIR, "factoid")
    QUERIES_DIR = os.path.join(BASE_DIR, "queries")
    RESULTS_DIR = os.path.join(QUERIES_DIR, "results")
    HYPERPARAMETER_DIR = os.path.join(
        QUERIES_DIR,
        "hyperparameter_results",
    )
    BEST_CONFIG_PATH = os.path.join(
        HYPERPARAMETER_DIR,
        "best_config.json",
    )
    RETRIEVAL_ANALYSIS_PATH = os.path.join(
        HYPERPARAMETER_DIR,
        "retrieval_analysis.json",
    )

    if QUERIES_DIR not in sys.path:
        sys.path.insert(0, QUERIES_DIR)

    from utils_queries import (
        RELATION_SYNONYMS,
        normalize_gene,
        normalize_with_synonyms,
        umls_norm,
        _get_disease_synonyms,
        load_gene_dict,
        build_gene_reverse_map,
        canonicalize_gene,
    )

    HGNC_PATH = os.path.join(
        BASE_DIR,
        "genes",
        "hgnc_complete_set.txt",
    )

    if not os.path.exists(HGNC_PATH):
        raise FileNotFoundError(
            f"HGNC complete set not found: {HGNC_PATH}"
        )

    GENE_DICT = load_gene_dict(HGNC_PATH)
    GENE_REV_MAP = build_gene_reverse_map(GENE_DICT)

    # Validation queries used by hyperparameter search.
    HYPERPARAMETER_NUM_QUERIES = 1000

    # Independent test runs to execute with the validation-selected configuration.
    TEST_SAMPLE_SIZES = [1000, 3000, 5000]
    TEST_RUNS_DIR = os.path.join(BASE_DIR, "test_results")

    SYSTEMS = ["no_context", "sentence_rag", "factoid_rag"]
    TASKS = ["relation_centric", "object_centric", "subject_centric"]


    def run(cmd, cwd=None):
        print(f"\n>>> RUNNING: {' '.join(cmd)}")
        subprocess.run(cmd, cwd=cwd, shell=False, check=True)


    def file_exists(path):
        return os.path.isfile(path)


    def load_results_jsonl(path):
        data = []
        try:
            with open(path, "r", encoding="utf-8") as file:
                for line_number, line in enumerate(file, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data.append(json.loads(line))
                    except Exception as exc:
                        print(
                            f"WARNING: failed to parse line {line_number} "
                            f"in {path}: {exc}"
                        )
        except FileNotFoundError:
            print(f"WARNING: results file not found: {path}")
        return data


    def is_reference_correct(pred, gold, task):
        """Return threshold-independent canonical correctness."""
        pred = "" if pred is None else str(pred).strip()
        gold = "" if gold is None else str(gold).strip()

        if not pred or not gold or pred == "PARSE_ERROR":
            return False

        if task == "relation_centric":
            pred_canonical = normalize_with_synonyms(
                pred,
                RELATION_SYNONYMS,
            )
            gold_canonical = normalize_with_synonyms(
                gold,
                RELATION_SYNONYMS,
            )
            return (
                str(pred_canonical).strip().lower()
                == str(gold_canonical).strip().lower()
            )

        if task == "subject_centric":
            pred_canonical = canonicalize_gene(
                pred,
                gene_rev_map=GENE_REV_MAP,
            )
            gold_canonical = canonicalize_gene(
                gold,
                gene_rev_map=GENE_REV_MAP,
            )
            return (
                bool(pred_canonical)
                and pred_canonical == gold_canonical
            )

        if task == "object_centric":
            pred_norm = umls_norm(pred)
            valid_answers = {umls_norm(gold)}
            try:
                valid_answers.update(
                    umls_norm(synonym)
                    for synonym in _get_disease_synonyms(gold)
                )
            except Exception:
                pass
            valid_answers.discard("")
            return pred_norm in valid_answers

        return pred.lower() == gold.lower()


    def get_canonical_flag(item, reference_correct):
        """Read the canonical decision saved by the updated runners."""
        if "canonical_match" in item:
            return bool(item["canonical_match"])
        sms = item.get("sms", {})
        if "canonical_match" in sms:
            return bool(sms["canonical_match"])
        # Backward-compatible fallback for old JSONL files.
        return bool(reference_correct)


    def get_object_decision(item, reference_correct, jw, threshold):
        """Canonical match first, fuzzy threshold second."""
        canonical_match = get_canonical_flag(item, reference_correct)
        return canonical_match or jw >= threshold


    def compute_task_metrics(data, task, object_threshold):
        n = len(data)
        if n == 0:
            return {
                "num_examples": 0,
                "accuracy": 0.0,
                "reference_accuracy": 0.0,
                "em": 0.0,
                "mean_jw": 0.0,
            }

        exact_matches = []
        reference_labels = []
        canonical_flags = []
        jw_scores = []
        semantic_decisions = []

        for item in data:
            pred = item.get("pred", "")
            gold = item.get("gold", "")
            jw = float(
                item.get("sms", {}).get(
                    "jw",
                    item.get("sms", {}).get("score", 0.0),
                )
            )
            reference_correct = is_reference_correct(pred, gold, task)

            exact_matches.append(
                int(
                    str(pred).strip().lower()
                    == str(gold).strip().lower()
                )
            )
            reference_labels.append(reference_correct)
            canonical_flags.append(
                get_canonical_flag(item, reference_correct)
            )
            jw_scores.append(jw)

            if task == "object_centric":
                semantic_decisions.append(
                    get_object_decision(
                        item,
                        reference_correct,
                        jw,
                        object_threshold,
                    )
                )
            else:
                semantic_decisions.append(reference_correct)

        reference_accuracy = sum(reference_labels) / n
        common = {
            "num_examples": n,
            "em": sum(exact_matches) / n,
            "mean_jw": sum(jw_scores) / n,
            "reference_accuracy": reference_accuracy,
            "canonical_match_rate": sum(canonical_flags) / n,
            "semantic_accuracy": sum(semantic_decisions) / n,
        }

        if task != "object_centric":
            return {
                **common,
                "evaluation_rule": "canonical_match",
                "accuracy": reference_accuracy,
            }

        tp = fp = fn = tn = 0
        for reference_correct, predicted_correct in zip(
            reference_labels,
            semantic_decisions,
        ):
            if predicted_correct and reference_correct:
                tp += 1
            elif predicted_correct and not reference_correct:
                fp += 1
            elif not predicted_correct and reference_correct:
                fn += 1
            else:
                tn += 1

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

        fuzzy_accepts = sum(
            (not canonical) and jw >= object_threshold
            for canonical, jw in zip(canonical_flags, jw_scores)
        )

        return {
            **common,
            "evaluation_rule": "canonical_match_or_jw_threshold",
            "sms_threshold": object_threshold,
            "sms": sum(semantic_decisions) / n,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "accuracy": reference_accuracy,
            "calibration_accuracy": (tp + tn) / n,
            "fuzzy_acceptance_rate": fuzzy_accepts / n,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        }


    SENT_EMB = os.path.join(
        SENTENCE_DIR, "data", "embeddings_sentence", "sentence_embeddings.npy"
    )
    SENT_INDEX = os.path.join(
        SENTENCE_DIR, "data", "embeddings_sentence", "index.faiss"
    )
    SENT_META = os.path.join(
        SENTENCE_DIR, "data", "embeddings_sentence", "metadata.jsonl"
    )
    FACT_EMB = os.path.join(
        FACTOID_DIR, "data", "embeddings_factoid", "embeddings.npy"
    )
    FACT_INDEX = os.path.join(
        FACTOID_DIR, "data", "embeddings_factoid", "index.faiss"
    )
    FACT_META = os.path.join(
        FACTOID_DIR, "data", "embeddings_factoid", "metadata.jsonl"
    )

    print("\n=== STEP 1: Sentence extraction ===")
    if not file_exists(SENT_META):
        run([sys.executable, "extract_sentences.py"], cwd=SENTENCE_DIR)
    else:
        print("Sentence metadata already exists. Skipping.")

    print("\n=== STEP 2: Sentence embeddings ===")
    if not (file_exists(SENT_EMB) and file_exists(SENT_INDEX)):
        run([sys.executable, "build_sentence_embeddings.py"], cwd=SENTENCE_DIR)
    else:
        print("Sentence embeddings already exist. Skipping.")

    print("\n=== STEP 3: Factoid extraction ===")
    if not file_exists(FACT_META):
        run([sys.executable, "extract_factoids.py"], cwd=FACTOID_DIR)
    else:
        print("Factoid metadata already exists. Skipping.")

    print("\n=== STEP 4: Factoid embeddings ===")
    if not (file_exists(FACT_EMB) and file_exists(FACT_INDEX)):
        run([sys.executable, "build_factoid_embeddings.py"], cwd=FACTOID_DIR)
    else:
        print("Factoid embeddings already exist. Skipping.")


    def tuning_outputs_complete():
        if not os.path.isfile(BEST_CONFIG_PATH):
            return False, "best_config.json is missing"

        if not os.path.isfile(RETRIEVAL_ANALYSIS_PATH):
            return False, "retrieval_analysis.json is missing"

        try:
            with open(BEST_CONFIG_PATH, "r", encoding="utf-8") as file:
                config = json.load(file)
            with open(RETRIEVAL_ANALYSIS_PATH, "r", encoding="utf-8") as file:
                retrieval_analysis = json.load(file)
        except (OSError, json.JSONDecodeError) as exc:
            return False, f"tuning output cannot be read: {exc}"

        if config.get("selection_metric") != "task_aware_score":
            return False, "best_config.json uses an outdated selection metric"
        if config.get("threshold_task") != "object_centric":
            return False, "best_config.json lacks Object-Centric calibration"

        missing_systems = [
            system for system in SYSTEMS if system not in config
        ]
        if missing_systems:
            return False, (
                "best_config.json is missing: " + ", ".join(missing_systems)
            )

        systems_analysis = retrieval_analysis.get("systems", {})
        required_rag_systems = ["sentence_rag", "factoid_rag"]
        required_k = {f"k_{value}" for value in range(1, 6)}

        for system in required_rag_systems:
            available_k = set(systems_analysis.get(system, {}))
            missing_k = sorted(required_k - available_k)
            if missing_k:
                return False, (
                    f"retrieval analysis for {system} is missing: "
                    + ", ".join(missing_k)
                )

        return True, None


    tuning_complete, tuning_reason = tuning_outputs_complete()

    if tuning_complete:
        print("\n=== STEP 5: Hyperparameter tuning ===")
        print("Complete validation tuning already exists. Skipping.")
    else:
        print("\n=== STEP 5: Hyperparameter tuning ===")
        print(f"Tuning required: {tuning_reason}")
        run([
            sys.executable,
            "hyperparameter_search.py",
            "--system", "all",
            "--num_queries", str(HYPERPARAMETER_NUM_QUERIES),
        ], cwd=QUERIES_DIR)

        tuning_complete, tuning_reason = tuning_outputs_complete()
        if not tuning_complete:
            raise RuntimeError(
                "Hyperparameter search completed but its outputs are "
                f"incomplete: {tuning_reason}"
            )

    with open(BEST_CONFIG_PATH, "r", encoding="utf-8") as file:
        best_config = json.load(file)

    NO_CONTEXT_OBJECT_THRESHOLD = float(
        best_config["no_context"]["object_sms_threshold"]
    )
    SENTENCE_TOP_K = int(best_config["sentence_rag"]["top_k"])
    SENTENCE_OBJECT_THRESHOLD = float(
        best_config["sentence_rag"]["object_sms_threshold"]
    )
    FACTOID_TOP_K = int(best_config["factoid_rag"]["top_k"])
    FACTOID_OBJECT_THRESHOLD = float(
        best_config["factoid_rag"]["object_sms_threshold"]
    )

    OBJECT_THRESHOLDS = {
        "no_context": NO_CONTEXT_OBJECT_THRESHOLD,
        "sentence_rag": SENTENCE_OBJECT_THRESHOLD,
        "factoid_rag": FACTOID_OBJECT_THRESHOLD,
    }
    SYSTEM_TOP_K = {
        "no_context": None,
        "sentence_rag": SENTENCE_TOP_K,
        "factoid_rag": FACTOID_TOP_K,
    }

    print("\n=== Validation-selected configuration ===")
    print(f"No-Context object threshold = {NO_CONTEXT_OBJECT_THRESHOLD}")
    print(f"Sentence top-k             = {SENTENCE_TOP_K}")
    print(f"Sentence object threshold  = {SENTENCE_OBJECT_THRESHOLD}")
    print(f"Factoid top-k              = {FACTOID_TOP_K}")
    print(f"Factoid object threshold   = {FACTOID_OBJECT_THRESHOLD}")

    def build_outputs_for_test_run(num_queries, run_dir):
        """Build reports, qualitative dumps, and the summary table for one test run."""
        report = []
        task_metrics_by_system = {}

        for system in SYSTEMS:
            task_metrics_by_system[system] = {}
            for task in TASKS:
                path = os.path.join(RESULTS_DIR, system, f"{task}.jsonl")
                metrics = compute_task_metrics(
                    load_results_jsonl(path),
                    task,
                    OBJECT_THRESHOLDS[system],
                )
                task_metrics_by_system[system][task] = metrics
                report.append({
                    "system": system,
                    "task": task,
                    "test_num_queries": num_queries,
                    "top_k": SYSTEM_TOP_K[system],
                    **metrics,
                })

            relation_accuracy = task_metrics_by_system[system][
                "relation_centric"
            ]["reference_accuracy"]
            object_accuracy = task_metrics_by_system[system][
                "object_centric"
            ]["reference_accuracy"]
            subject_accuracy = task_metrics_by_system[system][
                "subject_centric"
            ]["reference_accuracy"]
            object_calibration_f1 = task_metrics_by_system[system][
                "object_centric"
            ]["f1"]
            overall = (
                relation_accuracy + object_accuracy + subject_accuracy
            ) / 3
            report.append({
                "system": system,
                "task": "overall",
                "test_num_queries": num_queries,
                "top_k": SYSTEM_TOP_K[system],
                "object_sms_threshold": OBJECT_THRESHOLDS[system],
                "relation_accuracy": relation_accuracy,
                "object_accuracy": object_accuracy,
                "subject_accuracy": subject_accuracy,
                "object_calibration_f1": object_calibration_f1,
                "task_aware_score": overall,
            })

        report_path = os.path.join(run_dir, "final_report.json")
        with open(report_path, "w", encoding="utf-8") as file:
            json.dump(report, file, indent=4, ensure_ascii=False)
        print(f"Final report saved to: {report_path}")

        qualitative = []
        for system in SYSTEMS:
            for task in TASKS:
                path = os.path.join(RESULTS_DIR, system, f"{task}.jsonl")
                for entry in load_results_jsonl(path):
                    pred = entry.get("pred", "")
                    gold = entry.get("gold", "")
                    sms_data = entry.get("sms", {})
                    jw = float(sms_data.get("jw", sms_data.get("score", 0.0)))
                    reference_correct = is_reference_correct(pred, gold, task)
                    if task == "object_centric":
                        evaluated_correct = get_object_decision(
                            entry,
                            reference_correct,
                            jw,
                            OBJECT_THRESHOLDS[system],
                        )
                        evaluation_rule = "canonical_match_or_jw_threshold"
                    else:
                        evaluated_correct = reference_correct
                        evaluation_rule = "canonical_match"
                    qualitative.append({
                        "system": system,
                        "task": task,
                        "test_num_queries": num_queries,
                        "query": entry.get("query", ""),
                        "gold": gold,
                        "pred": pred,
                        "top_k": entry.get("top_k", SYSTEM_TOP_K[system]),
                        "object_sms_threshold": (
                            OBJECT_THRESHOLDS[system]
                            if task == "object_centric"
                            else None
                        ),
                        "evaluation_rule": evaluation_rule,
                        "evaluated_correct": bool(evaluated_correct),
                        "reference_correct": bool(reference_correct),
                        "canonical_match": get_canonical_flag(
                            entry,
                            reference_correct,
                        ),
                        "match_type": entry.get(
                            "match_type",
                            sms_data.get("match_type"),
                        ),
                        "sms_jw": jw,
                        "matched_synonym": sms_data.get("matched_synonym"),
                        "best_candidate": sms_data.get("best_candidate"),
                        "triple_extracted": entry.get("triple_extracted"),
                        "retrieval_query_sentence": entry.get(
                            "retrieval_query_sentence"
                        ),
                        "retrieval_query_factoid": entry.get(
                            "retrieval_query_factoid"
                        ),
                        "retrieved_sentences": entry.get("retrieved_sentences"),
                        "retrieved_factoids": entry.get("retrieved_factoids"),
                    })

        def dedupe_list(values):
            seen = set()
            output = []
            for value in values or []:
                value = str(value)
                if not value:
                    continue
                key = re.sub(r"<[^>]+>", "", value)
                key = re.sub(r"\s+", " ", key).strip().lower()
                if not key or key in seen:
                    continue
                seen.add(key)
                output.append(value)
            return output

        for item in qualitative:
            item["retrieved_sentences"] = dedupe_list(
                item.get("retrieved_sentences")
            )
            item["retrieved_factoids"] = dedupe_list(
                item.get("retrieved_factoids")
            )

        dump_dir = os.path.join(run_dir, "qualitative_dumps")
        os.makedirs(dump_dir, exist_ok=True)
        dump_paths = {
            "full": os.path.join(dump_dir, "full.json"),
            "positive": os.path.join(dump_dir, "positive.json"),
            "negative": os.path.join(dump_dir, "negative.json"),
        }
        dump_values = {
            "full": qualitative,
            "positive": [
                item for item in qualitative if item["evaluated_correct"]
            ],
            "negative": [
                item for item in qualitative if not item["evaluated_correct"]
            ],
        }
        for name, path in dump_paths.items():
            with open(path, "w", encoding="utf-8") as file:
                json.dump(dump_values[name], file, indent=4, ensure_ascii=False)
            print(f"{name.capitalize()} dump saved to: {path}")

        print("\n=== Task-aware score table ===")
        print(
            f"{'SYSTEM':<15} {'REL_ACC':<10} {'OBJ_ACC':<10} "
            f"{'SUB_ACC':<10} {'OVERALL':<10} {'OBJ_CAL_F1':<12}"
        )
        table_data = []
        for system in SYSTEMS:
            relation_accuracy = task_metrics_by_system[system][
                "relation_centric"
            ]["reference_accuracy"]
            object_accuracy = task_metrics_by_system[system][
                "object_centric"
            ]["reference_accuracy"]
            subject_accuracy = task_metrics_by_system[system][
                "subject_centric"
            ]["reference_accuracy"]
            object_calibration_f1 = task_metrics_by_system[system][
                "object_centric"
            ]["f1"]
            overall = (
                relation_accuracy + object_accuracy + subject_accuracy
            ) / 3
            print(
                f"{system:<15} {relation_accuracy:<10.3f} "
                f"{object_accuracy:<10.3f} {subject_accuracy:<10.3f} "
                f"{overall:<10.3f} {object_calibration_f1:<12.3f}"
            )
            table_data.append([
                relation_accuracy,
                object_accuracy,
                subject_accuracy,
                overall,
                object_calibration_f1,
            ])

        fig, ax = plt.subplots(figsize=(11, 4))
        table = ax.table(
            cellText=[
                [f"{value:.3f}" for value in row]
                for row in table_data
            ],
            rowLabels=["No-Context", "Sentence-RAG", "Factoid-RAG"],
            colLabels=[
                "Relation Acc.",
                "Object Acc.",
                "Subject Acc.",
                "Overall",
                "Object Calibration F1",
            ],
            loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.1, 1.8)
        ax.axis("off")
        output_table = os.path.join(run_dir, "results_table.png")
        plt.savefig(output_table, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"Matplotlib table saved to: {output_table}")

        archived_results_dir = os.path.join(run_dir, "raw_results")
        if os.path.exists(archived_results_dir):
            shutil.rmtree(archived_results_dir)
        shutil.copytree(RESULTS_DIR, archived_results_dir)
        print(f"Raw JSONL results saved to: {archived_results_dir}")

        metadata = {
            "test_num_queries": num_queries,
            "systems": SYSTEMS,
            "tasks": TASKS,
            "best_config_path": BEST_CONFIG_PATH,
            "object_thresholds": OBJECT_THRESHOLDS,
            "system_top_k": SYSTEM_TOP_K,
        }
        metadata_path = os.path.join(run_dir, "run_metadata.json")
        with open(metadata_path, "w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=4, ensure_ascii=False)

    os.makedirs(TEST_RUNS_DIR, exist_ok=True)

    for run_index, num_queries in enumerate(TEST_SAMPLE_SIZES, 1):
        run_dir = os.path.join(TEST_RUNS_DIR, str(num_queries))
        completion_marker = os.path.join(run_dir, "RUN_COMPLETE.json")

        print(
            f"\n=== TEST RUN {run_index}/{len(TEST_SAMPLE_SIZES)}: "
            f"{num_queries} queries ==="
        )
        if os.path.isfile(completion_marker):
            print(f"Completed run already exists. Skipping: {run_dir}")
            continue

        os.makedirs(run_dir, exist_ok=True)
        if os.path.exists(RESULTS_DIR):
            shutil.rmtree(RESULTS_DIR)
        for system in SYSTEMS:
            os.makedirs(os.path.join(RESULTS_DIR, system), exist_ok=True)

        print("\n--- Running No-Context on test split ---")
        run([
            sys.executable,
            "run_no_context.py",
            "--split", "test",
            "--num_queries", str(num_queries),
            "--sms_threshold", str(NO_CONTEXT_OBJECT_THRESHOLD),
        ], cwd=QUERIES_DIR)

        print("\n--- Running Sentence-RAG on test split ---")
        run([
            sys.executable,
            "run_sentence_rag.py",
            "--split", "test",
            "--num_queries", str(num_queries),
            "--top_k", str(SENTENCE_TOP_K),
            "--sms_threshold", str(SENTENCE_OBJECT_THRESHOLD),
        ], cwd=QUERIES_DIR)

        print("\n--- Running Factoid-RAG on test split ---")
        run([
            sys.executable,
            "run_factoid_rag.py",
            "--split", "test",
            "--num_queries", str(num_queries),
            "--top_k", str(FACTOID_TOP_K),
            "--sms_threshold", str(FACTOID_OBJECT_THRESHOLD),
        ], cwd=QUERIES_DIR)

        print("\n--- Building and archiving run outputs ---")
        build_outputs_for_test_run(num_queries, run_dir)

        with open(completion_marker, "w", encoding="utf-8") as file:
            json.dump({
                "status": "complete",
                "test_num_queries": num_queries,
            }, file, indent=4)
        print(f"Run completed: {run_dir}")

    print("\n=== All requested test runs are complete ===")

except KeyboardInterrupt:
    print("\n\n>>> Manual interruption detected (CTRL+C).")
    print(">>> Pipeline stopped immediately.\n")
    sys.exit(1)
