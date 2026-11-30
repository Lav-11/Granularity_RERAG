# run_no_context.py
# No-Context evaluation runner for TBGA validation/test splits.

import warnings
warnings.filterwarnings("ignore")

import os
import json
import random
import argparse
import numpy as np
from tqdm import tqdm

from utils_queries import *  # noqa: F401,F403

random.seed(42)
np.random.seed(42)


def build_prompt_relation_centric(query):
    return (
        f"Query: {query}\n\n"
        "IMPORTANT RULES:\n"
        "- Answer with ONLY the relation.\n"
        "- No explanations.\n"
        "- No synonyms.\n"
        "- No extra words.\n"
    )


def build_prompt_object_subject(query):
    return (
        f"Query: {query}\n\n"
        "IMPORTANT RULES:\n"
        "- Answer with ONLY the disease.\n"
        "- Use the relation EXACTLY as written.\n"
        "- No explanations.\n"
        "- No synonyms.\n"
        "- No extra words.\n"
    )


def build_prompt_subject_centric(query):
    return (
        f"Query: {query}\n\n"
        "IMPORTANT RULES:\n"
        "- Answer with ONLY the gene.\n"
        "- Use the relation EXACTLY as written.\n"
        "- No explanations.\n"
        "- No synonyms.\n"
        "- No extra words.\n"
    )


def evaluate_system(
    tbga_items,
    queries,
    output_path,
    system_name,
    mode,
    sms_threshold,
    genes,
    diseases,
    relations,
    gene_dict,
):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    gold_all = []
    pred_all = []
    sms_scores = []
    sms_correct_flags = []

    n = min(len(tbga_items), len(queries))

    with open(output_path, "w", encoding="utf-8") as fout:
        for i in tqdm(range(n), desc=system_name):
            item = tbga_items[i]
            query = queries[i]

            gold_gene = normalize_gene(item["h"]["name"])
            gold_relation = normalize_with_synonyms(
                item["relation"],
                RELATION_SYNONYMS,
            )
            gold_disease = item["t"]["name"].lower().strip()

            try:
                triple = extract_triplet_from_question(
                    query,
                    genes,
                    diseases,
                    relations,
                    mode,
                )
            except Exception:
                triple = {
                    "gene": None,
                    "relation": None,
                    "disease": None,
                    "llm_used": False,
                    "llm_raw_output": None,
                    "source": {
                        "gene": "error",
                        "relation": "error",
                        "disease": "error",
                    },
                }

            if mode == "relation_centric":
                gold = gold_relation
                prompt = build_prompt_relation_centric(query)
            elif mode == "object_centric":
                gold = gold_disease
                prompt = build_prompt_object_subject(query)
            elif mode == "subject_centric":
                gold = gold_gene
                prompt = build_prompt_subject_centric(query)
            else:
                gold = ""
                prompt = f"Query: {query}\n"

            try:
                answer = (call_model(prompt) or "").strip()
            except Exception:
                answer = "PARSE_ERROR"

            pred = answer if answer else "PARSE_ERROR"

            ok, info = semantic_match(
                pred,
                gold,
                task=mode,
                threshold=sms_threshold,
                gene_dict=gene_dict,
            )

            jw = float(info.get("jw", info.get("score", 0.0)))
            sms_scores.append(jw)
            sms_correct_flags.append(bool(ok))
            gold_all.append(gold)
            pred_all.append(pred)

            sms_info = dict(info)
            sms_info.update({
                "jw": jw,
                "score": float(info.get("score", jw)),
                "correct": bool(ok),
                "threshold": float(sms_threshold),
            })

            record = {
                "system": "no_context",
                "task": mode,
                "query": query,
                "gold": gold,
                "pred": pred,
                "triple_extracted": triple,
                "sms_threshold": float(sms_threshold),
                "sms_correct": bool(ok),
                "canonical_match": bool(
                    info.get("canonical_match", False)
                ),
                "match_type": info.get("match_type", "no_match"),
                "matched_synonym": info.get("matched_synonym"),
                "best_candidate": info.get("best_candidate"),
                "sms": sms_info,
                "retrieval_query_sentence": None,
                "retrieval_query_factoid": None,
                "retrieved_sentences": None,
                "retrieved_factoids": None,
            }

            fout.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    metrics = compute_metrics(
        gold_all,
        pred_all,
        sms_scores,
        sms_threshold=sms_threshold,
        sms_correct_flags=sms_correct_flags,
    )

    print(f"\n=== {system_name} — METRICS ===")
    print("Exact Match (EM):", metrics["em"])
    print("Semantic Accuracy:", metrics["sms"])
    print("Mean Jaro-Winkler:", metrics["mean_jw"])
    print()

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_queries", type=int, default=500)
    parser.add_argument("--sms_threshold", type=float, default=0.80)
    parser.add_argument("--force_rebuild_indices", action="store_true")
    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val",
    )
    args = parser.parse_args()

    print("\nExecution parameters:")
    print(f"num_queries = {args.num_queries}")
    print(f"sms_thresh  = {args.sms_threshold}")
    print(f"split       = {args.split}\n")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    split_file = os.path.normpath(
        os.path.join(
            base_dir,
            "..",
            "..",
            "benchmark",
            "TBGA",
            f"TBGA_{args.split}.txt",
        )
    )

    with open(split_file, encoding="utf-8") as f:
        tbga_data_full = [json.loads(line) for line in f]

    valid_items = [
        item
        for item in tbga_data_full
        if item.get("relation", "NA") != "NA"
    ]
    tbga_eval = valid_items[:args.num_queries]

    try:
        if "ensure_indices" in globals():
            ensure_indices(
                force_rebuild=args.force_rebuild_indices
            )
    except Exception:
        pass

    mesh_desc = load_mesh_dict(
        os.path.normpath(
            os.path.join(base_dir, "..", "mesh", "desc2026.xml")
        )
    )
    mesh_supp = load_mesh_dict(
        os.path.normpath(
            os.path.join(base_dir, "..", "mesh", "supp2026.xml")
        )
    )
    mesh_dict = {**mesh_desc, **mesh_supp}

    gene_path = os.path.normpath(
        os.path.join(
            base_dir,
            "..",
            "genes",
            "hgnc_complete_set.txt",
        )
    )
    gene_dict = load_gene_dict(gene_path)
    genes, diseases, relations = load_known_entities(
        mesh_dict,
        gene_dict,
    )

    task_runs = [
        (
            "relation_centric",
            generate_relation_queries_for_items(tbga_eval),
            "No-Context Relation-Centric",
        ),
        (
            "object_centric",
            generate_object_queries_for_items(tbga_eval),
            "No-Context Object-Centric",
        ),
        (
            "subject_centric",
            generate_subject_queries_for_items(tbga_eval),
            "No-Context Subject-Centric",
        ),
    ]

    for mode, queries, title in task_runs:
        evaluate_system(
            tbga_eval,
            queries,
            os.path.join(
                "results",
                "no_context",
                f"{mode}.jsonl",
            ),
            title,
            mode=mode,
            sms_threshold=args.sms_threshold,
            genes=genes,
            diseases=diseases,
            relations=relations,
            gene_dict=gene_dict,
        )


if __name__ == "__main__":
    main()
