"""
run_factoid_rag.py

Factoid-RAG evaluation runner.
"""

import os
import json
import random
import argparse
import numpy as np
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")

from utils_queries import *  # noqa: F401,F403

random.seed(42)
np.random.seed(42)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _context_to_text(context):
    lines = []
    for item in context:
        if item is None:
            continue
        if isinstance(item, dict):
            line = " ".join(
                filter(
                    None,
                    [
                        str(item.get("gene", "")).strip(),
                        str(item.get("relation", "")).strip(),
                        str(item.get("disease", "")).strip(),
                    ],
                )
            )
        else:
            line = str(item).strip()
        if line:
            lines.append(line)
    return "\n".join(lines)


def build_prompt_relation_centric(query, context):
    ctx = _context_to_text(context)
    return (
        f"{query}\n\n"
        f"CONTEXT:\n{ctx}\n\n"
        "INSTRUCTIONS:\n"
        "- Respond with the relation only.\n"
        "- No explanations.\n"
        "- No synonyms.\n"
        "- No additional text.\n"
    )


def build_prompt_object_subject(query, context):
    ctx = _context_to_text(context)
    return (
        f"{query}\n\n"
        f"CONTEXT:\n{ctx}\n\n"
        "INSTRUCTIONS:\n"
        "- Respond with the disease only.\n"
        "- Use the relation exactly as written.\n"
        "- No explanations.\n"
        "- No synonyms.\n"
        "- No additional text.\n"
    )


def build_prompt_subject_centric(query, context):
    ctx = _context_to_text(context)
    return (
        f"{query}\n\n"
        f"CONTEXT:\n{ctx}\n\n"
        "INSTRUCTIONS:\n"
        "- Respond with the gene only.\n"
        "- Use the relation exactly as written.\n"
        "- No explanations.\n"
        "- No synonyms.\n"
        "- No additional text.\n"
    )


def evaluate_system(
    tbga_items,
    queries,
    output_path,
    system_name,
    mode,
    genes,
    diseases,
    relations,
    gene_dict,
    sms_threshold,
    top_k,
    emb_dir,
):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    _, index, metadata = load_factoid_retriever(emb_dir)

    gold_all = []
    pred_all = []
    sms_scores = []
    sms_correct_flags = []

    n = min(len(tbga_items), len(queries))

    with open(output_path, "w", encoding="utf-8") as fout:
        for item, query in tqdm(
            zip(tbga_items[:n], queries[:n]),
            total=n,
            desc=system_name,
        ):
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

            gene_q = triple.get("gene") or item["h"]["name"]
            rel_q = triple.get("relation") or item["relation"]
            dis_q = triple.get("disease") or item["t"]["name"]

            retrieval_query_factoid = build_factoid_retrieval_query(
                gene_q,
                rel_q,
                dis_q,
                mode,
            )

            if retrieval_query_factoid:
                query_embedding = embed_query(retrieval_query_factoid)
                retrieved_raw = retrieve_top_k(
                    query_embedding,
                    index,
                    metadata,
                    k=top_k,
                )
            else:
                retrieved_raw = []

            retrieved_factoids = []
            retrieved_items = []

            for rank, result in enumerate(retrieved_raw, start=1):
                if isinstance(result, dict):
                    factoid = " ".join(
                        filter(
                            None,
                            [
                                str(result.get("gene", "")).strip(),
                                str(result.get("relation", "")).strip(),
                                str(result.get("disease", "")).strip(),
                            ],
                        )
                    )
                    retrieved_item = _json_safe(result)
                else:
                    factoid = str(result).strip()
                    retrieved_item = {}

                if factoid:
                    retrieved_factoids.append(factoid)

                retrieved_item.update({
                    "rank": rank,
                    "gene": retrieved_item.get("gene"),
                    "relation": retrieved_item.get("relation"),
                    "disease": retrieved_item.get("disease"),
                    "text": factoid,
                })
                retrieved_items.append(retrieved_item)

            if mode == "relation_centric":
                gold = gold_relation
                prompt = build_prompt_relation_centric(
                    query,
                    retrieved_factoids,
                )
            elif mode == "object_centric":
                gold = gold_disease
                prompt = build_prompt_object_subject(
                    query,
                    retrieved_factoids,
                )
            elif mode == "subject_centric":
                gold = gold_gene
                prompt = build_prompt_subject_centric(
                    query,
                    retrieved_factoids,
                )
            else:
                gold = ""
                prompt = (
                    f"{query}\n\nCONTEXT:\n"
                    + _context_to_text(retrieved_factoids)
                )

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
            gold_all.append(gold)
            pred_all.append(pred)
            sms_scores.append(jw)
            sms_correct_flags.append(bool(ok))

            sms_info = dict(info)
            sms_info.update({
                "jw": jw,
                "score": float(info.get("score", jw)),
                "correct": bool(ok),
                "threshold": float(sms_threshold),
            })

            record = {
                "system": "factoid_rag",
                "task": mode,
                "query": query,
                "gold": gold,
                "gold_triple": {
                    "gene": gold_gene,
                    "relation": gold_relation,
                    "disease": gold_disease,
                },
                "pred": pred,
                "top_k": int(top_k),
                "sms_threshold": float(sms_threshold),
                "sms_correct": bool(ok),
                "canonical_match": bool(
                    info.get("canonical_match", False)
                ),
                "match_type": info.get("match_type", "no_match"),
                "matched_synonym": info.get("matched_synonym"),
                "best_candidate": info.get("best_candidate"),
                "triple_extracted": triple,
                "retrieval_query_sentence": None,
                "retrieval_query_factoid": retrieval_query_factoid,
                "retrieved_sentences": None,
                "retrieved_factoids": retrieved_factoids,
                "retrieved_items": retrieved_items,
                "sms": sms_info,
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
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--sms_threshold", type=float, default=0.80)
    parser.add_argument("--force_rebuild_indices", action="store_true")
    parser.add_argument("--hgnc_path", type=str, default=None)
    parser.add_argument("--emb_dir", type=str, default=None)
    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val",
    )
    args = parser.parse_args()

    print("\nFactoid-RAG execution parameters:")
    print(f"num_queries   = {args.num_queries}")
    print(f"top_k         = {args.top_k}")
    print(f"sms_threshold = {args.sms_threshold}")
    print(f"split         = {args.split}")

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

    with open(split_file, encoding="utf-8") as file:
        tbga_data_full = [json.loads(line) for line in file]

    valid_items = [
        item
        for item in tbga_data_full
        if item.get("relation", "NA") != "NA"
    ]
    tbga_eval = valid_items[:args.num_queries]

    try:
        ensure_indices(force_rebuild=args.force_rebuild_indices)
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

    hgnc_file = (
        os.path.normpath(args.hgnc_path)
        if args.hgnc_path
        else os.path.normpath(
            os.path.join(
                base_dir,
                "..",
                "genes",
                "hgnc_complete_set.txt",
            )
        )
    )

    gene_dict = load_gene_dict(hgnc_file)
    genes, diseases, relations = load_known_entities(
        mesh_dict,
        gene_dict,
    )

    task_runs = [
        (
            "relation_centric",
            generate_relation_queries_for_items(tbga_eval),
            "Factoid-RAG Relation-Centric",
        ),
        (
            "object_centric",
            generate_object_queries_for_items(tbga_eval),
            "Factoid-RAG Object-Centric",
        ),
        (
            "subject_centric",
            generate_subject_queries_for_items(tbga_eval),
            "Factoid-RAG Subject-Centric",
        ),
    ]

    for mode, queries, title in task_runs:
        evaluate_system(
            tbga_eval,
            queries,
            os.path.join(
                "results",
                "factoid_rag",
                f"{mode}.jsonl",
            ),
            title,
            mode=mode,
            genes=genes,
            diseases=diseases,
            relations=relations,
            gene_dict=gene_dict,
            sms_threshold=args.sms_threshold,
            top_k=args.top_k,
            emb_dir=args.emb_dir,
        )


if __name__ == "__main__":
    main()
