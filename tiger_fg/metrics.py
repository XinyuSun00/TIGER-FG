"""Macro query-level retrieval metrics for one or multiple relevant candidates."""
import math


def retrieval_metrics(rankings, query_rows, gallery_rows, ks=(1, 5, 10)):
    if len(rankings) != len(query_rows) or not query_rows:
        raise ValueError("One ranking is required per query")
    ks = sorted(set(ks))
    if not ks or min(ks) < 1:
        raise ValueError("Metric cutoffs must be positive")
    ids = [str(row["id"]) for row in gallery_rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Gallery IDs must be unique")
    known = set(ids)
    totals = {f"{metric}@{k}": 0.0 for k in ks for metric in ["Recall", "HitRate", "MRR", "NDCG"]}
    for ranking, row in zip(rankings, query_rows):
        relevant = set(map(str, row["positive_ids"]))
        if not relevant or not relevant <= known:
            raise ValueError("Every query needs valid positive_ids in the gallery")
        ordered = [ids[index] for index in ranking]
        for k in ks:
            hits = [int(item_id in relevant) for item_id in ordered[:k]]
            totals[f"Recall@{k}"] += sum(hits) / len(relevant)
            totals[f"HitRate@{k}"] += float(any(hits))
            totals[f"MRR@{k}"] += next((1 / (i + 1) for i, hit in enumerate(hits) if hit), 0)
            dcg = sum(hit / math.log2(i + 2) for i, hit in enumerate(hits))
            ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
            totals[f"NDCG@{k}"] += dcg / ideal
    return {key: value / len(query_rows) for key, value in totals.items()}
