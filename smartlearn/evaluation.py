def precision_at_k(retrieved_ids, relevant_ids, k=5):
    relevant = set(relevant_ids)
    if k <= 0:
        raise ValueError("k must be greater than zero")
    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0
    return sum(item in relevant for item in top_k) / len(top_k)


def recall_at_k(retrieved_ids, relevant_ids, k=5):
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    top_k = retrieved_ids[:k]
    return sum(item in relevant for item in top_k) / len(relevant)


def reciprocal_rank(retrieved_ids, relevant_ids):
    relevant = set(relevant_ids)
    for rank, item in enumerate(retrieved_ids, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def evaluate_queries(engine, evaluation_queries, k=5):
    rows = []
    for item in evaluation_queries:
        results = engine.retrieve(item["query"], top_k=k)
        retrieved_ids = [result["record"]["id"] for result in results]
        relevant_ids = item["relevant_ids"]
        rows.append({
            "query": item["query"],
            "precision_at_k": precision_at_k(retrieved_ids, relevant_ids, k),
            "recall_at_k": recall_at_k(retrieved_ids, relevant_ids, k),
            "reciprocal_rank": reciprocal_rank(retrieved_ids, relevant_ids),
            "retrieved_ids": retrieved_ids,
            "relevant_ids": relevant_ids,
        })

    count = len(rows)
    if count == 0:
        return {"results": [], "mean_precision": 0.0, "mean_recall": 0.0, "mrr": 0.0}

    return {
        "results": rows,
        "mean_precision": sum(row["precision_at_k"] for row in rows) / count,
        "mean_recall": sum(row["recall_at_k"] for row in rows) / count,
        "mrr": sum(row["reciprocal_rank"] for row in rows) / count,
    }
