from sentence_transformers import SentenceTransformer

from smartlearn.engine import MODEL_NAME, SmartLearnEngine, load_json, load_resources
from smartlearn.evaluation import evaluate_queries


def main():
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    engine = SmartLearnEngine(
        load_resources("data/resources.csv"),
        load_json("data/knowledge_base.json"),
        model,
    )
    queries = load_json("data/evaluation_queries.json")
    report = evaluate_queries(engine, queries, k=5)

    print(f"Mean Precision@5: {report['mean_precision']:.3f}")
    print(f"Mean Recall@5:    {report['mean_recall']:.3f}")
    print(f"MRR:              {report['mrr']:.3f}")
    print("\nPer-query results:")
    for row in report["results"]:
        print(f"- {row['query']}")
        print(f"  retrieved={row['retrieved_ids']} expected={row['relevant_ids']}")


if __name__ == "__main__":
    main()
