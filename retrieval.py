import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
from statistics import mean, median
from time import perf_counter

from run_support import post

ROOT = Path(__file__).resolve().parent


def terms(text):
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


def unit(vector):
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        raise ValueError("Zero embedding returned")
    return [value / norm for value in vector]


def dot(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True))


def keyword_search(text, counts, idf):
    query = set(terms(text))
    return [sum(idf[token] * (1 + math.log(doc[token])) for token in query if token in doc) for doc in counts]


def calculate(args, documents, queries):
    texts = [row[3] for row in documents]
    query_texts = [row[0] for row in queries]
    payload = {"model": args.model, "input": texts + query_texts}
    if args.provider == "ollama":
        response = post(args.url.rstrip("/") + "/api/embed", payload)
        embeddings = response["embeddings"]
    else:
        response = post(args.url.rstrip("/") + "/v1/embeddings", payload)
        embeddings = [row["embedding"] for row in sorted(response["data"], key=lambda row: row["index"])]
    vectors = [unit(value) for value in embeddings]
    if len(vectors) != len(texts) + len(queries):
        raise ValueError("Embedding count mismatch")
    counts = [Counter(terms(text)) for text in texts]
    df = Counter(token for doc in counts for token in doc)
    idf = {token: math.log((len(counts) + 1) / (frequency + 1)) + 1 for token, frequency in df.items()}
    runs = []
    for (text, gold), query in zip(queries, vectors[len(texts):], strict=True):
        row = {"query": text, "gold": gold}
        for method, score in (
            ("cosine", lambda: [dot(query, v) for v in vectors[:len(texts)]]),
            ("keyword", lambda: keyword_search(text, counts, idf)),
        ):
            start = perf_counter()
            scores = score()
            order = sorted(range(len(scores)), key=lambda i: (-scores[i], documents[i][0]))
            ranked = [documents[i][0] for i in order if method == "cosine" or scores[i] > 0]
            elapsed = (perf_counter() - start) * 1000
            row[method] = {"top": ranked[:args.k], "search_ms": elapsed}
        runs.append(row)
    metrics = {}
    for method in ("cosine", "keyword"):
        top_lists = [row[method]["top"] for row in runs]
        metrics[method] = {
            "recall_at_k": mean(len(set(top) & set(row["gold"])) / len(row["gold"]) for top, row in zip(top_lists, runs)),
            "mrr_at_k": mean(next((1 / rank for rank, doc in enumerate(top, 1) if doc in row["gold"]), 0)
                             for top, row in zip(top_lists, runs)),
            "median_search_ms": median(row[method]["search_ms"] for row in runs),
        }
    return {"model": args.model, "dimension": len(vectors[0]), "k": args.k, "documents": len(texts),
            "metrics": metrics, "queries": runs}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    parser.add_argument("--provider", choices=["ollama", "api"], default="ollama")
    parser.add_argument("--model", default="all-minilm")
    parser.add_argument("--k", type=int, choices=range(1, 25), default=3, metavar="1–24")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    documents = json.loads((ROOT / "data/corpus.json").read_text(encoding="utf-8"))
    queries = json.loads((ROOT / "data/search_queries.json").read_text(encoding="utf-8"))
    result = calculate(args, documents, queries)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["metrics"]))


if __name__ == "__main__":
    main()
