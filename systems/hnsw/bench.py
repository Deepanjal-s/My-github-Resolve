"""Run from the repo root with python -m systems.hnsw.bench."""

import argparse
from time import perf_counter

import numpy as np

from systems.hnsw.hnsw import HNSW


def workload():
    rng = np.random.default_rng(42)
    return rng.standard_normal((5000, 64)), rng.standard_normal((200, 64))


def ground_truth(vectors, queries, metric):
    if metric == "cosine":
        unit_vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        unit_queries = queries / np.linalg.norm(queries, axis=1, keepdims=True)
        distances = -(unit_queries @ unit_vectors.T)
    else:
        distances = np.array([np.sum((vectors - query) ** 2, axis=1) for query in queries])
    return [set(row) for row in np.argsort(distances, axis=1)[:, :10]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric", choices=("cosine", "l2"), default="cosine")
    args = parser.parse_args()
    vectors, queries = workload()
    expected = ground_truth(vectors, queries, args.metric)
    index = HNSW(vectors.shape[1], metric=args.metric)
    start = perf_counter()
    for item_id, vector in enumerate(vectors):
        index.insert(item_id, vector)
    print(f"Build: {perf_counter() - start:.3f} s ({args.metric}, {vectors.shape}, "
          f"M={index.M}, ef_construction={index.ef_construction})")
    print("ef_search  mean query (ms)  recall@10")
    for ef in (16, 32, 64, 128):
        elapsed = 0.0
        hits = 0
        for query, truth in zip(queries, expected):
            start = perf_counter()
            matches = index.search(query, 10, ef_search=ef)
            elapsed += perf_counter() - start
            hits += len(truth.intersection(item_id for item_id, _ in matches))
        print(f"{ef:9}  {elapsed * 1000 / len(queries):15.3f}  {hits / (10 * len(queries)):.4f}")


if __name__ == "__main__":
    main()
