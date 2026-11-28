# hnsw — layered approximate nearest-neighbor search

A small in-memory Python vector index with NumPy for distance calculations.
Run the example from the repository root.

```python
from systems.hnsw.hnsw import HNSW

index = HNSW(2, metric="cosine", seed=7)
index.insert("a", [1, 0])
index.insert("b", [0, 1])
print(index.search([1, 0], k=2))  # [('a', 0.0), ('b', 1.0)]
index.delete("a")
index.rebuild()  # Optional. Releases the deleted vector and its graph links.
index.save("vectors.hnsw")
index = HNSW.load("vectors.hnsw")
```

## Design

| Piece | Behavior |
|---|---|
| Layers | Each vector enters layer zero and every layer through its sampled level. The level is `floor(-ln(U) * mL)` for a uniform sample in `(0, 1]` and `mL = 1 / ln(M)`. Each higher layer is roughly `M` times sparser. |
| Insertion | Start at the highest entry point and greedily descend to the new vector's top layer. At each remaining layer, search with `ef_construction`, choose up to `M` neighbors, and offer reciprocal links. Reprune overflowing lists to `2M` in layer zero and `M` above it. |
| Neighbor selection | Algorithm 4 visits candidates from nearest to farthest. It accepts a candidate when it is closer to the center than to every already selected neighbor. This favors links in different directions. With `keep_pruned_connections=True`, spare slots are filled with the nearest rejected candidates. Candidate extension is disabled. |
| Query | Greedily descend the upper layers with one retained candidate. In layer zero, expand the closest pending node while retaining up to `max(k, ef_search)` live candidates. Return up to `k` pairs ordered by distance, using insertion order to break exact ties. |
| Deletion | Tombstoned vectors can still route searches and are excluded from results. Rebuild reinserts live vectors in original order with the original seed. Deleted IDs become available for reuse after rebuild. |
| Snapshot | A single file holds a magic value, format version, payload length, and SHA-256 checksum over a UTF-8 JSON payload. The payload saves vectors, links, parameters, tombstones, and the sampler state. Save syncs a temporary file before atomically replacing the destination. Invalid snapshots raise `CorruptionError`. |

The graph follows the [HNSW paper, Algorithms 1–5](https://arxiv.org/abs/1603.09320).
Defaults are cosine distance, `M=16`, `ef_construction=100`, `ef_search=128`,
and `seed=0`. Set `metric="l2"` for Euclidean distance. IDs are integers or
strings. Vectors must be finite and match the index dimension. Cosine distance
requires nonzero vectors and is reported as `1 - cosine_similarity`. Search
accepts an `ef_search` override for individual queries. Use `M >= 2`,
`ef_construction >= M`, and positive values for `ef_search` and `k`.

## Complexity

With `n` vectors of dimension `d`, the expected number of layers is
O(log_M n), and the expected storage is O(n(d + M)). A layer that visits
`v` distinct nodes evaluates O(vd) distance work and scans up to O(M)
edges per expanded node. It uses heaps to track promising nodes and the
best results. A wider search generally trades more work for higher recall.
Insertion also selects diverse neighbors and reprunes overflowing lists.
Selecting from `c` candidates for a list of size `m` costs O(c log c)
for ordering plus O(cmd) for distance comparisons. Queries can visit a
linear fraction of the index in the worst case.

## Benchmark

Run `python -m systems.hnsw.bench` from the repository root. The script
builds one index over 5,000 seeded random 64-dimensional vectors and compares
200 independent queries with brute-force top 10 results. Pass `--metric l2`
to run the Euclidean workload.

In the measured Windows run with Python 3.12 and NumPy 2.5.4, the cosine
index built in **41.884 s** with `M=16` and `ef_construction=100`. Mean
latency times the index search alone.

| `ef_search` | Mean query latency (ms) | Recall@10 |
|---:|---:|---:|
| 16 | 1.358 | 0.5750 |
| 32 | 2.061 | 0.7540 |
| 64 | 3.732 | 0.9070 |
| 128 | 6.345 | 0.9860 |

## Tests

Run `python -m pytest -q systems/hnsw` from the repository root. The suite
compares both metrics with brute force on seeded 5,000-vector workloads,
checks exact tiny-set results, and covers deterministic continuation after
load, corruption, tombstones, rebuild, neighbor selection, and validation.

## Limits

- The graph and vectors fit in memory. JSON snapshots also require temporary
  memory during encoding and loading.
- Recall depends on the data, insertion order, and search width. A search
  may return fewer than `k` results if too few live nodes are reachable.
- Tombstones accumulate until a synchronous rebuild. Large deletion batches
  can increase query work. Synchronize mutations and queries externally when
  sharing an index across threads.
- Distances use float64. L2 uses squared distances internally and rejects
  magnitudes that could overflow the calculation.
