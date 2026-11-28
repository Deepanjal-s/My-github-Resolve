import numpy as np
import pytest

from systems.hnsw.bench import ground_truth, workload
from systems.hnsw.hnsw import CorruptionError, HNSW


@pytest.mark.parametrize("metric", ["cosine", "l2"])
def test_recall(metric):
    vectors, queries = workload()
    expected = ground_truth(vectors, queries, metric)
    index = HNSW(64, metric=metric)
    for item_id, vector in enumerate(vectors):
        index.insert(item_id, vector)
    hits = 0
    for query, truth in zip(queries, expected):
        matches = index.search(query, 10)
        assert len(matches) == 10
        hits += len(truth.intersection(item_id for item_id, _ in matches))
    recall = hits / (10 * len(queries))
    assert recall >= 0.95, recall


@pytest.mark.parametrize("metric, expected", [
    ("cosine", [0, 1, 2]),
    ("l2", [1, 5 ** 0.5, 3]),
])
def test_tiny_exact(metric, expected):
    index = HNSW(2, metric=metric, ef_search=1)
    assert index.search([1, 0], 1) == []
    for item_id, vector in [("a", [2, 0]), (2, [0, 2]), ("c", [-2, 0])]:
        index.insert(item_id, vector)
    results = index.search([1, 0], 5)
    assert [item_id for item_id, _ in results] == ["a", 2, "c"]
    assert [dist for _, dist in results] == pytest.approx(expected)
    assert index.search([1, 0], 1) == results[:1]


def test_round_trip_and_seed(tmp_path):
    vectors = np.random.default_rng(99).standard_normal((100, 8))
    index = HNSW(8, seed=17, M=4, ef_construction=24, ef_search=16)
    same = HNSW(8, seed=17, M=4, ef_construction=24, ef_search=16)
    path, other_path = tmp_path / "graph.hnsw", tmp_path / "same.hnsw"
    for graph in (index, same):
        for node, vector in enumerate(vectors[:70]):
            graph.insert(node, vector)
        graph.delete(5)
    index.save(path)
    same.save(other_path)
    assert path.read_bytes() == other_path.read_bytes()

    loaded = HNSW.load(path)
    assert len(loaded) == 69
    for query in vectors[70:]:
        assert loaded.search(query, 10) == index.search(query, 10)
    for graph in (index, loaded):
        for node, vector in enumerate(vectors[70:], 70):
            graph.insert(node, vector)
    index.save(path)
    loaded.save(other_path)
    assert path.read_bytes() == other_path.read_bytes()


@pytest.mark.parametrize("damage", ["header", "version", "checksum", "truncated", "appended"])
def test_corrupt_file(tmp_path, damage):
    path = tmp_path / "graph.hnsw"
    index = HNSW(2)
    index.insert(1, [1, 2])
    index.save(path)
    data = bytearray(path.read_bytes())
    if damage == "truncated":
        data.pop()
    elif damage == "appended":
        data.append(0)
    else:
        data[{"header": 0, "version": 9, "checksum": -1}[damage]] ^= 1
    path.write_bytes(data)
    with pytest.raises(CorruptionError):
        HNSW.load(path)


def test_tombstones_and_rebuild(tmp_path):
    index = HNSW(1, metric="l2", M=2, seed=4)
    for node in range(12):
        index.insert(node, [node])
    # Tombstone the entry point too, so search must traverse a deleted node.
    deleted = set(range(10)) | {index._entry}
    for node in deleted:
        assert index.delete(node)
        assert not index.delete(node)
    assert not index.delete(20)
    live = set(range(12)) - deleted
    path = tmp_path / "graph.hnsw"
    index.save(path)
    index = HNSW.load(path)
    assert {node for node, _ in index.search([0], 12)} == live
    with pytest.raises(ValueError, match="duplicate"):
        index.insert(0, [0])
    index.rebuild()
    assert {node for node, _ in index.search([0], 12)} == live
    index.insert(0, [0])
    assert index.search([0], 1) == [(0, 0)]
    for node in live | {0}:
        index.delete(node)
    assert index.search([0], 1) == []
    index.rebuild()
    index.save(path)
    assert len(HNSW.load(path)) == 0


def test_neighbor_selection():
    index = HNSW(2, metric="l2", M=2)
    for node, vector in enumerate([[1, 0], [2, 0], [-3, 0], [4, 0]]):
        index.insert(node, vector)
    candidates = [(1, 0), (4, 1), (9, 2)]
    assert index._select(candidates, 2) == [0, 2]
    assert set(index._select(candidates, 3)) == {0, 1, 2}
    index.keep_pruned_connections = False
    assert index._select(candidates, 3) == [0, 2]
    index.keep_pruned_connections = True
    assert index._select([*candidates, (16, 3)], 3) == [0, 2, 1]


@pytest.mark.parametrize("options", [
    {"dim": 0}, {"dim": 1.5}, {"metric": "dot"}, {"M": 1}, {"M": True},
    {"ef_construction": 15}, {"ef_search": 0}, {"seed": -1},
    {"keep_pruned_connections": 1},
])
def test_invalid_options(options):
    with pytest.raises(ValueError):
        HNSW(**({"dim": 2} | options))


def test_invalid_vectors_and_arguments():
    index = HNSW(2)
    for vector in ([1], [[1, 2]], [1, np.nan], [np.inf, 1], [0, 0]):
        with pytest.raises(ValueError):
            index.insert(1, vector)
        with pytest.raises(ValueError):
            index.search(vector, 1)
    with pytest.raises(ValueError):
        index.insert(True, [1, 2])
    with pytest.raises(ValueError):
        index.search([1, 2], 0)
    with pytest.raises(ValueError):
        index.search([1, 2], 1, ef_search=-1)
    assert len(index) == 0
