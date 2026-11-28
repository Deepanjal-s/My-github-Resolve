"""In-memory hierarchical navigable small-world graph."""

import hashlib
import heapq
import json
import math
from numbers import Integral
import os
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile

import numpy as np


_HEADER = struct.Struct(">8sHQ32s")
_MAGIC = b"HNSWIDX\0"
_VERSION = 1


class CorruptionError(ValueError):
    """The index file has an invalid header, checksum, or graph."""


def _integer(name, value, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _item_id(value):
    if isinstance(value, str):
        return value
    if isinstance(value, Integral) and not isinstance(value, bool):
        return int(value)
    raise ValueError("item IDs must be integers or strings")


class HNSW:
    """A mutable vector index with caller-supplied integer or string IDs."""

    def __init__(
        self, dim, *, metric="cosine", M=16, ef_construction=100,
        ef_search=128, seed=0, keep_pruned_connections=True,
    ):
        self.dim = _integer("dim", dim, 1)
        self.M = _integer("M", M, 2)
        self.ef_construction = _integer("ef_construction", ef_construction, self.M)
        self.ef_search = _integer("ef_search", ef_search, 1)
        self.seed = _integer("seed", seed, 0)
        if metric not in ("cosine", "l2"):
            raise ValueError("metric must be 'cosine' or 'l2'")
        if not isinstance(keep_pruned_connections, bool):
            raise ValueError("keep_pruned_connections must be a bool")
        self.metric = metric
        self.keep_pruned_connections = keep_pruned_connections
        self.mL = 1 / math.log(self.M)
        self._rng = np.random.default_rng(self.seed)
        self._vectors = np.empty((0, self.dim))
        self._ids = []
        self._slots = {}
        self._links = []  # Indexed by insertion slot, then by layer.
        self._deleted = set()
        self._entry = None

    def __len__(self):
        return len(self._ids) - len(self._deleted)

    def _prepare(self, vector):
        vector = np.asarray(vector, dtype=np.float64)
        if vector.shape != (self.dim,) or not np.isfinite(vector).all():
            raise ValueError(f"expected a finite vector of shape ({self.dim},)")
        scale = np.max(np.abs(vector))
        if self.metric == "cosine":
            if scale == 0:
                raise ValueError("cosine distance requires a nonzero vector")
            vector = vector / scale
            return vector / np.linalg.norm(vector)
        if scale > math.sqrt(np.finfo(np.float64).max / self.dim) / 4:
            raise ValueError("vector magnitude is too large for squared L2")
        return vector

    def _distances(self, query, vectors):
        if self.metric == "cosine":
            similarity = np.einsum("ij,j->i", vectors, query)
            return 1 - np.clip(similarity, -1, 1)
        delta = vectors - query
        return np.einsum("ij,ij->i", delta, delta)

    def _search_layer(self, query, entries, ef, layer, *, live_only=False):
        visited = set(entries)
        candidates = list(zip(self._distances(query, self._vectors[entries]).tolist(), entries))
        best = [(-dist, -slot) for dist, slot in candidates
                if not live_only or slot not in self._deleted]
        heapq.heapify(candidates)
        heapq.heapify(best)
        while candidates:
            dist, slot = heapq.heappop(candidates)
            if len(best) >= ef and (dist, slot) > (-best[0][0], -best[0][1]):
                break
            unseen = [other for other in self._links[slot][layer] if other not in visited]
            if not unseen:
                continue
            visited.update(unseen)
            distances = self._distances(query, self._vectors[unseen]).tolist()
            for other_dist, other in zip(distances, unseen):
                if len(best) < ef or (other_dist, other) < (-best[0][0], -best[0][1]):
                    heapq.heappush(candidates, (other_dist, other))
                    if not live_only or other not in self._deleted:
                        heapq.heappush(best, (-other_dist, -other))
                        if len(best) > ef:
                            heapq.heappop(best)
        return sorted((-dist, -slot) for dist, slot in best)

    def _select(self, candidates, limit):
        """Algorithm 4 with extendCandidates disabled."""
        if self.keep_pruned_connections and len(candidates) <= limit:
            return [slot for _, slot in candidates]
        distances, slots = zip(*candidates)
        distances = np.asarray(distances)
        vectors = self._vectors[list(slots)]
        eligible = np.ones(len(slots), dtype=bool)
        selected = []
        for offset, slot in enumerate(slots):
            if eligible[offset]:
                selected.append(slot)
                if len(selected) == limit:
                    return selected
                remaining = slice(offset + 1, None)
                eligible[remaining] &= (
                    distances[remaining] < self._distances(vectors[offset], vectors[remaining])
                )
        if self.keep_pruned_connections:
            pruned = [slot for slot, keep in zip(slots, eligible) if not keep]
            selected.extend(pruned[:limit - len(selected)])
        return selected

    def insert(self, item_id, vector):
        """Insert a new ID. A tombstoned ID can be reused after rebuild."""
        item_id = _item_id(item_id)
        if item_id in self._slots:
            raise ValueError(f"duplicate item ID: {item_id!r}")
        self._insert(item_id, self._prepare(vector))

    def _insert(self, item_id, vector):
        # 1 - U gives a sample in (0, 1], so log is defined even at U = 0.
        level = int(-math.log1p(-self._rng.random()) * self.mL)
        slot = len(self._ids)
        if slot == len(self._vectors):
            grown = np.empty((max(16, slot * 2), self.dim))
            grown[:slot] = self._vectors
            self._vectors = grown
        self._vectors[slot] = vector
        self._slots[item_id] = slot
        self._ids.append(item_id)
        self._links.append([[] for _ in range(level + 1)])
        if self._entry is None:
            self._entry = slot
            return

        top = len(self._links[self._entry]) - 1
        entries = [self._entry]
        for layer in range(top, -1, -1):
            ef = 1 if layer > level else self.ef_construction
            candidates = self._search_layer(vector, entries, ef, layer)
            entries = [other for _, other in candidates]
            if layer > level:
                continue
            neighbors = self._select(candidates, self.M)
            self._links[slot][layer] = neighbors
            limit = 2 * self.M if layer == 0 else self.M
            for other in neighbors:
                links = self._links[other][layer]
                links.append(slot)
                if len(links) > limit:
                    distances = self._distances(self._vectors[other], self._vectors[links])
                    self._links[other][layer] = self._select(
                        sorted(zip(distances.tolist(), links)), limit
                    )
        if level > top:
            self._entry = slot

    def search(self, query, k, *, ef_search=None):
        """Return up to k (ID, distance) pairs ordered by distance."""
        k = _integer("k", k, 1)
        ef = _integer("ef_search", self.ef_search if ef_search is None else ef_search, 1)
        query = self._prepare(query)
        if not len(self):
            return []
        entries = [self._entry]
        for layer in range(len(self._links[self._entry]) - 1, 0, -1):
            entries = [self._search_layer(query, entries, 1, layer)[0][1]]
        best = self._search_layer(query, entries, max(ef, k), 0, live_only=True)[:k]
        if self.metric == "l2":
            return [(self._ids[slot], math.sqrt(dist)) for dist, slot in best]
        return [(self._ids[slot], dist) for dist, slot in best]

    def delete(self, item_id):
        """Tombstone an ID and return whether it was live."""
        slot = self._slots.get(_item_id(item_id))
        if slot is None or slot in self._deleted:
            return False
        self._deleted.add(slot)
        return True

    def _options(self):
        return dict(
            dim=self.dim, metric=self.metric, M=self.M, ef_search=self.ef_search,
            ef_construction=self.ef_construction, seed=self.seed,
            keep_pruned_connections=self.keep_pruned_connections,
        )

    def rebuild(self):
        """Reinsert live vectors in their original order and release tombstones."""
        fresh = HNSW(**self._options())
        for slot, item_id in enumerate(self._ids):
            if slot not in self._deleted:
                fresh._insert(item_id, self._vectors[slot])
        self.__dict__.update(fresh.__dict__)

    def save(self, path):
        """Atomically replace path with a versioned, checksummed snapshot."""
        payload = json.dumps(
            dict(options=self._options(), ids=self._ids, links=self._links,
                 vectors=self._vectors[:len(self._ids)].tolist(), entry=self._entry,
                 deleted=sorted(self._deleted), rng=self._rng.bit_generator.state),
            separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")
        header = _HEADER.pack(_MAGIC, _VERSION, len(payload), hashlib.sha256(payload).digest())
        path = Path(path)
        with NamedTemporaryFile(dir=path.parent, delete=False) as out:
            temporary = Path(out.name)
            try:
                out.write(header)
                out.write(payload)
                out.flush()
                os.fsync(out.fileno())
                out.close()
                os.replace(temporary, path)
            finally:
                out.close()
                temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        """Load a snapshot and restore its graph and level sampler."""
        with Path(path).open("rb") as file:
            header = file.read(_HEADER.size)
            if len(header) != _HEADER.size:
                raise CorruptionError("truncated HNSW header")
            magic, version, size, digest = _HEADER.unpack(header)
            if magic != _MAGIC or version != _VERSION:
                raise CorruptionError("unrecognized HNSW format or version")
            payload = file.read()
        if len(payload) != size or hashlib.sha256(payload).digest() != digest:
            raise CorruptionError("HNSW payload length or checksum mismatch")
        try:
            snapshot = json.loads(payload)
            index = cls(**snapshot["options"])
            index._restore(snapshot)
        except (TypeError, ValueError, KeyError, IndexError, OverflowError, RecursionError) as exc:
            raise CorruptionError("invalid HNSW snapshot") from exc
        return index

    def _restore(self, snapshot):
        ids = [_item_id(item_id) for item_id in snapshot["ids"]]
        count = len(ids)
        if len(set(ids)) != count:
            raise ValueError("duplicate IDs")
        if len(snapshot["vectors"]) != count:
            raise ValueError("invalid vector count")
        vectors = np.empty((count, self.dim))
        for slot, row in enumerate(snapshot["vectors"]):
            prepared = self._prepare(row)
            if self.metric == "cosine" and not np.allclose(prepared, row, rtol=1e-12, atol=0):
                raise ValueError("unnormalized cosine vector")
            vectors[slot] = row  # Retain the exact saved values.
        links = snapshot["links"]
        if len(links) != count or any(not isinstance(row, list) or not row for row in links):
            raise ValueError("invalid graph layers")
        for slot, layers in enumerate(links):
            for layer, neighbors in enumerate(layers):
                limit = self.M if layer else 2 * self.M
                if (not isinstance(neighbors, list) or len(neighbors) > limit
                        or len(set(neighbors)) != len(neighbors)):
                    raise ValueError("invalid graph degree")
                for other in neighbors:
                    if not 0 <= _integer("neighbor", other, 0) < count:
                        raise ValueError("invalid neighbor slot")
                    if other == slot or len(links[other]) <= layer:
                        raise ValueError("invalid neighbor layer")
        entry = snapshot["entry"]
        if count:
            entry = _integer("entry", entry, 0)
            if entry >= count or len(links[entry]) != max(map(len, links)):
                raise ValueError("invalid entry point")
        elif entry is not None:
            raise ValueError("invalid empty entry point")
        deleted = {_integer("tombstone", slot, 0) for slot in snapshot["deleted"]}
        if any(slot >= count for slot in deleted):
            raise ValueError("invalid tombstone slot")
        self._rng.bit_generator.state = snapshot["rng"]
        self._ids = ids
        self._slots = {item_id: slot for slot, item_id in enumerate(ids)}
        self._vectors = vectors
        self._links = links
        self._entry = entry
        self._deleted = deleted
