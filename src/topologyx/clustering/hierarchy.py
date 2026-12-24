from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from topologyx.clustering.unionfind import UnionFind


@dataclass
class PeakHierarchy:
    union_find: UnionFind = field(default_factory=UnionFind)
    root_peaks: dict[int, int] = field(default_factory=dict)
    prominences: dict[int, float] = field(default_factory=dict)

    def find_peak(self, vertex: int) -> int:
        return self.root_peaks[self.union_find.find(vertex)]

    def count_components(self) -> int:
        return sum(np.isinf(value) for value in self.prominences.values())


def merge_peaks(
    vertexes: Sequence[int],
    densities: Mapping[int, Any] | np.ndarray,
    neighbors: Sequence[set[int]],
    is_merged: Callable[[int, float], bool],
) -> PeakHierarchy:
    hierarchy = PeakHierarchy()
    union_find, root_peaks = hierarchy.union_find, hierarchy.root_peaks
    ranks = {vertex: rank for rank, vertex in enumerate(vertexes)}

    for vertex in vertexes:
        denser_neighbors = sorted(
            (
                item
                for item in neighbors[vertex]
                if ranks.get(item, np.inf) < ranks[vertex]
            ),
            key=ranks.__getitem__,
        )

        if not denser_neighbors:
            union_find.insert_objects([vertex])
            root_peaks[vertex] = vertex
            hierarchy.prominences[vertex] = np.inf
            continue

        root = union_find.find(denser_neighbors[0])
        union_find.union(root, vertex)

        for neighbor in denser_neighbors[1:]:
            other = union_find.find(neighbor)

            if other == root:
                continue

            higher_peak, lower_peak = sorted(
                (root_peaks[root], root_peaks[other]), key=ranks.__getitem__
            )
            prominence = float(densities[lower_peak] - densities[vertex])

            if is_merged(lower_peak, prominence):
                union_find.union(root, other)
                root = union_find.find(root)
                root_peaks[root] = higher_peak
                hierarchy.prominences[lower_peak] = prominence

    for vertex in vertexes:
        union_find.find(vertex)

    return hierarchy
