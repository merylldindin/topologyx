import warnings
from collections.abc import Mapping
from contextlib import suppress
from enum import Enum
from operator import index as require_integer
from typing import Any

import numpy as np
from scipy.linalg import LinAlgError, svd
from scipy.stats import gaussian_kde as kde
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.decomposition import PCA
from sklearn.neighbors import KDTree

from topologyx.clustering.hierarchy import PeakHierarchy, merge_peaks
from topologyx.clustering.unionfind import UnionFind
from topologyx.clustering.utils import plot_clusters, plot_density, plot_persistence
from topologyx.trees import OwnedSimplexTree

EXTREME_SLACK = 4
NEGLIGIBLE_SHARE = 1e-6
PROFILE_BLOCK = 1 << 20
ROUNDING_STEPS = 64


def _require_plottable_columns(points: np.ndarray) -> None:
    if points.shape[1] < 2:
        raise ValueError("visualize needs data with at least two columns")


def _reject_missing_density(density: Any) -> None:
    values = np.ma.asarray(density, dtype=float)

    if np.ma.count(values) == 0 or np.isnan(values).any():
        raise ValueError("the density must have an unmasked value and no NaN values")


def _reject_undefined_density(density: Any) -> None:
    if np.ma.is_masked(density):
        raise ValueError("the estimated density must not contain masked values")

    _reject_missing_density(density)


def _decompose_rows(centered: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with suppress(LinAlgError):
        rows, spreads, axes = svd(centered, full_matrices=False)

        if np.allclose(rows.T @ rows, np.eye(rows.shape[1])):
            return rows, spreads, axes

    return svd(centered, full_matrices=False, lapack_driver="gesvd")


def _whiten_rows(points: np.ndarray) -> np.ndarray:
    spans = np.ptp(points, axis=0)
    spans[spans == 0] = 1
    epsilon = np.finfo(float).eps
    rounding = ROUNDING_STEPS * epsilon * np.abs(points).max(axis=0) / spans
    centered = (points - points[0]) / spans
    centered -= centered.mean(axis=0)
    rows, spreads, axes = _decompose_rows(centered)
    noise = np.sqrt(len(points)) * np.linalg.norm(axes * rounding, axis=1)
    faintest, faint = np.sqrt([NEGLIGIBLE_SHARE * epsilon, epsilon]) * spreads[0]

    return rows[:, spreads >= np.clip(noise, faintest, faint)]


def _sort_distances(block: np.ndarray, rows: np.ndarray) -> np.ndarray:
    squares = (
        np.sum(block**2, axis=1)[:, None] + np.sum(rows**2, axis=1) - 2 * block @ rows.T
    )

    kind = "stable" if rows.shape[1] == 2 else "quicksort"

    return np.sort(np.sqrt(np.maximum(squares, 0)), axis=1, kind=kind)


@np.errstate(under="ignore")
def _scale_estimate(kernel_density: kde, points: np.ndarray) -> np.ndarray:
    logarithms = kernel_density.logpdf(points.T)

    return np.exp(logarithms - np.max(logarithms))


def _estimate_overflows(
    kernel_density: kde, points: np.ndarray, density: np.ndarray
) -> bool:
    if not np.isfinite(density).all():
        return True

    if np.any(density):
        return False

    return np.max(kernel_density.logpdf(points.T)) > np.log(np.finfo(float).max)


def _allow_underflow(density: np.ndarray) -> float:
    return len(density) * np.finfo(float).smallest_subnormal / np.max(density)


def _match_extremes(density: np.ndarray, points: np.ndarray) -> bool:
    extremes = points[[np.argmax(density), np.argmin(density)]]
    ends = kde(points.T).logpdf(extremes.T)
    lowest, highest = float(np.min(density)), float(np.max(density))

    return bool(
        np.isclose(
            lowest / highest,
            np.exp(ends[1] - ends[0]),
            rtol=EXTREME_SLACK * NEGLIGIBLE_SHARE,
            atol=EXTREME_SLACK * _allow_underflow(density),
        )
    )


def _match_estimate(density: np.ndarray, points: np.ndarray) -> bool:
    return np.allclose(
        density / np.max(density),
        _scale_estimate(kde(points.T), points),
        rtol=NEGLIGIBLE_SHARE,
        atol=_allow_underflow(density),
    )


class ClusterStructure(Enum):
    ANISOTROPY = "anisotropy"
    BLOBS = "blobs"
    CIRCLES = "circles"
    MOONS = "moons"
    RANDOM = "random"
    VARIANCES = "variances"


class ClusterGenerator:
    def __init__(
        self,
        structure: ClusterStructure = ClusterStructure.BLOBS,
        n_samples: int = 1500,
        randomize: int = 42,
    ) -> None:
        self.structure = structure
        self.n_samples = n_samples
        self.randomize = randomize

    def generate(self) -> tuple[np.ndarray, np.ndarray | None]:
        match self.structure:
            case ClusterStructure.ANISOTROPY:
                x, y = make_blobs(n_samples=self.n_samples, random_state=self.randomize)
                offset = [[0.60834549, -0.63667341], [-0.40887718, 0.85253229]]

                return (np.dot(x, offset), y)

            case ClusterStructure.VARIANCES:
                return make_blobs(
                    n_samples=self.n_samples,
                    cluster_std=[1.0, 2.5, 0.5],
                    random_state=self.randomize,
                )

            case ClusterStructure.CIRCLES:
                return make_circles(n_samples=self.n_samples, factor=0.5, noise=0.05)

            case ClusterStructure.MOONS:
                return make_moons(n_samples=self.n_samples, noise=0.05)

            case ClusterStructure.RANDOM:
                generator = np.random.default_rng(seed=self.randomize)

                return generator.random((self.n_samples, 2)), None

            case _:
                return make_blobs(n_samples=self.n_samples, random_state=self.randomize)


class TomatoClustering:
    def __init__(self, x: np.ndarray, y: np.ndarray | None = None) -> None:
        self.x = x
        self.y = y

        self.x_plan = PCA(n_components=2).fit_transform(x) if x.shape[1] > 2 else x

        self.estimate_clusters()

    def estimate_density(self, n_bins: int = 100, visualize: bool = False) -> Any:
        if visualize:
            _require_plottable_columns(self.x_plan)

        kernel_density = kde(self.x.T)
        vector_density = kernel_density(np.vstack(([*self.x.T])))

        if _estimate_overflows(kernel_density, self.x, vector_density):
            vector_density = _scale_estimate(kernel_density, self.x)
            warnings.warn(
                "the density overflowed and is scaled to a maximum of 1, "
                "the scale an absolute tau is compared with",
                stacklevel=2,
            )

        if visualize:
            plot_density(self.x_plan, n_bins, vector_density)

        return vector_density

    def estimate_clusters(self, n_neighbors: int = 6, visualize: bool = False) -> None:
        previous = vars(self).copy()

        try:
            self._replace_estimate(n_neighbors, visualize)
        except BaseException:
            vars(self).clear()
            vars(self).update(previous)
            raise

    def _replace_estimate(self, n_neighbors: int, visualize: bool) -> None:
        self.kd_tree = KDTree(self.x, metric="euclidean")
        neighbors_by_row = self._list_neighbors(n_neighbors)
        self.n_neighbors = n_neighbors
        self.density = self.estimate_density(visualize=visualize)
        _reject_undefined_density(self.density)
        self.simplex = OwnedSimplexTree()

        for index, neighbors in enumerate(neighbors_by_row):
            self.simplex.insert([index], filtration=-self.density[index])

            for neighbor in neighbors:
                self.simplex.insert(
                    [index, neighbor],
                    filtration=max(-self.density[index], -self.density[neighbor]),
                )

        self.simplex.persistence()

        if visualize:
            plot_persistence(self.simplex.persistence())

    def _list_neighbors(self, n_neighbors: int) -> list[set[int]]:
        if require_integer(n_neighbors) < 1:
            raise ValueError("n_neighbors must be at least 1")

        n_samples = len(self.x)
        rows = self.kd_tree.query(
            self.x, min(n_neighbors, n_samples), return_distance=False
        )
        neighbors: list[set[int]] = [set() for _ in range(n_samples)]

        for index, row in enumerate(rows):
            for neighbor in row[row != index][: n_neighbors - 1].tolist():
                neighbors[index].add(neighbor)
                neighbors[neighbor].add(index)

        return neighbors

    def define_clusters(
        self,
        vertexes: np.ndarray,
        n_simplexes: Mapping[int, Any],
        n_neighbors: int,
        tau: float = 1e-2,
    ) -> UnionFind:
        return merge_peaks(
            vertexes.tolist(),
            {
                vertex: np.asarray(density).item()
                for vertex, density in n_simplexes.items()
            },
            self._list_neighbors(n_neighbors),
            lambda _, prominence: prominence < tau,
        ).union_find

    def _merge_all_peaks(self, vertexes: list[int], n_neighbors: int) -> PeakHierarchy:
        return merge_peaks(
            vertexes, self.density, self._list_neighbors(n_neighbors), lambda *_: True
        )

    def _widen_neighbors(
        self, vertexes: list[int], n_neighbors: int, n_clusters: int
    ) -> int:
        def is_connected(candidate: int) -> bool:
            hierarchy = self._merge_all_peaks(vertexes, candidate)
            return hierarchy.count_components() <= n_clusters

        lower, upper = n_neighbors, min(2 * n_neighbors, len(self.x))

        while not is_connected(upper):
            lower, upper = upper, min(2 * upper, len(self.x))

        while upper - lower > 1:
            middle = (lower + upper) // 2
            lower, upper = (lower, middle) if is_connected(middle) else (middle, upper)

        return upper

    def _select_peaks(
        self,
        vertexes: list[int],
        n_clusters: int,
        n_neighbors: int,
        widen_neighbors: bool,
    ) -> tuple[set[int], int]:
        if not 1 <= require_integer(n_clusters) <= len(self.x):
            raise ValueError("n_clusters must be between 1 and the number of samples")

        hierarchy = self._merge_all_peaks(vertexes, n_neighbors)
        n_components = hierarchy.count_components()

        if n_components > n_clusters:
            if not widen_neighbors:
                raise ValueError(
                    f"The neighbor graph has {n_components} components, more than "
                    f"n_clusters={n_clusters}: raise n_neighbors or set "
                    "widen_neighbors=True"
                )

            n_neighbors = self._widen_neighbors(vertexes, n_neighbors, n_clusters)
            hierarchy = self._merge_all_peaks(vertexes, n_neighbors)
            warnings.warn(
                f"n_neighbors widened to {n_neighbors} to reach n_clusters={n_clusters}",
                stacklevel=3,
            )

        prominences = hierarchy.prominences

        if len(prominences) < n_clusters:
            raise ValueError(
                f"n_clusters={n_clusters} exceeds the number of density peaks "
                f"({len(prominences)}) found with n_neighbors={n_neighbors}"
            )

        peaks = sorted(prominences, key=lambda peak: -prominences[peak])

        return set(peaks[:n_clusters]), n_neighbors

    @np.errstate(divide="ignore", invalid="ignore", under="ignore")
    def _has_constant_density(self) -> bool:
        if type(self).estimate_density is not TomatoClustering.estimate_density:
            return False

        n_samples, n_columns = self.x.shape

        is_flat = np.ptp(self.density) <= NEGLIGIBLE_SHARE * np.abs(self.density).max()

        varies_below_zero = np.min(self.density) < 0 < np.ptp(self.density)

        if n_samples <= n_columns + 1 or varies_below_zero:
            return False

        if not (is_flat or _match_extremes(self.density, self.x)):
            return False

        if not self._has_even_spacing():
            return False

        return bool(is_flat) or _match_estimate(self.density, self.x)

    def _has_even_spacing(self) -> bool:
        rows = _whiten_rows(np.asarray(self.x, dtype=float))
        radii = np.linalg.norm(rows, axis=1)
        tolerance = NEGLIGIBLE_SHARE * np.linalg.norm(rows - rows[0], axis=1).max()

        if np.ptp(radii) > tolerance:
            return False

        n_samples = len(rows)
        lowest = np.full(n_samples, np.inf)
        highest = np.full(n_samples, -np.inf)
        n_blocks = min(n_samples, -(-(n_samples**2) // PROFILE_BLOCK))
        middle = np.quantile(np.asarray(self.density), 0.5, method="nearest")
        deviations = np.abs(self.density - middle)
        outliers_first = rows[np.argsort(-deviations)]
        by_angle = rows[np.argsort(np.arctan2(rows[:, 0], rows[:, -1]))]

        for block in np.array_split(outliers_first, n_blocks):
            profiles = _sort_distances(block, by_angle)
            lowest = np.minimum(lowest, profiles.min(axis=0))
            highest = np.maximum(highest, profiles.max(axis=0))

            if np.max(highest - lowest) > tolerance:
                return False

        return True

    def _scale_threshold(self, tau_ratio: float) -> float:
        if tau_ratio > 0 and self._has_constant_density():
            return np.inf

        return tau_ratio * np.ptp(self.density)

    def fit_predict(
        self,
        n_clusters: int | None = None,
        tau: float | None = None,
        n_neighbors: int | None = None,
        visualize: bool = False,
        *,
        tau_ratio: float = 0.2,
        widen_neighbors: bool = True,
    ) -> np.ndarray:
        if visualize:
            _require_plottable_columns(self.x)

        _reject_missing_density(self.density)
        vertexes = np.argsort(-self.density, kind="stable").tolist()
        n_neighbors = require_integer(
            self.n_neighbors if n_neighbors is None else n_neighbors
        )

        if n_clusters is None:
            threshold = self._scale_threshold(tau_ratio) if tau is None else tau

            def is_merged(_: int, prominence: float) -> bool:
                return prominence < threshold

        else:
            if tau is not None:
                warnings.warn("tau is ignored when n_clusters is set", stacklevel=2)

            kept_peaks, n_neighbors = self._select_peaks(
                vertexes, n_clusters, n_neighbors, widen_neighbors
            )

            def is_merged(peak: int, _: float) -> bool:
                return peak not in kept_peaks

        hierarchy = merge_peaks(
            vertexes,
            self.density,
            self._list_neighbors(n_neighbors),
            is_merged,
        )
        vertex_peaks = np.asarray(
            [hierarchy.find_peak(vertex) for vertex in range(len(self.x))]
        )

        self.fitted_neighbors = n_neighbors
        self.centroids = [
            vertex for vertex in vertexes if vertex_peaks[vertex] == vertex
        ]
        self.clusters = [
            np.nonzero(vertex_peaks == centroid)[0] for centroid in self.centroids
        ]
        labels = np.empty(len(self.x), dtype=int)

        for label, cluster in enumerate(self.clusters):
            labels[cluster] = label

        if visualize:
            plot_clusters(self.x, self.clusters, self.centroids)

        return labels
