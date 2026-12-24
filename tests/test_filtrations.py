from typing import Any

import numpy as np
import pytest

from topologyx.filtrations import Filtration, FiltrationType, Levels
from topologyx.filtrations.utils import build_betti_curve

HEXAGON = np.array([[0, 0], [10, 0], [0, 10], [10, 10], [5, 14], [14, 5]])


@pytest.fixture
def point_cloud() -> np.ndarray:
    return np.random.default_rng(seed=0).normal(size=(40, 2))


def sample_barycentric_grid(corners: np.ndarray, n_divisions: int) -> np.ndarray:
    axes = np.meshgrid(*[np.arange(n_divisions + 1)] * len(corners))
    weights = np.stack(axes, axis=-1).reshape(-1, len(corners))
    return weights[weights.sum(axis=1) == n_divisions] @ corners / n_divisions


def measure_distance(
    cloud: np.ndarray, samples: np.ndarray, n_neighbors: int
) -> np.ndarray:
    squares = np.square(samples[:, None, :] - cloud[None, :, :]).sum(axis=2)
    return np.sqrt(np.sort(squares, axis=1)[:, :n_neighbors].mean(axis=1))


@pytest.mark.parametrize("seed", [0, 3])
@pytest.mark.parametrize("n_divisions", [1, 2, 3, 5])
def test_dtm_filtration_matches_brute_force(seed: int, n_divisions: int) -> None:
    point_cloud = np.random.default_rng(seed).normal(size=(40, 2))
    simplex = Filtration(point_cloud).apply_dtm_filtration(5, n_divisions)
    values = list(simplex.get_filtration())

    assert {len(vertexes) for vertexes, _ in values} == {1, 2, 3}
    for vertexes, value in values:
        samples = sample_barycentric_grid(point_cloud[vertexes], n_divisions)
        expected = measure_distance(point_cloud, samples, 5).max()
        assert value == pytest.approx(expected)


def test_dtm_diagram_keeps_its_features(point_cloud: np.ndarray) -> None:
    filtration = Filtration(point_cloud)

    filtration.build_persistence_diagram(FiltrationType.DTM, dimension=1)

    np.testing.assert_allclose(
        filtration.diagram, [[0.429075, 0.440523], [0.571254, 0.571350]], atol=1e-6
    )


def test_dtm_filtration_rejects_fractional_divisions() -> None:
    n_divisions: Any = 2.5

    for distance in (6.0, 1000.0):
        filtration = Filtration(np.array([[0.0], [distance]]))
        with pytest.raises(TypeError):
            filtration.apply_dtm_filtration(n_neighbors=1, n_divisions=n_divisions)


def test_dtm_triangle_samples_its_centroid() -> None:
    filtration = Filtration(np.array([[0.0, 0.0], [6.0, 0.0], [3.0, 6.0]]))

    simplex = filtration.apply_dtm_filtration(n_neighbors=1, n_divisions=3)
    values = {tuple(vertexes): value for vertexes, value in simplex.get_filtration()}

    assert values[(0, 1, 2)] == pytest.approx(np.sqrt(13))


@pytest.mark.parametrize(("seed", "offset"), [(0, 1000), (2, 0), (3, 0), (4, 0)])
def test_dtm_diagram_has_no_rounding_intervals(seed: int, offset: int) -> None:
    cloud = np.random.default_rng(seed).normal(size=(40, 2))
    filtration = Filtration(cloud + offset)

    filtration.build_persistence_diagram(FiltrationType.DTM, dimension=1)

    lifetimes = filtration.diagram[:, 1] - filtration.diagram[:, 0]
    assert np.all(lifetimes > 1e-6)


@pytest.mark.parametrize(
    ("dtype", "offset"), [("int16", 20000), ("uint8", 60), ("float32", 60)]
)
def test_dtm_filtration_is_independent_of_input_type(dtype: str, offset: int) -> None:
    cloud = HEXAGON + offset

    narrow = Filtration(cloud.astype(dtype)).apply_dtm_filtration()
    wide = Filtration(cloud.astype("float64")).apply_dtm_filtration()

    assert list(narrow.get_filtration()) == list(wide.get_filtration())


@pytest.mark.parametrize(("n_neighbors", "n_divisions"), [(0, 5), (5, 0), (5, -1)])
def test_dtm_filtration_rejects_nonpositive_parameters(
    point_cloud: np.ndarray, n_neighbors: int, n_divisions: int
) -> None:
    for cloud in (point_cloud, point_cloud * 1000):
        with pytest.raises(ValueError, match="must be at least 1"):
            Filtration(cloud).apply_dtm_filtration(n_neighbors, n_divisions)


@pytest.mark.parametrize("dtype", ["float64", "float32", "int64", "uint8"])
def test_one_dimensional_filtration_enters_edges_at_highest_endpoint(
    dtype: str,
) -> None:
    heights = [0, 2, 1, 3]
    filtration = Filtration(np.array(heights, dtype=dtype)[:, None], use_alpha=False)

    for vertexes, value in filtration.simplex.get_filtration():
        assert value == max(heights[vertex] for vertex in vertexes)
    filtration.build_persistence_diagram()
    np.testing.assert_allclose(filtration.diagram, [[1, 2]])


def test_one_dimensional_sublevel_diagram_ignores_direction() -> None:
    heights = np.array([[0.0], [0.0], [2.0], [1.0], [3.0]])
    forward = Filtration(heights, use_alpha=False)
    backward = Filtration(heights[::-1], use_alpha=False)

    forward.build_persistence_diagram(FiltrationType.SUBLEVEL)
    backward.build_persistence_diagram(FiltrationType.SUBLEVEL)

    np.testing.assert_allclose(forward.diagram, [[np.sqrt(14 / 5), 2]])
    np.testing.assert_allclose(backward.diagram, forward.diagram)


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_manual_filtration_accepts_lists_and_unsigned_integers(dimension: int) -> None:
    points = np.random.default_rng(seed=0).integers(0, 9, size=(12, dimension))
    expected = Filtration(points.astype("float64"), use_alpha=False)

    for vector in (points.tolist(), points.astype("uint8")):
        filtration = Filtration(vector, use_alpha=False)
        assert list(filtration.simplex.get_filtration()) == list(
            expected.simplex.get_filtration()
        )


@pytest.mark.parametrize("dimension", [2, 3])
def test_manual_filtration_orders_points_by_last_coordinate(dimension: int) -> None:
    points = np.random.default_rng(seed=0).normal(size=(12, dimension))
    highest = int(points[:, -1].argmax())

    simplex = Filtration(points, use_alpha=False).simplex
    vertexes, value = next(iter(simplex.get_filtration()))

    assert vertexes == [highest]
    assert value == -points[highest, -1]


def test_levels_enter_edges_at_highest_endpoint() -> None:
    serie = np.array([0.0, 2.0, 1.0, 3.0])
    levels = Levels(serie)

    for simplex, heights in (
        (levels.upper_simplex, serie),
        (levels.lower_simplex, -serie),
    ):
        for vertexes, value in simplex.get_filtration():
            assert value == max(heights[vertexes])


@pytest.mark.parametrize("dtype", ["float64", "uint8"])
@pytest.mark.parametrize("shape", [(4,), (4, 1)])
def test_levels_accept_a_single_column_and_unsigned_integers(
    dtype: str, shape: tuple[int, ...]
) -> None:
    serie = np.array([0, 2, 1, 3], dtype=dtype).reshape(shape)

    upper, lower = Levels(serie).build_persistence_diagram()

    np.testing.assert_allclose(upper, [[1, 2]])
    np.testing.assert_allclose(lower, [[-2, -1]])


def test_levels_reject_missing_values() -> None:
    with pytest.raises(ValueError, match="NaN"):
        Levels(np.array([0.0, np.nan, 1.0]))


def test_masked_values_are_rejected() -> None:
    serie = np.ma.masked_equal([0.0, 99.0, 1.0, 3.0], 99.0)

    with pytest.raises(ValueError, match="masked"):
        Levels(serie)
    for use_alpha in (True, False):
        with pytest.raises(ValueError, match="masked"):
            Filtration(serie[:, None], use_alpha=use_alpha)


def test_levels_accept_a_single_column_matrix() -> None:
    upper, _ = Levels(np.matrix([[0], [2], [1], [3]])).build_persistence_diagram()

    np.testing.assert_allclose(upper, [[1, 2]])


def test_descriptor_bounds_ignore_masked_intervals() -> None:
    diagram = np.ma.array(
        [[1.0, 3.0], [99.0, 100.0]], mask=[[False, False], [True, True]]
    )

    np.testing.assert_array_equal(
        build_betti_curve(diagram, n_points=5), [0, 1, 1, 1, 0]
    )


def test_levels_descriptors_keep_finite_features_beside_infinite_ones() -> None:
    levels = Levels(np.array([0, 2, 1, 3, 0, np.inf, 0, np.inf]))

    _, lower_curve = levels.betti_curves(n_points=5)
    _, lower_landscapes = levels.persistence_landscapes(n_points=5)

    np.testing.assert_array_equal(lower_curve, [1, 2, 3, 2, 0])
    assert np.isfinite(lower_landscapes).all()
    assert lower_landscapes.any()


def test_descriptors_accept_iterators_with_explicit_bounds() -> None:
    curve = build_betti_curve(iter([(1.0, 3.0)]), minimum=1, maximum=3, n_points=3)
    np.testing.assert_array_equal(curve, [0, 1, 0])


def test_empty_diagrams_keep_birth_and_death_columns() -> None:
    filtration = Filtration(np.arange(5.0)[:, None], use_alpha=False)
    filtration.build_persistence_diagram()
    upper, lower = Levels(np.arange(5.0)).build_persistence_diagram()

    for diagram in (filtration.diagram, upper, lower):
        assert diagram.shape == (0, 2)


def test_empty_diagram_gives_zero_descriptors() -> None:
    filtration = Filtration(np.arange(5.0)[:, None], use_alpha=False)

    filtration.build_persistence_diagram()

    np.testing.assert_array_equal(filtration.betti_curve(), np.zeros(100))
    np.testing.assert_array_equal(
        filtration.persistence_landscapes(), np.zeros((10, 100))
    )
    np.testing.assert_array_equal(filtration.persistence_image(), np.zeros((32, 32)))
