import numpy as np
import pytest

from topologyx.filtrations import Filtration, FiltrationType


@pytest.fixture
def point_cloud() -> np.ndarray:
    return np.random.default_rng(seed=0).normal(size=(40, 2))


def test_dtm_filtration_keeps_segment_values_and_monotonicity(
    point_cloud: np.ndarray,
) -> None:
    filtration = Filtration(point_cloud)

    simplex = filtration.apply_dtm_filtration(n_neighbors=5, n_divisions=5)
    values = {tuple(vertexes): value for vertexes, value in simplex.get_filtration()}
    segments = [vertexes for vertexes in values if len(vertexes) == 2]
    triangles = [vertexes for vertexes in values if len(vertexes) == 3]

    assert len(triangles) > 0
    for i, j in segments:
        assert values[(i, j)] == pytest.approx(
            filtration.compute_segment_maximum_density(
                point_cloud[i], point_cloud[j], n_divisions=5, n_neighbors=5
            )
        )
    for i, j, k in triangles:
        faces = [values[(i, j)], values[(i, k)], values[(j, k)]]
        assert values[(i, j, k)] >= max(faces)


@pytest.mark.parametrize("dimension", [0, 1])
def test_dtm_persistence_diagram_has_ordered_intervals(
    point_cloud: np.ndarray, dimension: int
) -> None:
    filtration = Filtration(point_cloud)

    filtration.build_persistence_diagram(FiltrationType.DTM, dimension)

    assert filtration.diagram.ndim == 2
    assert np.all(filtration.diagram[:, 0] <= filtration.diagram[:, 1])


def test_one_dimensional_filtration_without_alpha_complex() -> None:
    filtration = Filtration(np.array([[0.0], [2.0], [1.0], [3.0]]), use_alpha=False)

    filtration.build_persistence_diagram()

    np.testing.assert_allclose(filtration.diagram, [[1.0, 2.0]])
