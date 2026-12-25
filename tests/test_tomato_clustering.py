from collections.abc import Callable
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from gudhi.clustering.tomato import Tomato
from scipy.linalg import LinAlgError, svd
from scipy.stats import gaussian_kde
from sklearn.datasets import make_blobs, make_circles, make_moons

from topologyx.clustering import TomatoClustering


def test_tomato_initialization(simple_2d_data: np.ndarray) -> None:
    tomato = TomatoClustering(simple_2d_data)

    assert tomato.x is not None
    assert tomato.x.shape == (8, 2)
    assert tomato.y is None
    assert hasattr(tomato, "simplex")
    assert hasattr(tomato, "kd_tree")


def test_tomato_initialization_with_labels(
    blobs_data: tuple[np.ndarray, np.ndarray],
) -> None:
    x, y = blobs_data

    tomato = TomatoClustering(x, y)

    assert tomato.y is not None
    assert len(tomato.y) == len(tomato.x)


def test_estimate_density(simple_2d_data: np.ndarray) -> None:
    tomato = TomatoClustering(simple_2d_data)

    density = tomato.estimate_density()

    assert density is not None
    assert len(density) == len(simple_2d_data)
    assert all(d > 0 for d in density)


def test_estimate_clusters_creates_simplex_tree(simple_2d_data: np.ndarray) -> None:
    tomato = TomatoClustering(simple_2d_data)

    tomato.estimate_clusters(n_neighbors=3)

    assert hasattr(tomato, "simplex")
    assert hasattr(tomato, "kd_tree")


def test_fit_predict_returns_cluster_assignments(simple_2d_data: np.ndarray) -> None:
    tomato = TomatoClustering(simple_2d_data)

    pointers = tomato.fit_predict(n_clusters=2, n_neighbors=4)

    assert pointers is not None
    assert len(pointers) == len(simple_2d_data)


def test_fit_predict_with_n_clusters(simple_2d_data: np.ndarray) -> None:
    tomato = TomatoClustering(simple_2d_data)

    pointers = tomato.fit_predict(n_clusters=2, n_neighbors=4)
    unique_clusters = np.unique(pointers)

    assert len(unique_clusters) <= 2


def test_fit_predict_creates_clusters_and_centroids(simple_2d_data: np.ndarray) -> None:
    tomato = TomatoClustering(simple_2d_data)

    tomato.fit_predict(n_clusters=2, n_neighbors=4)

    assert hasattr(tomato, "clusters")
    assert hasattr(tomato, "centroids")
    assert len(tomato.clusters) == len(tomato.centroids)


def test_tomato_blobs_clustering(blobs_data: tuple[np.ndarray, np.ndarray]) -> None:
    x, y = blobs_data

    tomato = TomatoClustering(x, y)
    pointers = tomato.fit_predict(n_clusters=3)

    unique_clusters = np.unique(pointers)
    assert len(unique_clusters) <= 3
    assert len(tomato.clusters) <= 3


def test_tomato_moons_clustering(moons_data: tuple[np.ndarray, np.ndarray]) -> None:
    x, y = moons_data

    tomato = TomatoClustering(x, y)
    pointers = tomato.fit_predict(n_clusters=2)

    unique_clusters = np.unique(pointers)
    assert len(unique_clusters) <= 2


def test_tomato_circles_clustering(circles_data: tuple[np.ndarray, np.ndarray]) -> None:
    x, y = circles_data

    tomato = TomatoClustering(x, y)
    pointers = tomato.fit_predict(n_clusters=2, n_neighbors=15, tau=0.5)

    unique_clusters = np.unique(pointers)
    assert len(unique_clusters) <= 2


def test_fit_predict_with_custom_tau(simple_2d_data: np.ndarray) -> None:
    tomato = TomatoClustering(simple_2d_data)

    pointers = tomato.fit_predict(tau=0.1)

    assert pointers is not None
    assert len(pointers) == len(simple_2d_data)


def test_fit_predict_with_custom_n_neighbors(simple_2d_data: np.ndarray) -> None:
    tomato = TomatoClustering(simple_2d_data)

    pointers = tomato.fit_predict(n_clusters=2, n_neighbors=3)

    assert pointers is not None
    assert len(pointers) == len(simple_2d_data)


def test_define_clusters_returns_unionfind(simple_2d_data: np.ndarray) -> None:
    tomato = TomatoClustering(simple_2d_data)

    _vertexes, filtrations = [], []
    for simplex, filtration in tomato.simplex.get_filtration():
        if len(simplex) == 1:
            _vertexes.append(simplex[0])
            filtrations.append(-filtration)

    vertexes = np.asarray(_vertexes)
    n_simplexes = dict(zip(vertexes, np.asarray(filtrations)))

    union_find = tomato.define_clusters(vertexes, n_simplexes, n_neighbors=3)

    assert union_find is not None
    assert len(union_find.objects_to_indexes) > 0


def test_x_plan_is_2d_for_high_dimensional_data() -> None:
    high_dim_data = np.random.default_rng(42).random((100, 10))

    tomato = TomatoClustering(high_dim_data)

    assert tomato.x_plan.shape == (100, 2)


def test_x_plan_unchanged_for_2d_data(simple_2d_data: np.ndarray) -> None:
    tomato = TomatoClustering(simple_2d_data)

    np.testing.assert_array_equal(tomato.x_plan, simple_2d_data)


def test_fit_predict_labels_follow_input_rows() -> None:
    offsets = np.random.default_rng(seed=0).normal(scale=0.3, size=(90, 2))
    groups = np.arange(90) % 3
    centers = np.array([[0, 0], [10, 0], [0, 10]])
    tomato = TomatoClustering(centers[groups] + offsets)

    labels = tomato.fit_predict(n_clusters=3)

    assert len(set(labels)) == 3
    assert len(set(zip(groups, labels))) == 3
    for cluster in tomato.clusters:
        assert len(set(labels[cluster])) == 1


def test_fit_predict_gives_each_merged_cluster_one_label() -> None:
    x, y = make_blobs(n_samples=150, random_state=42)
    tomato = TomatoClustering(x)

    labels = tomato.fit_predict()

    assert len(set(labels)) == 3
    assert len(set(zip(y, labels))) == 3
    assert sorted(len(cluster) for cluster in tomato.clusters) == [50, 50, 50]


def test_define_clusters_points_every_vertex_at_its_root() -> None:
    tomato = TomatoClustering(np.random.default_rng(seed=35).normal(size=(36, 2)))
    values = {
        simplex[0]: -filtration
        for simplex, filtration in tomato.simplex.get_filtration()
        if len(simplex) == 1
    }

    union_find = tomato.define_clusters(np.asarray(list(values)), values, 6)

    for pointer in union_find.pointers.values():
        assert union_find.pointers[pointer] == pointer


def label_by_first_row(labels: np.ndarray) -> list[int]:
    first_rows: dict[int, int] = {}
    return [first_rows.setdefault(label, row) for row, label in enumerate(labels)]


def build_reference(tomato: TomatoClustering, n_neighbors: int) -> Tomato:
    distances = np.linalg.norm(tomato.x[:, None] - tomato.x[None], axis=2)
    neighbors = [
        [row, *(item for item in np.argsort(line) if item != row)][:n_neighbors]
        for row, line in enumerate(distances)
    ]
    reference = Tomato(
        graph_type="manual", density_type="manual", symmetrize_graph=True
    )
    return reference.fit(neighbors, weights=tomato.density)


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("n_neighbors", [4, 6, 10])
def test_fit_predict_matches_gudhi(seed: int, n_neighbors: int) -> None:
    generator = np.random.default_rng(seed)
    points = generator.normal(size=(int(generator.integers(30, 150)), 2))
    tomato = TomatoClustering(points)
    reference = build_reference(tomato, n_neighbors)

    for tau_ratio in (0.0, 0.05, 0.2, 0.6):
        labels = tomato.fit_predict(n_neighbors=n_neighbors, tau_ratio=tau_ratio)
        reference.merge_threshold_ = tau_ratio * np.ptp(tomato.density)
        assert label_by_first_row(labels) == label_by_first_row(reference.labels_)

    n_components = len(reference.max_weight_per_cc_)
    for n_clusters in range(n_components, reference.n_leaves_ + 1):
        labels = tomato.fit_predict(n_clusters=n_clusters, n_neighbors=n_neighbors)
        reference.n_clusters_ = n_clusters
        assert label_by_first_row(labels) == label_by_first_row(reference.labels_)


def test_fit_predict_compares_tau_with_cluster_peaks() -> None:
    tomato = TomatoClustering(np.random.default_rng(56).normal(size=(100, 2)))

    labels = tomato.fit_predict(tau=0.01)

    assert sorted(np.bincount(labels)) == [49, 51]
    assert sorted(tomato.centroids) == [41, 60]


def test_labels_index_clusters_and_density_peaks() -> None:
    x, _ = make_blobs(n_samples=150, random_state=42)
    tomato = TomatoClustering(x)

    labels = tomato.fit_predict()

    for label, (cluster, centroid) in enumerate(
        zip(tomato.clusters, tomato.centroids, strict=True)
    ):
        assert set(labels[cluster]) == {label}
        assert centroid == cluster[tomato.density[cluster].argmax()]


def test_estimate_clusters_stores_vertex_densities(simple_2d_data: np.ndarray) -> None:
    tomato = TomatoClustering(np.vstack([simple_2d_data, simple_2d_data * 1.7]))

    for vertexes, value in tomato.simplex.get_filtration():
        assert value == max(-tomato.density[vertexes])


def test_default_threshold_ignores_density_scale() -> None:
    points = np.random.default_rng(seed=4).normal(size=(120, 2))

    labels = TomatoClustering(points).fit_predict()

    np.testing.assert_array_equal(labels, TomatoClustering(points * 64).fit_predict())


def test_tau_ratio_and_tau_control_merging() -> None:
    tomato = TomatoClustering(np.random.default_rng(seed=0).random(size=(150, 2)))
    density_range = np.ptp(tomato.density)

    assert len(set(tomato.fit_predict(tau_ratio=0))) > len(set(tomato.fit_predict()))
    assert len(set(tomato.fit_predict(tau_ratio=2))) == 1
    np.testing.assert_array_equal(
        tomato.fit_predict(tau=0.1 * density_range, tau_ratio=2),
        tomato.fit_predict(tau_ratio=0.1),
    )


def test_cluster_count_overrides_tau_with_a_warning() -> None:
    x, _ = make_blobs(n_samples=120, centers=2, random_state=0)
    tomato = TomatoClustering(x)

    with pytest.warns(UserWarning, match="tau is ignored"):
        labels = tomato.fit_predict(n_clusters=2, tau=100.0)

    assert len(set(labels)) == 2


def test_widening_neighbors_reaches_the_smallest_sufficient_graph() -> None:
    x, y = make_moons(n_samples=300, noise=0.05, random_state=0)
    tomato = TomatoClustering(x)

    with pytest.raises(ValueError, match="components"):
        tomato.fit_predict(n_clusters=2, n_neighbors=4, widen_neighbors=False)
    with pytest.warns(UserWarning, match="widened"):
        labels = tomato.fit_predict(n_clusters=2, n_neighbors=4)

    assert tomato.n_neighbors == 6
    assert tomato.fitted_neighbors > 4
    assert len(set(zip(y, labels))) == 2
    with pytest.raises(ValueError, match="components"):
        tomato.fit_predict(
            n_clusters=2,
            n_neighbors=tomato.fitted_neighbors - 1,
            widen_neighbors=False,
        )


@pytest.mark.parametrize("n_clusters", [0, -1, 9])
def test_fit_predict_rejects_impossible_cluster_counts(
    simple_2d_data: np.ndarray, n_clusters: int
) -> None:
    with pytest.raises(ValueError, match="n_clusters must be between"):
        TomatoClustering(simple_2d_data).fit_predict(n_clusters=n_clusters)


def test_fit_predict_rejects_more_clusters_than_peaks(
    simple_2d_data: np.ndarray,
) -> None:
    with pytest.raises(ValueError, match="exceeds the number of density peaks"):
        TomatoClustering(simple_2d_data).fit_predict(n_clusters=2)


def test_coincident_rows_stay_connected() -> None:
    points = np.array([[0], [10], [20], [20], [30], [40]])

    labels = TomatoClustering(points).fit_predict(n_clusters=1)

    assert len(set(labels)) == 1


def test_define_clusters_applies_tau_to_array_densities() -> None:
    tomato = TomatoClustering(np.random.default_rng(56).normal(size=(100, 2)))
    vertexes = np.argsort(-tomato.density, kind="stable")
    densities = {vertex: tomato.density[[vertex]] for vertex in vertexes.tolist()}

    for tau, n_clusters in ((0.01, 2), (100.0, 1)):
        union_find = tomato.define_clusters(vertexes, densities, 6, tau=tau)
        assert len(set(union_find.pointers.values())) == n_clusters


def test_fit_predict_reuses_the_estimated_neighbors() -> None:
    tomato = TomatoClustering(np.random.default_rng(0).random(size=(150, 2)))
    six_neighbors = tomato.fit_predict(tau=0.01)

    tomato.estimate_clusters(n_neighbors=25)
    labels = tomato.fit_predict(tau=0.01)

    assert tomato.fitted_neighbors == 25
    assert len(set(labels)) < len(set(six_neighbors))
    np.testing.assert_array_equal(
        tomato.fit_predict(tau=0.01, n_neighbors=6), six_neighbors
    )


def test_define_clusters_accepts_a_subset_of_rows() -> None:
    tomato = TomatoClustering(np.array([0, 1, 3, 20, 30, 50])[:, None])

    union_find = tomato.define_clusters(
        np.array([0, 1]), {0: 2.0, 1: 1.0}, n_neighbors=2, tau=0
    )

    assert set(union_find.objects_to_indexes) == {0, 1}
    assert len(set(union_find.pointers.values())) == 1


def test_default_threshold_is_a_fifth_of_the_density_range() -> None:
    tomato = TomatoClustering(np.random.default_rng(9).normal(size=(60, 2)))

    labels = tomato.fit_predict()

    assert len(set(labels)) == 2
    np.testing.assert_array_equal(
        labels, tomato.fit_predict(tau=0.2 * np.ptp(tomato.density))
    )


def test_labels_follow_decreasing_peak_density() -> None:
    x, _ = make_blobs(n_samples=150, random_state=42)
    tomato = TomatoClustering(x)
    tomato.fit_predict()

    assert np.all(np.diff(tomato.density[tomato.centroids]) < 0)


def test_fewer_rows_than_neighbors_form_one_cluster() -> None:
    labels = TomatoClustering(np.array([[0, 0], [1, 0], [0, 1]])).fit_predict()

    np.testing.assert_array_equal(labels, [0, 0, 0])


def test_failed_fit_keeps_the_fitted_neighbors() -> None:
    tomato = TomatoClustering(np.arange(6.0)[:, None])
    tomato.fit_predict(n_clusters=1)

    with pytest.raises(ValueError, match="components"):
        tomato.fit_predict(n_clusters=1, n_neighbors=1, widen_neighbors=False)

    assert tomato.fitted_neighbors == 6


def test_widening_accepts_narrow_integers() -> None:
    n_neighbors: Any = np.int8(64)
    x = np.concatenate([np.arange(70.0), 1000 + np.arange(70.0)])[:, None]

    tomato = TomatoClustering(x)

    with pytest.warns(UserWarning, match="widened to 71"):
        tomato.fit_predict(n_clusters=1, n_neighbors=n_neighbors)

    assert tomato.fitted_neighbors == 71


def test_rejected_estimate_keeps_the_previous_one() -> None:
    tomato = TomatoClustering(np.arange(6.0)[:, None])
    labels = tomato.fit_predict()

    with pytest.raises(ValueError, match="n_neighbors"):
        tomato.estimate_clusters(n_neighbors=0)

    np.testing.assert_array_equal(tomato.fit_predict(), labels)
    assert tomato.simplex.num_vertices() == 6


@pytest.mark.parametrize("plot", ["plot_density", "plot_persistence"])
def test_failed_plot_keeps_the_previous_estimate(
    monkeypatch: pytest.MonkeyPatch, simple_2d_data: np.ndarray, plot: str
) -> None:
    def refuse_display(*_: Any) -> None:
        raise RuntimeError("no display")

    tomato = TomatoClustering(simple_2d_data)
    previous = vars(tomato).copy()
    monkeypatch.setattr("topologyx.clustering.plot_density", lambda *_: None)
    monkeypatch.setattr(f"topologyx.clustering.{plot}", refuse_display)

    with pytest.raises(RuntimeError, match="no display"):
        tomato.estimate_clusters(n_neighbors=3, visualize=True)

    assert vars(tomato).keys() == previous.keys()
    assert all(vars(tomato)[name] is value for name, value in previous.items())


def test_one_column_data_rejects_plots() -> None:
    tomato = TomatoClustering(np.arange(6.0)[:, None])
    tomato.fit_predict()
    previous = vars(tomato).copy()

    with pytest.raises(ValueError, match="two columns"):
        tomato.estimate_density(visualize=True)
    with pytest.raises(ValueError, match="two columns"):
        tomato.estimate_clusters(n_neighbors=1, visualize=True)
    with pytest.raises(ValueError, match="two columns"):
        tomato.fit_predict(n_neighbors=1, visualize=True)

    assert all(vars(tomato)[name] is value for name, value in previous.items())


def place_circle(n_samples: int, radius: float = 1.0, offset: float = 0.0) -> Any:
    angles = 2 * np.pi * np.arange(n_samples) / n_samples
    return offset + radius * np.column_stack([np.cos(angles), np.sin(angles)])


@pytest.mark.parametrize(
    ("n_samples", "width", "angle"),
    [
        (500, 1e-3, 0.3),
        (1000, 1e-5, np.pi / 4),
        (1000, 1e-6, np.pi / 4),
        (256, 1e-7, np.pi / 4),
    ],
)
def test_thin_tilted_ellipse_forms_one_cluster(
    n_samples: int, width: float, angle: float
) -> None:
    tilt = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    tomato = TomatoClustering(place_circle(n_samples) * [1, width] @ tilt)

    assert set(tomato.fit_predict()) == {0}


def test_thin_rotated_sweep_forms_one_cluster() -> None:
    phases = 2 * np.pi * np.arange(192) / 192
    waves = [wave(rate * phases) for rate in range(2, 6) for wave in (np.cos, np.sin)]
    sweep = np.column_stack([10 * np.cos(phases), 10 * np.sin(phases), *waves])
    rotation, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(10, 10)))
    thinned = (sweep * np.repeat([1, 5e-5], 5)) @ rotation

    assert set(TomatoClustering(thinned).fit_predict()) == {0}


def test_every_pair_of_rows_shares_one_tolerance() -> None:
    phases = 2 * np.pi * np.arange(128) / 128
    phases += 6.34e-7 * (np.sin(3 * phases) - 0.5 * np.sin(5 * phases))
    tomato = TomatoClustering(np.column_stack([np.cos(phases), np.sin(phases)]))

    np.testing.assert_array_equal(
        tomato.fit_predict(), tomato.fit_predict(tau=0.2 * np.ptp(tomato.density))
    )


@pytest.mark.parametrize("decimals", [7, 9, 12])
def test_rounded_circle_forms_one_cluster(decimals: int) -> None:
    circle = place_circle(1000).round(decimals)

    assert set(TomatoClustering(circle).fit_predict()) == {0}


@pytest.mark.parametrize(("shift", "shrink"), [(2.0001e-6, 0), (4e-7, 1.99e-6)])
def test_displaced_point_stops_the_comparison_early(
    shift: float, shrink: float
) -> None:
    circle = place_circle(3000)
    circle[0] = (1 - shrink) * np.array([np.cos(shift), np.sin(shift)])
    tomato = TomatoClustering(np.roll(circle, -20, axis=0))

    with patch("numpy.sort", wraps=np.sort) as sort_calls:
        tomato.fit_predict()

    n_sorted = sum(np.size(call.args[0]) for call in sort_calls.call_args_list)
    assert 0 < n_sorted < circle.shape[0] ** 2 / 4


@pytest.mark.parametrize("width", [1.0, 1e-3, 1e-7])
def test_assigned_density_keeps_the_relative_threshold(width: float) -> None:
    tomato = TomatoClustering(place_circle(300) * [1, width])
    tomato.density = 2 + np.cos(6 * np.pi * np.arange(300) / 300)

    labels = tomato.fit_predict()

    assert len(set(labels)) > 1
    np.testing.assert_array_equal(
        labels, tomato.fit_predict(tau=0.2 * np.ptp(tomato.density))
    )


@pytest.mark.parametrize(
    ("n_samples", "radius", "offset"),
    [
        (50, 1.0, 0.0),
        (500, 1.0, 0.0),
        (1500, 1.0, 0.0),
        (500, 1e-100, 0.0),
        (500, 1e100, 0.0),
        (500, 1.0, 1e3),
        (500, 1.0, 1e9),
    ],
)
def test_constant_density_forms_one_cluster(
    n_samples: int, radius: float, offset: float
) -> None:
    tomato = TomatoClustering(place_circle(n_samples, radius, offset))

    assert set(tomato.fit_predict()) == {0}


def test_repeated_rows_keep_the_relative_threshold() -> None:
    x, _ = make_blobs(
        n_samples=500,
        n_features=60,
        centers=3,
        center_box=(-1.5, 1.5),
        random_state=0,
    )
    tomato = TomatoClustering(np.vstack([x, x]))

    np.testing.assert_array_equal(
        tomato.fit_predict(), tomato.fit_predict(tau=0.2 * np.ptp(tomato.density))
    )
    assert set(
        TomatoClustering(np.repeat(place_circle(64), 2, axis=0)).fit_predict()
    ) == {0}


def test_constant_density_keeps_separate_components() -> None:
    circle = place_circle(200)
    blank = np.zeros_like(circle)
    planes = np.vstack([np.hstack([circle, blank]), np.hstack([blank, circle])])

    labels = TomatoClustering(planes + 1e4).fit_predict()

    assert label_by_first_row(labels) == [0] * 200 + [200] * 200


def test_concentric_circles_stay_two_clusters() -> None:
    x, y = make_circles(n_samples=500, factor=0.5, noise=None)

    labels = TomatoClustering(x).fit_predict()

    assert len(set(labels)) == len(set(zip(y, labels))) == 2


def test_measurable_density_keeps_the_relative_threshold() -> None:
    noise = np.random.default_rng(1).normal(scale=1e-3, size=(500, 2))
    tomato = TomatoClustering(place_circle(500) + noise)

    labels = tomato.fit_predict()

    np.testing.assert_array_equal(
        labels, tomato.fit_predict(tau=0.2 * np.ptp(tomato.density))
    )
    assert len(set(labels)) > 1


def test_constant_density_leaves_explicit_controls_alone() -> None:
    tomato = TomatoClustering(place_circle(500))

    unmerged = tomato.fit_predict(tau_ratio=0)

    np.testing.assert_array_equal(tomato.fit_predict(tau=0), unmerged)
    assert len(set(unmerged)) > 3
    assert len(set(tomato.fit_predict(n_clusters=3))) == 3


@pytest.mark.parametrize(
    ("n_samples", "n_features", "center", "seed"),
    [(2000, 68, 1.5, 0), (250, 60, 1.0, 11)],
)
def test_wide_data_keeps_the_relative_threshold(
    n_samples: int, n_features: int, center: float, seed: int
) -> None:
    x, _ = make_blobs(
        n_samples=n_samples,
        n_features=n_features,
        centers=3,
        center_box=(-center, center),
        random_state=seed,
    )
    tomato = TomatoClustering(x)

    labels = tomato.fit_predict()

    assert np.ptp(tomato.density) < 1e-13 * tomato.density.max()
    np.testing.assert_array_equal(
        labels, tomato.fit_predict(tau=0.2 * np.ptp(tomato.density))
    )


def test_nearly_dependent_columns_keep_the_relative_threshold() -> None:
    x, _ = make_blobs(
        n_samples=700,
        n_features=42,
        centers=3,
        center_box=(-1.7, 1.7),
        random_state=10,
    )
    tomato = TomatoClustering(np.column_stack([x, x.sum(axis=1).round(3)]))

    labels = tomato.fit_predict()

    assert np.ptp(tomato.density) < 1e-6 * tomato.density.max()
    np.testing.assert_array_equal(
        labels, tomato.fit_predict(tau=0.2 * np.ptp(tomato.density))
    )


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_underflowing_density_fits_without_warnings() -> None:
    tomato = TomatoClustering(np.random.default_rng(0).normal(size=(300, 256)) * 20)

    labels = tomato.fit_predict()

    assert tomato.density.max() == 0
    np.testing.assert_array_equal(labels, tomato.fit_predict(tau=0))


def test_underflowing_sweep_forms_one_cluster() -> None:
    phases = 2 * np.pi * np.arange(400)[:, None] / 400
    rates = np.arange(1, 181)
    tomato = TomatoClustering(
        np.hstack([np.cos(rates * phases), np.sin(rates * phases)]) * 100
    )

    labels = tomato.fit_predict()

    assert tomato.density.max() == 0
    assert set(labels) == {0}


@pytest.mark.parametrize("scale", [1e6, 1e7])
def test_normalized_faint_sweep_forms_one_cluster(scale: float) -> None:
    phases = 2 * np.pi * np.arange(400)[:, None] / 400
    rates = np.arange(1, 26)
    waves = np.hstack([np.cos(rates * phases), np.sin(rates * phases)])
    tomato = TomatoClustering(scale * waves)
    logarithms = gaussian_kde(tomato.x.T).logpdf(tomato.x.T)
    tomato.density = np.exp(logarithms - logarithms.max())

    assert set(tomato.fit_predict()) == {0}


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_normalized_faint_density_fits_without_warnings() -> None:
    x = np.random.default_rng(0).normal(size=(300, 80)) * 3149
    tomato = TomatoClustering(x)
    tomato.density = tomato.density / tomato.density.max()

    np.testing.assert_array_equal(
        tomato.fit_predict(), tomato.fit_predict(tau=0.2 * np.ptp(tomato.density))
    )


def place_nearly_dependent(points: np.ndarray) -> TomatoClustering:
    tomato = TomatoClustering(place_circle(len(points)))
    tomato.x = points

    return tomato


@pytest.mark.parametrize(
    ("frequency", "rate", "n_samples"),
    [(50, 1024, 512), (60, 1024, 512), (440, 2048, 256)],
)
def test_three_phase_signal_forms_one_cluster(
    frequency: int, rate: int, n_samples: int
) -> None:
    phases = 2 * np.pi * frequency * np.arange(n_samples) / rate
    lags = 2 * np.pi / 3 * np.array([0, -1, 1])
    tomato = place_nearly_dependent(np.sin(phases[:, None] + lags))

    assert tomato._scale_threshold(0.2) == np.inf


@pytest.mark.parametrize("decimals", [11, 12])
def test_rounded_dependent_columns_form_one_cluster(decimals: int) -> None:
    phases = 2 * np.pi * 50 * np.arange(512)[:, None] / 1024
    signal = np.sin(phases + 2 * np.pi / 3 * np.array([0, -1, 1]))

    tomato = place_nearly_dependent(signal.round(decimals))

    assert tomato._scale_threshold(0.2) == np.inf


@pytest.mark.filterwarnings("error::UserWarning")
def test_masked_arrays_fit_like_plain_ones() -> None:
    tomato = TomatoClustering(np.ma.masked_invalid(place_circle(64)))
    tomato.density = np.ma.masked_invalid(tomato.density)

    assert set(tomato.fit_predict()) == {0}


def test_faint_direction_beside_a_large_offset_keeps_the_relative_threshold() -> None:
    phases = 2 * np.pi * np.arange(256) / 256
    ripple = np.sin(2 * phases) + 0.5 * np.cos(3 * phases)
    circle = place_circle(256)
    tomato = place_nearly_dependent(np.c_[circle, 1e5 + circle[:, 0] + 1.8e-8 * ripple])

    assert tomato._scale_threshold(0.2) == 0.2 * np.ptp(tomato.density)


@pytest.mark.parametrize(
    ("n_samples", "n_rates", "scale"), [(180, 53, 50.0), (250, 69, 3.0)]
)
def test_wide_even_sweep_fits_without_errors(
    n_samples: int, n_rates: int, scale: float
) -> None:
    phases = 2 * np.pi * np.arange(n_samples)[:, None] / n_samples
    waves = phases * np.arange(1, n_rates + 1)
    tomato = TomatoClustering(scale * np.hstack([np.cos(waves), np.sin(waves)]))

    assert set(tomato.fit_predict()) == {0}


def test_faint_uneven_sweep_forms_one_cluster() -> None:
    phases = 2 * np.pi * np.arange(200) / 200
    shifted = (phases + 2e-7 * np.sin(3 * phases))[:, None] * np.arange(1, 11)
    tomato = TomatoClustering(1e17 * np.hstack([np.cos(shifted), np.sin(shifted)]))
    logarithms = gaussian_kde(tomato.x.T).logpdf(tomato.x.T)
    tomato.density = np.exp(logarithms - logarithms.max())

    assert set(tomato.fit_predict()) == {0}


def test_overflowing_density_is_scaled_to_its_maximum() -> None:
    x, y = make_blobs(n_samples=300, n_features=8, centers=3, random_state=0)
    reference = TomatoClustering(x).density

    with pytest.warns(UserWarning, match="overflowed"):
        tomato = TomatoClustering(1e-45 * x)

    np.testing.assert_allclose(
        tomato.density, reference / reference.max(), rtol=1e-6, atol=1e-300
    )
    assert len(set(zip(y, tomato.fit_predict(n_clusters=3)))) == 3


@pytest.mark.parametrize("estimate_value", [np.nan, 0.0])
def test_undefined_estimate_is_replaced_by_the_scaled_one(
    estimate_value: float,
) -> None:
    with patch("topologyx.clustering.kde") as estimate:
        estimate.return_value.return_value = np.full(3, estimate_value)
        estimate.return_value.logpdf.return_value = 1000 + np.log([1.0, 0.25, 0.75])

        with pytest.warns(UserWarning, match="overflowed"):
            tomato = TomatoClustering(np.array([0.0, 1.0, 3.0])[:, None])

    np.testing.assert_allclose(tomato.density, [1.0, 0.25, 0.75])


@pytest.mark.filterwarnings("ignore:the density overflowed")
@pytest.mark.parametrize("shift", [0, 4e-7])
def test_overflowing_circles_form_one_cluster_each(shift: float) -> None:
    phases = 2 * np.pi * np.arange(200) / 200
    phases += shift * np.sin(3 * phases)
    circle = np.column_stack([np.cos(phases), np.sin(phases)])
    rows = np.random.default_rng(0).permutation(400)

    labels = TomatoClustering(1e-80 * np.kron(np.eye(2), circle)[rows]).fit_predict()

    assert len(set(labels)) == len(set(zip(rows // 200, labels))) == 2


UNDEFINED_DENSITIES = [
    np.array([1.0, 2.0, np.nan, 2.0, 1.0, 1.0]),
    np.ma.masked_values([1.0, 2.0, 3.0, 2.0, 1.0, 1.0], 3.0),
]


@pytest.mark.parametrize("density", UNDEFINED_DENSITIES)
def test_undefined_custom_density_keeps_the_previous_estimate(
    density: np.ndarray,
) -> None:
    estimates = [np.arange(1.0, 7.0), density]

    class QueuedDensity(TomatoClustering):
        def estimate_density(self, n_bins: int = 100, visualize: bool = False) -> Any:
            return estimates.pop(0)

    tomato = QueuedDensity(np.arange(6.0)[:, None])
    previous = vars(tomato).copy()

    with pytest.raises(ValueError, match="NaN|masked"):
        tomato.estimate_clusters()

    assert vars(tomato).keys() == previous.keys()
    assert all(vars(tomato)[name] is value for name, value in previous.items())


@pytest.mark.parametrize("density", [UNDEFINED_DENSITIES[0], np.ma.masked_all(6)])
def test_assigned_density_without_values_is_rejected(density: np.ndarray) -> None:
    tomato = TomatoClustering(np.arange(6.0)[:, None])
    tomato.density = density

    with pytest.raises(ValueError, match="NaN"):
        tomato.fit_predict()


@pytest.mark.filterwarnings("error")
def test_assigned_masked_density_keeps_the_labels() -> None:
    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(center, 0.5, (80, 2)) for center in (0, 5, 10)])
    tomato = TomatoClustering(x)
    labels = tomato.fit_predict()
    tomato.density = np.ma.masked_less(tomato.density, np.quantile(tomato.density, 0.1))

    np.testing.assert_array_equal(tomato.fit_predict(), labels)


def test_faintly_varying_negative_scores_keep_the_relative_threshold() -> None:
    phases = 2 * np.pi * np.arange(200) / 200
    tomato = TomatoClustering(place_circle(200))
    tomato.density = -5 + 1e-6 * np.cos(5 * phases)

    labels = tomato.fit_predict()

    assert len(set(labels)) == 5
    np.testing.assert_array_equal(
        labels, tomato.fit_predict(tau=0.2 * np.ptp(tomato.density))
    )


def test_assigned_scores_are_rejected_from_their_extremes() -> None:
    phases = 2 * np.pi * np.arange(400) / 400
    tomato = TomatoClustering(place_circle(400))
    tomato.density = 2 + np.cos(5 * phases)

    with patch.object(
        gaussian_kde, "logpdf", autospec=True, side_effect=gaussian_kde.logpdf
    ) as logpdf_calls:
        labels = tomato.fit_predict()

    assert len(set(labels)) == 5
    assert max(call.args[1].shape[1] for call in logpdf_calls.call_args_list) == 2


@pytest.mark.filterwarnings("error")
def test_assigned_masked_density_on_a_circle_forms_one_cluster() -> None:
    tomato = TomatoClustering(place_circle(200))
    tomato.density = np.ma.masked_array(tomato.density, np.arange(200) < 5)

    assert set(tomato.fit_predict()) == {0}


def test_negative_scores_skip_the_even_spacing_check() -> None:
    phases = 2 * np.pi * np.arange(200) / 200
    tomato = TomatoClustering(place_circle(200))
    tomato.density = -5 + np.cos(5 * phases)

    with patch.object(TomatoClustering, "_has_even_spacing") as even_spacing:
        labels = tomato.fit_predict()

    even_spacing.assert_not_called()
    assert len(set(labels)) == 5


def test_custom_log_density_may_be_infinite() -> None:
    class LogDensity(TomatoClustering):
        def estimate_density(self, n_bins: int = 100, visualize: bool = False) -> Any:
            return np.array([1.0, 3.0, 1.0, -np.inf, 1.0, 3.0, 1.0])

    tomato = LogDensity(np.arange(7.0)[:, None])

    assert len(set(tomato.fit_predict(tau=1, n_neighbors=3))) == 2


def test_subnormal_density_forms_one_cluster() -> None:
    phases = 2 * np.pi * np.arange(16) / 16
    phases += 1e-6 * np.sin(3 * phases)
    circle = np.column_stack([np.cos(phases), np.sin(phases)])
    groups = (np.eye(128) - 1 / 128)[:, :-1]
    x = 1311.4 * np.c_[np.tile(circle, (128, 1)), np.repeat(groups, 16, axis=0)]
    tomato = TomatoClustering(x)

    labels = tomato.fit_predict()

    assert 0 < tomato.density.max() < np.finfo(float).tiny
    assert set(labels) == {0}


def test_blocks_never_outnumber_the_rows() -> None:
    tomato = TomatoClustering(place_circle(257))

    with patch("topologyx.clustering.PROFILE_BLOCK", 128):
        assert set(tomato.fit_predict()) == {0}


def _refuse_convergence(*_: Any, **__: Any) -> Any:
    raise LinAlgError("SVD did not converge")


def _return_distorted_rows(*args: Any, **options: Any) -> Any:
    rows, spreads, axes = svd(*args, **options)

    return rows + np.arange(len(rows))[:, None], spreads, axes


@pytest.mark.parametrize("fail", [_refuse_convergence, _return_distorted_rows])
def test_failed_decomposition_falls_back_to_another_driver(
    fail: Callable[..., Any],
) -> None:
    tomato = TomatoClustering(place_circle(64))

    def fail_by_default(*args: Any, **options: Any) -> Any:
        return (svd if "lapack_driver" in options else fail)(*args, **options)

    with patch("topologyx.clustering.svd", side_effect=fail_by_default) as svd_calls:
        assert set(tomato.fit_predict()) == {0}

    assert svd_calls.call_count == 2


def test_large_densities_fit_without_overflow() -> None:
    phases = 2 * np.pi * np.arange(128)[:, None] / 128 * np.array([1, 3])
    tomato = TomatoClustering(4.8e-78 * np.hstack([np.cos(phases), np.sin(phases)]))
    tomato.density = np.full(128, 1.05e308)

    with np.errstate(over="raise"):
        assert set(tomato.fit_predict()) == {0}


@pytest.mark.parametrize("offset", [0, 1e7])
def test_faint_real_direction_keeps_the_relative_threshold(offset: float) -> None:
    phases = 2 * np.pi * np.arange(256) / 256
    ripple = np.sin(2 * phases) + 0.5 * np.cos(3 * phases)
    circle = place_circle(256)
    tomato = place_nearly_dependent(
        np.c_[circle + [0, offset], circle[:, 0] + 1.8e-8 * ripple]
    )

    assert tomato._scale_threshold(0.2) == 0.2 * np.ptp(tomato.density)


def test_nearly_constant_column_keeps_the_relative_threshold() -> None:
    steps = np.random.default_rng(0).integers(0, 3, 200)
    column = 1.7 + np.spacing(1.7) * steps
    tomato = place_nearly_dependent(np.c_[place_circle(200), column])

    assert tomato._scale_threshold(0.2) == 0.2 * np.ptp(tomato.density)


def test_coincident_points_keep_the_relative_threshold() -> None:
    tomato = TomatoClustering(place_circle(60))
    tomato.x = np.full((60, 2), 0.1)

    np.testing.assert_array_equal(
        tomato.fit_predict(), tomato.fit_predict(tau=0.2 * np.ptp(tomato.density))
    )


def test_fit_predict_needs_only_public_attributes() -> None:
    tomato = TomatoClustering(place_circle(200))
    public = {name: value for name, value in vars(tomato).items() if name[0] != "_"}
    vars(tomato).clear()
    vars(tomato).update(public)

    assert set(tomato.fit_predict()) == {0}


def _stack_rounded(x: np.ndarray) -> np.ndarray:
    return np.vstack([x, x.round(6)])


def _stack_flagged(x: np.ndarray) -> np.ndarray:
    return np.c_[np.vstack([x, x]), np.repeat([0.0, 1.0], len(x))]


def _stack_mirrored(x: np.ndarray) -> np.ndarray:
    return np.vstack([x, -x])


def _take_simplex(x: np.ndarray) -> np.ndarray:
    return x[: x.shape[1] + 1]


@pytest.mark.parametrize(
    "arrange", [_stack_rounded, _stack_flagged, _stack_mirrored, _take_simplex]
)
def test_arranged_rows_keep_the_relative_threshold(
    arrange: Callable[[np.ndarray], np.ndarray],
) -> None:
    x, _ = make_blobs(
        n_samples=300,
        n_features=80,
        centers=3,
        center_box=(-1, 1),
        random_state=0,
    )
    tomato = TomatoClustering(arrange(x))

    np.testing.assert_array_equal(
        tomato.fit_predict(),
        tomato.fit_predict(tau=0.2 * np.ptp(tomato.density)),
    )


def test_tied_densities_with_unequal_distances_keep_the_relative_threshold() -> None:
    generator = np.random.default_rng(10)
    amplitudes = np.r_[30.0, np.ones(27)]

    def sweep_phases(is_shifted: bool) -> np.ndarray:
        rates = np.r_[1, generator.choice(np.arange(3, 64, 2), 27, replace=False)]
        shifts = np.r_[0.0, generator.uniform(0, 2 * np.pi, 27)] if is_shifted else 0
        angles = 2 * np.pi / 128 * np.arange(128)[:, None] * rates + shifts

        return np.c_[amplitudes * np.cos(angles), amplitudes * np.sin(angles)]

    tomato = TomatoClustering(np.vstack([sweep_phases(False), sweep_phases(True)]))

    np.testing.assert_array_equal(
        tomato.fit_predict(),
        tomato.fit_predict(tau=0.2 * np.ptp(tomato.density)),
    )


def test_distant_thin_ellipse_forms_one_cluster() -> None:
    angles = 2 * np.pi * np.arange(500) / 500
    rotation = np.array([[1, 1], [-1, 1]]) / np.sqrt(2)
    ellipse = np.c_[np.cos(angles), 1.6e-4 * np.sin(angles)] @ rotation

    labels = TomatoClustering(ellipse + [1e6, -1e6]).fit_predict()

    assert set(labels) == {0}


def test_large_densities_keep_distinct_clusters() -> None:
    generator = np.random.default_rng(76)
    x = np.vstack(
        [
            generator.normal(0, 0.02, (200, 80)),
            generator.normal(0.1, 0.02, (150, 80)),
            generator.normal(0, 1, (250, 80)),
        ]
    )

    labels = TomatoClustering(x * 1.07e-4).fit_predict()

    assert len(set(labels)) > 1


def test_rescaled_density_keeps_the_relative_threshold() -> None:
    x, _ = make_blobs(
        n_samples=700,
        n_features=40,
        centers=3,
        center_box=(-1.7, 1.7),
        random_state=10,
    )
    tomato = TomatoClustering(x)
    labels = tomato.fit_predict()

    tomato.density = tomato.density / tomato.density.max()

    assert len(set(labels)) > 1
    np.testing.assert_array_equal(tomato.fit_predict(), labels)


def test_constant_density_with_faint_neighbors_forms_one_cluster() -> None:
    phases = 2 * np.pi * np.arange(120) / 120
    waves = [(np.sin(rate * phases), np.cos(rate * phases)) for rate in range(5, 36, 3)]
    carrier = (10 * np.sin(phases), 10 * np.cos(phases))

    tomato = TomatoClustering(np.column_stack([*carrier, *np.vstack(waves)]))

    assert set(tomato.fit_predict()) == {0}


def test_trapped_underflow_stays_inside_the_fit() -> None:
    x = np.random.default_rng(0).normal(size=(300, 80)) * 4000

    with np.errstate(under="raise"):
        labels = TomatoClustering(x).fit_predict()

    assert len(set(labels)) > 1


class NeighborDensity(TomatoClustering):
    def estimate_density(self, n_bins: int = 100, visualize: bool = False) -> Any:
        distances, _ = self.kd_tree.query(self.x, self.n_neighbors)
        return 1 / distances[:, -1]


def test_custom_density_reads_the_neighbor_tree() -> None:
    line = np.repeat(np.cumsum(np.arange(1.0, 13.0))[:, None], 2, axis=1)
    tomato = NeighborDensity(line)
    six_neighbors = tomato.density

    tomato.estimate_clusters(n_neighbors=3)

    assert (tomato.density > six_neighbors).all()
    assert set(tomato.fit_predict()) == {0}


def test_custom_density_keeps_the_relative_threshold() -> None:
    class RippledDensity(TomatoClustering):
        def estimate_density(self, n_bins: int = 100, visualize: bool = False) -> Any:
            return 1 + 1e-9 * np.cos(np.linspace(0, 4 * np.pi, len(self.x)))

    tomato = RippledDensity(np.arange(401.0)[:, None])

    assert len(set(tomato.fit_predict())) == 3


def test_peak_with_prominence_equal_to_tau_survives() -> None:
    tomato = TomatoClustering(np.array([0.0, 1.0, 3.0])[:, None])
    tomato.density = np.array([3.0, 1.0, 2.0])
    vertexes, densities = np.array([0, 2, 1]), dict(enumerate(tomato.density))

    for tau, n_clusters in ((1.0, 2), (float(np.nextafter(1.0, 2.0)), 1)):
        groups = tomato.define_clusters(vertexes, densities, 2, tau=tau)

        assert len({groups.find(row) for row in range(3)}) == n_clusters
        assert len(set(tomato.fit_predict(n_neighbors=2, tau=tau))) == n_clusters
