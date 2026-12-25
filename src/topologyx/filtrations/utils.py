from math import erf
from operator import index as require_integer
from typing import Any

import gudhi
import matplotlib.pyplot as plt
import numpy as np

PADDING_DEVIATIONS = 3


def _read_intervals(persistence: Any) -> np.ndarray:
    values = persistence if isinstance(persistence, np.ndarray) else list(persistence)
    table = np.ma.asarray(values, dtype=float).filled(np.nan)
    intervals = table[:, :2] if table.size else table.reshape(-1, 2)

    return intervals[~np.isnan(intervals).any(axis=1)]


def _read_finite_intervals(persistence: Any) -> np.ndarray:
    intervals = _read_intervals(persistence)

    return intervals[np.isfinite(intervals).all(axis=1)]


def _build_grid(
    intervals: np.ndarray, minimum: float | None, maximum: float | None, n_points: int
) -> np.ndarray:
    finite_values = intervals[np.isfinite(intervals)]

    if minimum is None:
        minimum = finite_values.min() if finite_values.size else 0.0

    if maximum is None:
        maximum = finite_values.max() if finite_values.size else 0.0

    return np.linspace(float(minimum), float(maximum), num=n_points)


def build_betti_curve(
    persistence: Any,
    minimum: float | None = None,
    maximum: float | None = None,
    n_points: int = 100,
) -> np.ndarray:
    intervals = _read_intervals(persistence)
    grid = _build_grid(intervals, minimum, maximum, n_points)
    births, deaths = intervals[:, :1], intervals[:, 1:]

    return np.sum((births <= grid) & (grid < deaths), axis=0, dtype=float)


def build_persistence_landscape(
    persistence: Any,
    minimum: float | None = None,
    maximum: float | None = None,
    n_landscapes: int = 5,
    n_points: int = 100,
) -> np.ndarray:
    intervals = _read_intervals(persistence)
    support = np.zeros((n_landscapes, n_points))
    grid = _build_grid(intervals, minimum, maximum, n_points)

    for i, value in enumerate(grid):
        _vector = []

        for pair in intervals:
            birth_radius, death_radius = pair[0], pair[1]

            if (death_radius + birth_radius) / 2.0 <= value <= death_radius:
                _vector.append(death_radius - value)
            elif birth_radius <= value <= (death_radius + birth_radius) / 2.0:
                _vector.append(value - birth_radius)

        _vector.sort(reverse=True)
        vector = np.asarray(_vector)

        for j in range(n_landscapes):
            if j < len(vector):
                support[j, i] = vector[j]

    return support


def _integrate_gaussians(
    centers: np.ndarray, bounds: tuple[float, float], n_pixels: int, deviation: float
) -> np.ndarray:
    edges = np.linspace(
        float(bounds[0]), float(bounds[1]), num=require_integer(n_pixels) + 1
    )
    scaled = (edges - centers[:, None]) / (deviation * np.sqrt(2))

    return np.diff(np.vectorize(erf, otypes=[float])(scaled), axis=1) / 2


def _pad_bounds(values: np.ndarray, deviation: float) -> tuple[float, float]:
    rounding = PADDING_DEVIATIONS * np.spacing(np.abs(values).max())
    margin = max(PADDING_DEVIATIONS * deviation, float(rounding))

    return float(values.min()) - margin, float(values.max()) + margin


def build_persistence_image(
    persistence: Any,
    x_extremas: tuple[float, float] | None,
    y_extremas: tuple[float, float] | None,
    image_size: tuple[int, int],
    variance: float,
) -> np.ndarray:
    if not 0 < variance < np.inf:
        raise ValueError("variance must be positive and finite")

    intervals = _read_finite_intervals(persistence)

    if len(intervals) == 0:
        return np.zeros(image_size)

    height, width = image_size
    deviation = float(np.sqrt(variance))
    births, lifetimes = intervals[:, 0], intervals[:, 1] - intervals[:, 0]
    full_weight = lifetimes.max() if y_extremas is None else y_extremas[1]
    weights = np.clip(lifetimes / full_weight, 0, 1) if full_weight > 0 else 0

    if x_extremas is None:
        x_extremas = _pad_bounds(births, deviation)

    if y_extremas is None:
        y_extremas = _pad_bounds(lifetimes, deviation)

    columns = _integrate_gaussians(births, x_extremas, width, deviation)
    rows = _integrate_gaussians(lifetimes, y_extremas, height, deviation)

    return ((rows.T * weights) @ columns)[::-1]


def plot_persistences(upper_persistence: Any, lower_persistence: Any) -> None:
    _, axes = plt.subplots(nrows=2, ncols=2, figsize=(18, 8))

    gudhi.plot_persistence_diagram(upper_persistence, axes=axes[0, 0])
    gudhi.plot_persistence_barcode(upper_persistence, axes=axes[1, 0])
    gudhi.plot_persistence_diagram(lower_persistence, axes=axes[0, 1])
    gudhi.plot_persistence_barcode(lower_persistence, axes=axes[1, 1])

    plt.tight_layout()
    plt.show()


def plot_betti_curves(upper_levels: np.ndarray, lower_levels: np.ndarray) -> None:
    plt.figure(figsize=(18, 3))
    plt.subplot(1, 2, 1)
    plt.title("Upper Levels Betti Curve")
    plt.plot(upper_levels)
    plt.xticks([])
    plt.yticks([])
    plt.subplot(1, 2, 2)
    plt.title("Lower Levels Betti Curve")
    plt.plot(lower_levels)
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()
    plt.show()


def plot_persistence_landscapes(
    upper_levels: np.ndarray,
    lower_levels: np.ndarray,
) -> None:
    plt.figure(figsize=(18, 3))
    plt.subplot(1, 2, 1)
    plt.title("Upper Levels Persistence Landscapes")
    for component in upper_levels:
        plt.plot(component)
    plt.xticks([])
    plt.yticks([])
    plt.subplot(1, 2, 2)
    plt.title("Lower Levels Persistence Landscapes")
    for component in lower_levels:
        plt.plot(component)
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()
    plt.show()
