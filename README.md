<a href="https://merylldindin.com">
  <img src="https://cdn.merylldindin.com/github/topologyx.webp" alt="topologyx" width="100%">
</a>

<div align="center">
  <a href="https://github.com/merylldindin/topologyx/graphs/contributors" target="_blank">
    <img src="https://img.shields.io/github/contributors/merylldindin/topologyx.svg?style=for-the-badge" alt="contributors"/>
  </a>

  <a href="https://github.com/merylldindin/topologyx/stargazers" target="_blank">
    <img src="https://img.shields.io/github/stars/merylldindin/topologyx.svg?style=for-the-badge" alt="stars"/>
  </a>

  <a href="https://github.com/merylldindin/topologyx/issues" target="_blank">
    <img src="https://img.shields.io/github/issues/merylldindin/topologyx.svg?style=for-the-badge" alt="issues"/>
  </a>

  <a href="https://pypi.python.org/pypi/topologyx" target="_blank">
    <img src="https://img.shields.io/pypi/v/topologyx.svg?style=for-the-badge" alt="pypi version"/>
  </a>

  <a href="https://github.com/merylldindin/topologyx/blob/main/LICENSE" target="_blank">
    <img src="https://img.shields.io/github/license/merylldindin/topologyx.svg?style=for-the-badge" alt="license"/>
  </a>
</div>

<div align="center">
  <p align="center">
    <h2> Topology Data Analysis Routines </h2>
    <a href="https://github.com/merylldindin/topologyx/issues">
        Report Bug
    </a>
  </p>
</div>

## Table of Contents

<ol>
    <li><a href="#about-topologyx">About TopologyX</a></li>
    <li><a href="#built-with">Built With</a></li>
    <li><a href="#get-started">Get Started</a></li>
</ol>

## About TopologyX

Topological Data Analysis, also abbreviated _TDA_, is a recent field that emerged from various works in applied topology and computational geometry. It aims at providing well-founded mathematical, statistical, and algorithmic methods to exploit the topological and underlying geometric structures in data. My aim is to develop some tools in this repository that may be applied to data science in general. Some of them have already proven useful for classification tasks.

Read more about applied TDA:

- [General introduction to TDA](https://hal.inria.fr/hal-02155849/file/1906.05795.pdf)
- [Medium article with general TDA overview](https://towardsdatascience.com/from-tda-to-dl-d06f234f51d)
- [Medium article about TDA for clustering](https://towardsdatascience.com/tda-to-rule-them-all-tomato-clustering-878e03394a1)
- [Paper on applied TDA for arrhythmia detection](https://arxiv.org/abs/1906.05795)

## Built With

- [Python](https://www.python.org/)
- [uv](https://docs.astral.sh/uv/)
- [Gudhi](https://gudhi.inria.fr/)
- [Keras](https://keras.io/)

The union-find behind ToMaTo clustering follows the [ActiveState union-find recipe](https://code.activestate.com/recipes/215912-union-find-data-structure/).

## Get Started

```bash
pip install topologyx
# or with uv
uv add topologyx
```

### How To Use

```python
from topologyx.filtrations import Filtration, FiltrationType

filtration = Filtration(data, use_alpha=False)
filtration.build_persistence_diagram(filtration_type=FiltrationType.SIMPLE, dimension=0)
```

```python
from topologyx.clustering import TomatoClustering

tomato = TomatoClustering(data)
_ = tomato.estimate_clusters(visualize=True)
labels = tomato.fit_predict(n_clusters=3, visualize=True)
```

`labels[i]` is the cluster of row `i` and indexes `tomato.clusters` and `tomato.centroids`, where each centroid is the row of the cluster's density peak.

Without `n_clusters`, peaks merge when their prominence is below `tau`. When `tau` is omitted, the threshold is `tau_ratio` (0.2 by default) times the range of the estimated density. When the points are evenly spaced, as on a circle, that range is only rounding noise: if every point sees the others at the same distances, to within a millionth, every connected component of the neighbor graph is one cluster.

### Methods and Approximations

- **ToMATo** follows Algorithm 1 of [Chazal, Guibas, Oudot and Skraba (2013)](https://geometrica.saclay.inria.fr/data/Steve.Oudot/clustering/jacm_oudot.pdf): two clusters merge when their lower peak rises less than `tau` above the current point, and the higher peak survives. These choices are ours:
  - The graph joins each row to its nearest neighbors in both directions. The paper's guarantees are for distance graphs and do not cover it.
  - The relative default threshold is a heuristic. The paper reads `tau` from the persistence diagram, which `tomato.estimate_clusters(visualize=True)` plots.
  - When the neighbor graph has more components than `n_clusters`, `fit_predict` widens `n_neighbors` with a warning and stores the value in `tomato.fitted_neighbors`. Pass `widen_neighbors=False` to get an error instead.
  - Low-density clusters are not discarded as background noise. Filter them with `tomato.density[tomato.centroids]`.
  - On wide data, a few hundred columns or more, the estimated density is often the same for every row, so the default labels say little about the groups. Reduce the columns first, for example with PCA. When the density overflows, as on unit-length embeddings, it is scaled to a maximum of 1 with a warning, and an absolute `tau` is compared with that scale.
- **`apply_dtm_filtration`** gives each simplex of the alpha complex the maximum distance to measure over a regular grid of `n_divisions` steps per edge. This is an approximation and not a published construction. The distance is 1-Lipschitz, so a sampled value is below the true maximum by at most the largest distance between a point of the simplex and its nearest sample. GUDHI's `DTMRipsComplex` implements a published alternative.
- **Persistence images** follow [Adams et al. (2017)](https://jmlr.org/papers/v18/16-337.html): persistence is death minus birth, the weight grows linearly from zero at zero persistence to one at the upper persistence bound (by default the longest interval) and stays at one above it, and each pixel integrates the surface. `image_size` is `(height, width)`, with births increasing to the right and persistence increasing upwards.
- **Betti curves** count an interval from its birth up to, but not including, its death. Diagrams leave out intervals that never die.

### Upgrading to 1.5

These results differ from 1.4. Pin `topologyx<1.5` to reproduce earlier ones.

- `fit_predict` compares `tau` with cluster peaks, uses the relative default threshold, returns labels numbered from 0 by decreasing peak density, and raises an error when `n_clusters` exceeds the number of density peaks. `n_clusters` overrides `tau`.
- `fit_predict` uses the `n_neighbors` last given to `estimate_clusters` when it is omitted, and the neighbor graph is symmetric.
- Edges enter at the higher endpoint value instead of the mean, in `TomatoClustering` and in `Filtration` with `use_alpha=False`.
- Persistence images use full persistence and pixel integrals, so explicit `y_extremas` are now in units of death minus birth.
- Betti curves include the birth of each interval.
- `apply_sublevel_filtration` no longer mixes squared alpha values with distances.

### Local Installation

```bash
git clone https://github.com/merylldindin/topologyx
# install dependencies
make setup
```

### Using Examples

Examples are provided as [Marimo](https://marimo.io/) notebooks - reactive Python notebooks that are git-friendly (pure `.py` files). Launch the example server with:

```bash
make marimo
```

**Filtration of a 3D shape:** `examples/filtrations.py` demonstrates how to handle three-dimensional shapes using height as a filtration function, showing persistence diagrams, Betti curves, and persistence landscapes.

**ToMaTo clustering:** `examples/clustering.py` showcases TDA's strength for clustering - detecting centroids and recording relationships between points across various data distributions.
