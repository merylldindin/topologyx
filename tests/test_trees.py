import pickle
import subprocess
import sys
from copy import copy, deepcopy

import numpy as np
import pytest

from topologyx.clustering import TomatoClustering
from topologyx.filtrations import Filtration, Levels
from topologyx.trees import OwnedSimplexTree

SETUP = """
import numpy as np
from topologyx.clustering import TomatoClustering
from topologyx.filtrations import Filtration, Levels
cloud = np.random.default_rng(0).normal(size=(60, 2))
"""


@pytest.mark.parametrize(
    "tree",
    [
        "Filtration(cloud).simplex",
        "Filtration(cloud, use_alpha=False).simplex",
        "Filtration(cloud).apply_dtm_filtration()",
        "Filtration(cloud).apply_sublevel_filtration()",
        "Levels(cloud[:, 0]).upper_simplex",
        "Levels(cloud[:, 0]).lower_simplex",
        "TomatoClustering(cloud).simplex",
        "Filtration(cloud).simplex.copy()",
    ],
)
def test_iterating_a_temporary_tree_is_safe(tree: str) -> None:
    script = (
        SETUP
        + f"""
for _ in range(20):
    assert len(list({tree}.get_filtration())) > 60
    assert len(list({tree}.get_simplices())) > 60
    assert len(list({tree}.get_skeleton(0))) == 60
    assert len(list({tree}.get_boundaries([0]))) == 0
"""
    )

    subprocess.run([sys.executable, "-W", "ignore", "-c", script], check=True)


def test_copies_and_pickles_preserve_the_tree() -> None:
    tree = Filtration(np.random.default_rng(0).normal(size=(30, 2))).simplex
    expected = list(tree.get_filtration())

    for clone in (
        copy(tree),
        deepcopy(tree),
        tree.copy(),
        pickle.loads(pickle.dumps(tree)),
    ):
        assert isinstance(clone, OwnedSimplexTree)
        assert list(clone.get_filtration()) == expected
        with pytest.raises(RuntimeError):
            clone.betti_numbers()
        assert clone.persistence() == tree.persistence()


def test_deepcopy_supports_objects_holding_trees() -> None:
    cloud = np.random.default_rng(0).normal(size=(30, 2))

    for holder in (Filtration(cloud), Levels(cloud[:, 0]), TomatoClustering(cloud)):
        assert vars(deepcopy(holder)).keys() == vars(holder).keys()


def test_pickles_preserve_the_assigned_dimension() -> None:
    cloud = np.random.default_rng(0).normal(size=(40, 2))
    tree = Filtration(cloud, use_alpha=False).apply_sublevel_filtration()

    clone = pickle.loads(pickle.dumps(tree))

    assert len(tree.persistence_intervals_in_dimension(1)) > 0
    assert clone.persistence() == tree.persistence()


def test_pickles_follow_pruning() -> None:
    tree = Levels(np.array([0.0, 1.0, 0.0])).upper_simplex
    tree.prune_above_filtration(0.5)

    clone = pickle.loads(pickle.dumps(tree))

    assert clone.persistence() == tree.persistence()


def test_boundaries_read_the_simplex_when_called() -> None:
    tree = OwnedSimplexTree()
    tree.insert([0, 1, 2])
    tree.insert([3, 4])
    simplex = [0, 1, 2]

    boundaries = tree.get_boundaries(simplex)
    simplex[:] = [3, 4]

    assert [face for face, _ in boundaries] == [[0, 1], [0, 2], [1, 2]]


def test_iterators_read_the_tree_at_first_iteration() -> None:
    tree = OwnedSimplexTree()
    tree.insert([0, 1])
    iterators = [tree.get_filtration(), tree.get_simplices(), tree.get_skeleton(1)]

    tree.insert([1, 2])

    assert [len(list(iterator)) for iterator in iterators] == [5, 5, 5]
