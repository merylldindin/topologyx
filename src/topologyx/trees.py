from collections.abc import Iterator
from typing import Any

import gudhi


class OwnedSimplexTree(gudhi.SimplexTree):
    def get_filtration(self) -> Iterator[tuple[list[int], float]]:
        yield from super().get_filtration()

    def get_simplices(self) -> Iterator[tuple[list[int], float]]:
        yield from super().get_simplices()

    def get_skeleton(self, dimension: int) -> Iterator[tuple[list[int], float]]:
        yield from super().get_skeleton(dimension)

    def get_boundaries(self, simplex: list[int]) -> Iterator[tuple[list[int], float]]:
        yield from super().get_boundaries(simplex)

    def copy(self) -> "OwnedSimplexTree":
        return OwnedSimplexTree(self)

    def __copy__(self) -> "OwnedSimplexTree":
        return self.copy()

    def __deepcopy__(self, _: dict[int, Any] | None = None) -> "OwnedSimplexTree":
        return self.copy()

    def __setstate__(self, state: Any) -> None:
        super().__setstate__(state)
        self._pers = None
