"""The five configurations studied in the notebook. Box of side 0.5 m, temperatures in Celsius.

Two dimensions mean the cross-section of something infinitely long: the "disc" is a cylinder.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .materials import AIR, ALUMINIUM, BRICK, WOOD
from .problem import Dirichlet, Grid, Neumann, Problem, Radiation

LENGTH = 0.5   # m


@dataclass(frozen=True)
class Case:
    title: str
    build: Callable[[Grid], Problem]
    times: tuple           # s, when to look at the temperature

    def problem(self, n: int = 101) -> Problem:
        return self.build(Grid(n, LENGTH))


def hot_disc(grid: Grid) -> Problem:
    """Aluminium disc at 300 C in a box of still air with walls at 0 C."""
    return Problem.uniform(grid, AIR, 0.0, Dirichlet(0.0)).fill(grid.disc(LENGTH / 7), ALUMINIUM, 300.0)


def protected_disc(grid: Grid) -> Problem:
    """Cold aluminium disc inside a block of wood, in hot air: the wood slows the heating down."""
    return (Problem.uniform(grid, AIR, 300.0, Dirichlet(300.0))
            .fill(grid.square(LENGTH / 2), WOOD, 0.0)
            .fill(grid.disc(LENGTH / 9), ALUMINIUM, 0.0))


def four_walls(grid: Grid) -> Problem:
    """Four walls at different temperatures and an aluminium disc at 400 C, air initially at 20 C."""
    walls = {"left": Dirichlet(500.0), "right": Dirichlet(300.0), "bottom": Dirichlet(0.0), "top": Dirichlet(70.0)}
    return Problem.uniform(grid, AIR, 20.0, walls).fill(grid.disc(LENGTH / 7), ALUMINIUM, 400.0)


def insulated_block(grid: Grid) -> Problem:
    """Aluminium block with insulated walls, initially hot only at the centre (Dewar flask)."""
    return Problem.uniform(grid, ALUMINIUM, 0.0, Neumann()).fill(grid.disc(LENGTH / 7), ALUMINIUM, 300.0)


def radiating_brick(grid: Grid) -> Problem:
    """Brick at 300 C whose black walls radiate towards surroundings at 25 C."""
    return Problem.uniform(grid, BRICK, 300.0, Radiation(1.0, 25.0))


MINUTE, HOUR, DAY = 60.0, 3600.0, 86400.0

CASES = {
    "hot_disc": Case("Hot aluminium disc in air, cold walls", hot_disc,
                     (0, 1 * MINUTE, 10 * MINUTE, 1 * DAY, 5 * DAY)),
    "protected_disc": Case("Cold aluminium disc protected by wood, hot air", protected_disc,
                           (0, 10 * MINUTE, 3 * HOUR, 1 * DAY, 10 * DAY)),
    "four_walls": Case("Four walls at different temperatures", four_walls,
                       (0, 1 * MINUTE, 10 * MINUTE, 1 * DAY, 20 * DAY)),
    "insulated_block": Case("Insulated aluminium block", insulated_block,
                            (0, 2, 10, 30, 5 * MINUTE)),
    "radiating_brick": Case("Hot brick radiating to surroundings at 25 °C", radiating_brick,
                            (0, 10 * MINUTE, 2 * HOUR, 12 * HOUR, 3 * DAY)),
}
