"""Grid, boundary conditions and initial state."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from .materials import Material

SIDES = ("left", "right", "bottom", "top")   # x = 0, x = L, y = 0, y = L


@dataclass(frozen=True)
class Grid:
    """N x N nodes, the first and the last ones on the walls. ``T[i, j]`` is at (x_i, y_j).

    Every node owns the region closer to it than to the others: a full cell inside, half a
    cell on a wall, a quarter in a corner.
    """
    n: int
    length: float

    def __post_init__(self):
        if self.n < 3 or self.length <= 0:
            raise ValueError("at least 3 nodes and a positive length are required")

    @property
    def h(self) -> float:
        return self.length / (self.n - 1)

    @cached_property
    def x(self) -> np.ndarray:
        return np.linspace(0.0, self.length, self.n)

    @cached_property
    def weights(self) -> np.ndarray:
        """Fraction of h owned by each node along one direction."""
        w = np.ones(self.n)
        w[[0, -1]] = 0.5
        return w

    @cached_property
    def areas(self) -> np.ndarray:
        return np.outer(self.weights, self.weights) * self.h ** 2

    def mesh(self):
        return np.meshgrid(self.x, self.x, indexing="ij")

    def disc(self, radius: float, centre=None) -> np.ndarray:
        cx, cy = centre or (self.length / 2, self.length / 2)
        X, Y = self.mesh()
        return (X - cx) ** 2 + (Y - cy) ** 2 <= radius ** 2

    def square(self, side: float) -> np.ndarray:
        """Centred square."""
        X, Y = self.mesh()
        half = side / 2 * (1 + 1e-12)
        return np.maximum(abs(X - self.length / 2), abs(Y - self.length / 2)) <= half

    def side(self, name: str) -> tuple:
        return {"left": (0, slice(None)), "right": (-1, slice(None)),
                "bottom": (slice(None), 0), "top": (slice(None), -1)}[name]


@dataclass(frozen=True)
class Dirichlet:
    """Wall kept at a fixed temperature (degrees Celsius)."""
    temperature: float


@dataclass(frozen=True)
class Neumann:
    """Prescribed heat flux entering through the wall, W/m^2. Zero: insulated wall."""
    inflow: float = 0.0


@dataclass(frozen=True)
class Radiation:
    """Grey wall facing an environment: outgoing flux eps * sigma * (T^4 - T_env^4), in kelvin."""
    emissivity: float
    environment: float       # degrees Celsius


@dataclass
class Problem:
    """Materials, initial temperature (degrees Celsius) and one condition for each wall."""
    grid: Grid
    conductivity: np.ndarray
    heat_capacity: np.ndarray
    initial: np.ndarray
    boundaries: dict = field(default_factory=lambda: {s: Neumann() for s in SIDES})

    def __post_init__(self):
        if set(self.boundaries) != set(SIDES):
            raise ValueError(f"one boundary condition is needed for each of {SIDES}")
        shape = (self.grid.n, self.grid.n)
        for name in ("conductivity", "heat_capacity", "initial"):
            value = np.broadcast_to(np.asarray(getattr(self, name), dtype=float), shape).copy()
            if name != "initial" and value.min() <= 0:
                raise ValueError(f"{name} must be positive")
            setattr(self, name, value)

    @classmethod
    def uniform(cls, grid: Grid, material: Material, temperature: float, boundaries) -> "Problem":
        if not isinstance(boundaries, dict):
            boundaries = {s: boundaries for s in SIDES}
        return cls(grid, material.conductivity, material.heat_capacity, temperature, boundaries)

    def fill(self, region: np.ndarray, material: Material, temperature: float) -> "Problem":
        """Put a body of another material in ``region`` (boolean mask)."""
        self.conductivity[region] = material.conductivity
        self.heat_capacity[region] = material.heat_capacity
        self.initial[region] = temperature
        return self
