"""Finite volumes in space, theta method in time.

    rho c dT/dt = div(k grad T)

Integrating over the cell of each node gives  C_i dT_i/dt = - sum_j G_ij (T_i - T_j) + walls,
with C_i = rho c * area and G_ij the conductance between neighbours. What leaves a cell enters
the next one, so heat is conserved exactly whatever the materials. In a homogeneous body this
is the usual five-point scheme, with ghost points on the insulated walls.
"""
from __future__ import annotations

from typing import Iterable, Iterator

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from .problem import Dirichlet, Grid, Neumann, Problem, Radiation

STEFAN_BOLTZMANN = 5.670374419e-8   # W / (m^2 K^4)
KELVIN = 273.15


def conduction_matrix(grid: Grid, conductivity: np.ndarray) -> sparse.csc_matrix:
    """Symmetric matrix K such that (K T)_i is the heat conducted out of cell i, W per metre.

    Between two nodes the conductivity is the harmonic mean, i.e. two half cells in series:
    this is what makes the heat flux continuous across an interface.
    """
    n, k, w = grid.n, conductivity, grid.weights
    index = np.arange(n * n).reshape(n, n)
    pairs = []
    for a, b, ka, kb, width in (
            (index[:-1], index[1:], k[:-1], k[1:], w[None, :]),                 # along x
            (index[:, :-1], index[:, 1:], k[:, :-1], k[:, 1:], w[:, None])):    # along y
        g = 2 * ka * kb / (ka + kb) * width
        pairs.append((a.ravel(), b.ravel(), g.ravel()))
    a, b, g = (np.concatenate(z) for z in zip(*pairs))
    return sparse.coo_matrix((np.concatenate([g, g, -g, -g]),
                              (np.concatenate([a, b, a, b]), np.concatenate([a, b, b, a]))),
                             shape=(n * n, n * n)).tocsc()


class HeatSolver:
    """Time integration of a :class:`Problem`.

    ``theta = 1`` is backward Euler (first order, never oscillates), ``theta = 0.5`` is
    Crank-Nicolson (second order, may ring after a sudden temperature jump). The matrix is
    factorised only when ``dt`` changes.
    """

    def __init__(self, problem: Problem, dt: float, theta: float = 1.0):
        if not 0.5 <= theta <= 1:
            raise ValueError("theta must be between 0.5 and 1")
        self.problem, self.theta = problem, theta
        self.time = 0.0
        self.temperature = problem.initial.copy()

        grid = problem.grid
        index = np.arange(grid.n ** 2).reshape(grid.n, grid.n)
        width = grid.weights * grid.h             # length of wall owned by each node
        fixed = np.zeros((grid.n, grid.n), dtype=bool)
        self._inflow = np.zeros(grid.n ** 2)      # W/m
        self._radiators = []                      # (nodes, emissivity * sigma * width, T_env^4)
        for side, condition in problem.boundaries.items():
            nodes = index[grid.side(side)]
            if isinstance(condition, Dirichlet):
                fixed[grid.side(side)] = True
                self.temperature[grid.side(side)] = condition.temperature
            elif isinstance(condition, Neumann):
                np.add.at(self._inflow, nodes, condition.inflow * width)
            elif isinstance(condition, Radiation):
                self._radiators.append((nodes, condition.emissivity * STEFAN_BOLTZMANN * width,
                                        (condition.environment + KELVIN) ** 4))
            else:
                raise TypeError(f"unknown boundary condition: {condition!r}")

        self._free = np.flatnonzero(~fixed.ravel())
        self._capacity = (problem.heat_capacity * grid.areas).ravel()      # J / (m K)
        self._K = conduction_matrix(grid, problem.conductivity)
        self.dt = dt

    @property
    def dt(self) -> float:
        return self._dt

    @dt.setter
    def dt(self, dt: float) -> None:
        if dt <= 0:
            raise ValueError("dt must be positive")
        self._dt = dt
        self._factorise(self.temperature.ravel())

    def _factorise(self, temperature: np.ndarray) -> None:
        """Matrix of the implicit step. The radiated power is linearised 10% above the hottest
        radiating point: the iteration of step() converges monotonically below that ceiling."""
        diagonal = self._capacity / self._dt
        self._ceiling = 1.1 * max([temperature[nodes].max() + KELVIN for nodes, _, _ in self._radiators]
                                  + [environment ** 0.25 for _, _, environment in self._radiators] + [0.0])
        for nodes, coefficient, _ in self._radiators:
            np.add.at(diagonal, nodes, self.theta * 4 * coefficient * self._ceiling ** 3)
        matrix = (sparse.diags(diagonal) + self.theta * self._K).tocsc()
        self._lu = splu(matrix[self._free][:, self._free], permc_spec="MMD_AT_PLUS_A",
                        diag_pivot_thresh=0.0, options={"SymmetricMode": True})

    def outflow(self, temperature: np.ndarray) -> np.ndarray:
        """Net heat leaving every cell by conduction and through the walls, W/m."""
        t = temperature.ravel()
        out = self._K @ t - self._inflow
        for nodes, coefficient, environment in self._radiators:
            np.add.at(out, nodes, coefficient * ((t[nodes] + KELVIN) ** 4 - environment))
        return out

    def step(self, tolerance: float = 1e-9, max_iterations: int = 200) -> np.ndarray:
        """Advance by dt. One linear solve, or a few when a wall radiates."""
        old = self.temperature.ravel()
        explicit = (1 - self.theta) * self.outflow(old) if self.theta < 1 else 0.0
        new = old.copy()
        for _ in range(max_iterations):
            residual = self._capacity / self._dt * (new - old) + self.theta * self.outflow(new) + explicit
            correction = self._lu.solve(residual[self._free])
            new[self._free] -= correction
            if not self._radiators or np.abs(correction).max() < tolerance:
                break
            if any(new[nodes].max() + KELVIN > self._ceiling for nodes, _, _ in self._radiators):
                self._factorise(new)
        else:
            raise RuntimeError("the radiation iteration did not converge")
        self.temperature = new.reshape(self.temperature.shape)
        self.time += self._dt
        return self.temperature

    def at(self, times: Iterable[float], steps: int = 50) -> Iterator[np.ndarray]:
        """Yield the temperature at each of the given (increasing) times.

        Every interval is covered by ``steps`` equal steps, so that fast transients and slow
        relaxations can be followed in the same run.
        """
        for t in times:
            if t < self.time:
                raise ValueError("times must be increasing")
            if t > self.time:
                self.dt = (t - self.time) / steps
                for _ in range(steps):
                    self.step()
                self.time = t
            yield self.temperature.copy()

    def heat_content(self) -> float:
        """Heat stored in the section with respect to 0 degrees Celsius, J per metre of depth."""
        return float((self._capacity * self.temperature.ravel()).sum())
