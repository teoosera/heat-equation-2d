"""The scheme against the original matrices and the exact solutions of a homogeneous square."""
import numpy as np
import pytest
import reference
from scipy.sparse.linalg import spsolve

from heat2d import ALUMINIUM, COPPER, Dirichlet, Grid, HeatSolver, Neumann, Problem, conduction_matrix

L = 0.5
D = ALUMINIUM.diffusivity


def mode(grid, insulated):
    X, Y = grid.mesh()
    f = np.cos if insulated else np.sin
    return f(np.pi * X / L) * f(2 * np.pi * Y / L)


RATE = D * 5 * np.pi ** 2 / L ** 2          # decay rate of both modes


@pytest.mark.parametrize("insulated, build", [(False, reference.dirichlet_matrix),
                                              (True, reference.insulated_matrix)])
def test_homogeneous_body_gives_the_original_scheme(insulated, build):
    n, dt = 13, 0.7
    grid = Grid(n, L)
    C = np.full((n, n), D * dt / grid.h ** 2)
    assert abs(build(C) - reference.matrix(C, insulated)).max() < 1e-14
    T = np.random.default_rng(0).uniform(0, 300, (n, n))
    if not insulated:
        T[[0, -1]] = T[:, [0, -1]] = 20.0
    solver = HeatSolver(Problem.uniform(grid, ALUMINIUM, T, Neumann() if insulated else Dirichlet(20.0)), dt)
    M = build(C)
    for _ in range(5):
        T = spsolve(M, T.ravel()).reshape(n, n)
        np.testing.assert_allclose(solver.step(), T, atol=1e-10)


@pytest.mark.parametrize("insulated", [False, True])
@pytest.mark.parametrize("theta, order", [(1.0, 1), (0.5, 2)])
def test_order_in_time(insulated, theta, order):
    """Against the exact solution of the equations discretised in space only."""
    grid = Grid(17, L)
    start = mode(grid, insulated)
    boundary = Neumann() if insulated else Dirichlet(0.0)
    s = np.sin(np.pi * np.array([1, 2]) * grid.h / (2 * L)) ** 2
    exact = np.exp(-D * 4 / grid.h ** 2 * s.sum() * 40.0) * start
    errors = []
    for steps in (20, 40, 80):
        solver = HeatSolver(Problem.uniform(grid, ALUMINIUM, start, boundary), 40.0 / steps, theta)
        for _ in range(steps):
            solver.step()
        errors.append(abs(solver.temperature - exact).max())
    assert np.log2(errors[1] / errors[2]) == pytest.approx(order, abs=0.08)


@pytest.mark.parametrize("insulated", [False, True])
def test_second_order_in_space(insulated):
    errors = []
    for n in (9, 17, 33):
        grid = Grid(n, L)
        start = mode(grid, insulated)
        solver = HeatSolver(Problem.uniform(grid, ALUMINIUM, start, Neumann() if insulated else Dirichlet(0.0)),
                            0.05, theta=0.5)
        for _ in range(400):
            solver.step()
        errors.append(abs(solver.temperature - np.exp(-RATE * 20.0) * start).max())
    assert np.log2(errors[1] / errors[2]) == pytest.approx(2, abs=0.05)


def test_conduction_matrix_is_symmetric_and_conservative():
    grid = Grid(20, L)
    k = np.random.default_rng(1).choice([0.02, 0.7, 400.0], (20, 20))
    K = conduction_matrix(grid, k)
    assert abs(K - K.T).max() == 0
    assert abs(K.sum(axis=0)).max() < 1e-10
    assert np.linalg.eigvalsh(K.toarray()).min() > -1e-10


def test_the_time_step_can_change():
    grid = Grid(15, L)
    problem = Problem.uniform(grid, COPPER, mode(grid, True), Neumann())
    a, b = HeatSolver(problem, 1.0), HeatSolver(problem, 5.0)
    for _ in range(10):
        a.step()
    field = list(b.at([0.0, 4.0, 10.0], steps=4))[-1]
    assert b.time == 10.0
    np.testing.assert_allclose(field, a.temperature, atol=0.02)
    with pytest.raises(ValueError):
        next(b.at([1.0]))


def test_bad_arguments():
    problem = Problem.uniform(Grid(5, L), COPPER, 0.0, Neumann())
    with pytest.raises(ValueError):
        HeatSolver(problem, 0.0)
    with pytest.raises(ValueError):
        HeatSolver(problem, 1.0, theta=0.2)
    with pytest.raises(ValueError):
        Grid(2, L)
    with pytest.raises(ValueError):
        Problem.uniform(Grid(5, L), COPPER, 0.0, {"left": Neumann()})
    with pytest.raises(TypeError):
        HeatSolver(Problem.uniform(Grid(5, L), COPPER, 0.0, "cold"), 1.0)
