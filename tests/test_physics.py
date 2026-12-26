"""Several materials, prescribed fluxes and radiation against known results."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from heat2d import (AIR, ALUMINIUM, BRICK, CASES, COPPER, KELVIN, STEFAN_BOLTZMANN, WATER, WOOD, Dirichlet, Grid,
                    HeatSolver, Material, Neumann, Problem, Radiation)

L = 0.5


def steady(problem):
    """A single enormous step of backward Euler gives the stationary state (some wall must be
    kept at a fixed temperature, otherwise it depends on the initial heat content)."""
    solver = HeatSolver(problem, 1e15)
    solver.step()
    return solver.temperature


@pytest.mark.parametrize("material, diffusivity", [(ALUMINIUM, 97.1e-6), (COPPER, 117e-6), (WATER, 0.147e-6),
                                                   (AIR, 22.5e-6)])
def test_diffusivities_match_the_tables(material, diffusivity):
    assert material.diffusivity == pytest.approx(diffusivity, rel=0.01)


def test_building_materials_are_the_least_diffusive():
    assert max(WOOD.diffusivity, BRICK.diffusivity) < AIR.diffusivity / 10


def test_heat_is_conserved_inside_insulated_walls():
    grid = Grid(41, L)
    problem = (Problem.uniform(grid, AIR, 20.0, Neumann())
               .fill(grid.square(0.3), WOOD, 0.0).fill(grid.disc(0.08), COPPER, 300.0))
    solver = HeatSolver(problem, 1.0)
    start = solver.heat_content()
    for field in solver.at([1.0, 1e3, 1e6], steps=20):
        assert solver.heat_content() == pytest.approx(start, rel=1e-10)
    np.testing.assert_allclose(field, start / (problem.heat_capacity * grid.areas).sum(), rtol=1e-6)


def test_inflow_heats_the_body_at_the_right_rate():
    walls = {"left": Neumann(500.0), "right": Neumann(-100.0), "bottom": Neumann(), "top": Neumann(50.0)}
    solver = HeatSolver(Problem.uniform(Grid(21, L), BRICK, 10.0, walls), 60.0)
    start = solver.heat_content()
    for _ in range(100):
        solver.step()
    assert solver.heat_content() - start == pytest.approx(450.0 * L * 6000.0, rel=1e-9)


def test_wall_made_of_two_materials():
    """Flux and temperatures of two layers in series, with the interface half way between nodes."""
    grid = Grid(40, L)
    left = np.zeros((40, 40), dtype=bool)
    left[:15] = True
    walls = {"left": Dirichlet(100.0), "right": Dirichlet(0.0), "bottom": Neumann(), "top": Neumann()}
    T = steady(Problem.uniform(grid, WOOD, 0.0, walls).fill(left, BRICK, 0.0))
    interface = 14.5 * grid.h
    flux = 100.0 / (interface / BRICK.conductivity + (L - interface) / WOOD.conductivity)
    x = grid.x
    exact = np.where(x < interface, 100.0 - flux * x / BRICK.conductivity, flux * (L - x) / WOOD.conductivity)
    np.testing.assert_allclose(T, np.broadcast_to(exact[:, None], T.shape), atol=1e-8)


def test_centre_is_the_average_of_the_four_walls():
    walls = {"left": Dirichlet(500.0), "right": Dirichlet(300.0), "bottom": Dirichlet(0.0), "top": Dirichlet(70.0)}
    T = steady(Problem.uniform(Grid(51, L), ALUMINIUM, 20.0, walls))
    assert T[25, 25] == pytest.approx(870 / 4, abs=1e-6)
    assert T[2, 25] > 450 and T[-3, 25] < 310 and T[25, 2] < 60      # first index is x, second is y


def test_cylinder_in_a_box_cools_as_in_the_handbook():
    """Cylinder of diameter d along the axis of a square box of side w: Incropera gives the
    shape factor S = 2 pi / ln(1.08 w / d), so the time constant is C / (k S)."""
    problem = CASES["hot_disc"].problem(101)
    solver = HeatSolver(problem, 3600.0)
    history = [solver.step()[50, 50] for _ in range(100)]
    measured = -50 / np.log(history[-1] / history[-51])                # hours
    disc = problem.conductivity > 1
    capacity = (problem.heat_capacity * problem.grid.areas)[disc].sum()
    expected = capacity / (AIR.conductivity * 2 * np.pi / np.log(1.08 * 7 / 2)) / 3600
    assert measured == pytest.approx(expected, rel=0.01)


@pytest.mark.parametrize("name", list(CASES))
def test_temperature_never_leaves_the_initial_range(name):
    """No new maxima or minima: the range includes the walls and the surroundings."""
    case = CASES[name]
    problem = case.problem(41)
    solver = HeatSolver(problem, 1.0)
    outside = [b.environment for b in problem.boundaries.values() if isinstance(b, Radiation)]
    low, high = min([solver.temperature.min()] + outside), max([solver.temperature.max()] + outside)
    for T in solver.at(case.times, steps=10):
        assert low - 1e-6 <= T.min() and T.max() <= high + 1e-6


def test_small_hot_body_radiates_as_a_whole():
    """A very conductive block is isothermal: compare with C dT/dt = -4 L sigma (T^4 - T_env^4)."""
    metal = Material("ideal conductor", 1e6, 2702.0, 903.0)
    solver = HeatSolver(Problem.uniform(Grid(11, 0.02), metal, 600.0, Radiation(0.8, 25.0)), 1.0, theta=0.5)
    for _ in range(600):
        solver.step()
    environment = (25.0 + KELVIN) ** 4
    rate = 4 * 0.02 * 0.8 * STEFAN_BOLTZMANN / (metal.heat_capacity * 0.02 ** 2)
    exact = solve_ivp(lambda t, T: -rate * (T ** 4 - environment), (0, 600), [600.0 + KELVIN], rtol=1e-10,
                      atol=1e-10).y[0, -1] - KELVIN
    np.testing.assert_allclose(solver.temperature, exact, atol=0.01)


def test_wall_heated_on_one_side_and_radiating_from_the_other():
    """Stationary state: q = sigma (T^4 - T_env^4) at the radiating face, linear profile inside."""
    flux = 2000.0
    walls = {"left": Neumann(flux), "right": Radiation(0.9, 25.0), "bottom": Neumann(), "top": Neumann()}
    grid = Grid(21, L)
    solver = HeatSolver(Problem.uniform(grid, BRICK, 25.0, walls), 1e5)
    for _ in range(400):
        solver.step()
    face = (flux / (0.9 * STEFAN_BOLTZMANN) + (25.0 + KELVIN) ** 4) ** 0.25 - KELVIN
    exact = face + flux * (L - grid.x) / BRICK.conductivity
    np.testing.assert_allclose(solver.temperature, np.broadcast_to(exact[:, None], (21, 21)), rtol=1e-6)


def test_radiating_body_ends_at_the_temperature_of_the_surroundings():
    problem = Problem.uniform(Grid(11, L), ALUMINIUM, 200.0, Radiation(1.0, 25.0))
    solver = HeatSolver(problem, 3600.0)
    for _ in range(24 * 30):
        solver.step()
    np.testing.assert_allclose(solver.temperature, 25.0, atol=1e-6)
    problem = Problem.uniform(Grid(11, L), ALUMINIUM, 25.0, Radiation(1.0, 25.0))
    np.testing.assert_allclose(HeatSolver(problem, 3600.0).step(), 25.0, atol=1e-9)
