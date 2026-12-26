"""Heat equation in a square section made of different materials."""
from .cases import CASES, Case
from .materials import AIR, ALUMINIUM, BRICK, COPPER, MATERIALS, WATER, WOOD, Material
from .problem import Dirichlet, Grid, Neumann, Problem, Radiation
from .solver import KELVIN, STEFAN_BOLTZMANN, HeatSolver, conduction_matrix

__all__ = ["AIR", "ALUMINIUM", "BRICK", "COPPER", "WATER", "WOOD", "MATERIALS", "Material", "CASES", "Case",
           "Dirichlet", "Neumann", "Radiation", "Grid", "Problem", "HeatSolver", "conduction_matrix",
           "KELVIN", "STEFAN_BOLTZMANN"]
