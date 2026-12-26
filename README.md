# Heat equation in a box with several materials

Finite-volume solver for the heat equation in a square section made of different materials,

$$\rho c\,\frac{\partial T}{\partial t}=\nabla\cdot\left(k\,\nabla T\right),$$

with fixed temperatures, prescribed heat fluxes or radiation at the walls. It started as an exam
project for the course *Metodi Computazionali* (Physics, University of Padova, 2024); this is the
revised version.

| | |
|---|---|
| ![](results/hot_disc.gif) | ![](results/protected_disc.gif) |
| Hot aluminium disc in air, cold walls | Cold disc protected by a block of wood |
| ![](results/four_walls.gif) | ![](results/radiating_brick.gif) |
| Four walls at different temperatures | Hot brick radiating to its surroundings |

Time is shown on a logarithmic scale: watch the title.

## Method

- **Space.** Nodes on a regular grid, each owning the cell around it. The heat exchanged by two
  neighbours is computed with the harmonic mean of their conductivities, so the flux is continuous
  across an interface and heat is conserved to rounding error. In a homogeneous body this is the usual
  five-point scheme, second order in space.
- **Time.** Backward Euler by default, Crank-Nicolson with `theta=0.5`. The sparse matrix is
  factorised once for each time step size.
- **Walls.** `Dirichlet(temperature)`, `Neumann(inflow)`, `Radiation(emissivity, environment)`. Radiation
  makes the problem non-linear: each step is solved by iteration with the same factorised matrix.

## Use

```bash
pip install -r requirements.txt            # Python 3.9 or later
python -m pytest                           # 29 tests, about a second
python scripts/run_cases.py                # five cases: snapshots and animations in results/
python scripts/compare_with_original.py    # figure below
```

From the root of the repository:

```python
from heat2d import AIR, COPPER, Dirichlet, Grid, HeatSolver, Problem

grid = Grid(n=101, length=0.5)                                       # metres
problem = Problem.uniform(grid, AIR, 20.0, Dirichlet(20.0))          # degrees Celsius
problem.fill(grid.disc(radius=0.05), COPPER, 200.0)
solver = HeatSolver(problem, dt=1.0)
for temperature in solver.at([60, 3600, 86400]):                     # seconds
    print(f"{temperature[50, 50]:.1f} °C at the centre")
```

[`equazione_del_calore.ipynb`](equazione_del_calore.ipynb) goes through the derivation and the five cases (in Italian).

## Checks

| Test | Result |
|---|---|
| Decay of the sine and cosine modes of the square | order 2 in space, 1 or 2 in time |
| Heat content of an insulated box with air, wood and copper | constant to 1 part in 10¹⁰ |
| Two layers in series, stationary | exact flux and interface temperature |
| Centre of a square with four different walls | mean of the four temperatures |
| Aluminium cylinder cooling in a square box of still air | time constant 87.6 h; 87.4 h from the shape factor in Incropera |
| Small radiating body | agrees with C dT/dt = −εσA(T⁴ − T₀⁴) within 0.01 °C |
| Heated on one side, radiating from the other | exact stationary profile |

## What changed since 2024

![Temperature at the centre in the two versions](results/comparison.png)

1. **Heat is conserved.** The notebook solved ∂T/∂t = D(x,y) ∇²T. With several materials this is not the
   heat equation: the heat leaving the metal is not the heat entering the air. In the first case 88% of
   the heat vanished in 50 s, before any of it reached the walls. The disc now takes 60 hours, not 14
   seconds, to cool from 300 to 150 °C, because still air is a very good insulator.
2. **The insulator insulates.** The diffusivity of brick was 100 times too large (5.2·10⁻⁵ instead of
   about 5·10⁻⁷ m²/s), more than that of air.
3. **Radiation is there.** It was announced in the text but not implemented, and the formula lacked the
   radiation received from the surroundings.
4. **Axes.** The first index is x and the second is y everywhere; before, pictures were transposed.
5. **Speed and structure.** One package instead of five copies of the same function. With 301 × 301 nodes
   the matrix is factorised once, in 0.3 s, instead of at every step.

## Limits

Heat travels by conduction only. In real air convection and radiation would cool the disc in a couple of
hours rather than in days. The section is two-dimensional: the disc is a long cylinder, not a sphere.
Properties are those at 300 K and do not depend on temperature.

Material properties: Incropera, DeWitt, Bergman and Lavine, *Fundamentals of Heat and Mass Transfer*,
appendix A.
