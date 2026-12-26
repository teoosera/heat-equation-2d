"""Temperature at the centre of the box with the scheme of the 2024 notebook and with this one."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import reference  # noqa: E402
from scipy.sparse.linalg import splu  # noqa: E402

from heat2d import CASES, HeatSolver  # noqa: E402
from heat2d.cases import DAY, LENGTH  # noqa: E402

# Diffusivities of the notebook, m^2/s. The one of brick is 100 times too large.
D = {"aluminium": 9.7e-5, "air": 1.9e-5, "brick": 5.2e-5}
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
TIMES = np.geomspace(1.0, 20 * DAY, 130)
N = 101


def original(problem, regions):
    """dT/dt = D(x, y) laplacian(T): the heat leaving a material is not the heat entering the next."""
    diffusivity = np.full((N, N), D["air"])
    for mask, material in regions:
        diffusivity[mask] = D[material]
    T, time, centre = problem.initial.copy(), 0.0, []
    for t in TIMES:
        dt = (t - time) / 10
        lu = splu(reference.matrix(diffusivity * dt / problem.grid.h ** 2))
        for _ in range(10):
            T = lu.solve(T.ravel()).reshape(N, N)
        time = t
        centre.append(T[N // 2, N // 2])
    return np.array(centre)


def main():
    plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 10,
                         "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.edgecolor": "#c2c2c2"})
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.7), sharey=True, layout="constrained")
    for ax, name, title in ((axes[0], "hot_disc", "Hot aluminium disc in air, cold walls"),
                            (axes[1], "protected_disc", "Cold disc protected by an insulator, hot air")):
        problem = CASES[name].problem(N)
        grid = problem.grid
        regions = ([(grid.disc(LENGTH / 7), "aluminium")] if name == "hot_disc" else
                   [(grid.square(LENGTH / 2), "brick"), (grid.disc(LENGTH / 9), "aluminium")])
        old = original(problem, regions)
        new = np.array([T[N // 2, N // 2] for T in HeatSolver(problem, 1.0).at(TIMES, steps=10)])
        ax.plot(TIMES, old, color=ORANGE, lw=2, label="2024 notebook")
        ax.plot(TIMES, new, color=BLUE, lw=2, label="this version")
        half = [np.interp(150, *(v[::-1] if name == "hot_disc" else v for v in (y, TIMES))) for y in (old, new)]
        print(f"{name}: 150 °C at the centre after {half[0]:.0f} s (notebook), {half[1] / 3600:.0f} h (this version)")
        ax.set(xscale="log", xlim=(1, TIMES[-1]), ylim=(0, 310))
        ax.set_xticks([1, 60, 3600, DAY, 10 * DAY], ["1 s", "1 min", "1 h", "1 d", "10 d"])
        ax.minorticks_off()
        ax.set_title(title, fontsize=10.5, loc="left", color=INK)
        ax.set_xlabel("Time")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Temperature at the centre (°C)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper left", ncols=2, frameon=False,
               labelcolor=INK)
    (ROOT / "results").mkdir(exist_ok=True)
    fig.savefig(ROOT / "results" / "comparison.png", dpi=150)


if __name__ == "__main__":
    main()
