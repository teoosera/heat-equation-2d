"""Snapshots and animations of a case."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation
from PIL import Image

from .cases import Case
from .solver import HeatSolver


def format_time(seconds: float) -> str:
    for unit, size in (("d", 86400), ("h", 3600), ("min", 60)):
        if seconds >= size:
            return f"{seconds / size:.3g} {unit}"
    return f"{seconds:.3g} s"


def _interfaces(ax, problem) -> None:
    """Line where the material changes, readable on dark and on bright colours."""
    k = problem.conductivity
    if np.ptp(k) > 0:
        order = np.searchsorted(np.unique(k), k)
        x = problem.grid.x * 100
        for level in np.unique(order)[1:] - 0.5:
            ax.contour(x, x, order.T, levels=[level], colors="black", linewidths=1.8)
            ax.contour(x, x, order.T, levels=[level], colors="white", linewidths=0.7)


def _draw(ax, problem, temperature, limits):
    x = problem.grid.x * 100
    # The transpose puts the first index (x) on the horizontal axis.
    image = ax.pcolormesh(x, x, temperature.T, cmap="inferno", vmin=limits[0], vmax=limits[1],
                          shading="gouraud", rasterized=True)
    _interfaces(ax, problem)
    ax.set_aspect("equal")
    return image


def plot_snapshots(case: Case, n: int = 201, steps: int = 60):
    """One panel for each of ``case.times``."""
    problem = case.problem(n)
    solver = HeatSolver(problem, dt=1.0)
    fields = list(solver.at(case.times, steps))
    limits = min(f.min() for f in fields), max(f.max() for f in fields)
    fig, axes = plt.subplots(1, len(fields), figsize=(2.35 * len(fields) + 0.9, 2.9), sharey=True,
                             layout="compressed")
    for ax, field, time in zip(axes, fields, case.times):
        image = _draw(ax, problem, field, limits)
        ax.set_title(format_time(time), fontsize=10)
        ax.set_xlabel("x (cm)")
    axes[0].set_ylabel("y (cm)")
    fig.colorbar(image, ax=axes, label="Temperature (°C)", shrink=0.85)
    fig.suptitle(case.title, fontsize=11)
    return fig


def animate(case: Case, path, n: int = 81, frames: int = 75, fps: int = 15, dpi: int = 80) -> Path:
    """Save an animation: GIF with Pillow, any other extension with ffmpeg.

    Frames are equally spaced in the logarithm of time, because the cases go from seconds to
    days: the title shows the time.
    """
    path = Path(path)
    problem = case.problem(n)
    times = np.concatenate([[0.0], np.geomspace(case.times[1] / 10, case.times[-1], frames - 1)])
    fields = list(HeatSolver(problem, dt=1.0).at(times, steps=5))
    limits = min(f.min() for f in fields), max(f.max() for f in fields)

    fig, ax = plt.subplots(figsize=(4.6, 3.8), dpi=dpi, layout="constrained")
    image = _draw(ax, problem, fields[0], limits)
    ax.set(xlabel="x (cm)", ylabel="y (cm)")
    title = ax.set_title(format_time(0.0))
    fig.colorbar(image, ax=ax, label="Temperature (°C)")

    def update(k):
        image.set_array(fields[k].T)
        title.set_text(format_time(times[k]))
        return image, title

    if path.suffix == ".gif":
        # One palette for all the frames, taken from the colour map: no bands, no flickering.
        colours = np.vstack([image.get_cmap()(np.linspace(0, 1, 216))[:, :3], np.linspace([0] * 3, [1] * 3, 40)])
        palette = Image.new("P", (1, 1))
        palette.putpalette(np.round(255 * colours).astype(np.uint8).tobytes())
        pages = []
        for k in range(frames):
            update(k)
            fig.canvas.draw()
            pixels = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
            pages.append(pixels.quantize(palette=palette, dither=Image.Dither.NONE))
        pages[0].save(path, save_all=True, append_images=pages[1:], duration=round(1000 / fps), loop=0,
                      optimize=False)
    else:
        FuncAnimation(fig, update, frames=frames, init_func=lambda: (image, title)).save(
            path, FFMpegWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    return path
