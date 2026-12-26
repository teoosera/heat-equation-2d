"""Thermal properties at about 300 K (Incropera, Fundamentals of Heat and Mass Transfer, app. A)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Material:
    """The diffusivity alone is not enough when several materials touch each other: the heat
    that crosses an interface depends on the conductivity, the temperature change it causes on
    the heat capacity."""
    name: str
    conductivity: float    # W / (m K)
    density: float         # kg / m^3
    specific_heat: float   # J / (kg K)

    @property
    def heat_capacity(self) -> float:
        """Per unit volume, J / (m^3 K)."""
        return self.density * self.specific_heat

    @property
    def diffusivity(self) -> float:
        """m^2 / s."""
        return self.conductivity / self.heat_capacity


ALUMINIUM = Material("aluminium", 237.0, 2702.0, 903.0)
COPPER = Material("copper", 401.0, 8933.0, 385.0)
WATER = Material("water", 0.613, 997.0, 4179.0)
AIR = Material("air", 0.0263, 1.161, 1007.0)
WOOD = Material("yellow pine", 0.15, 640.0, 2805.0)
BRICK = Material("common brick", 0.72, 1920.0, 835.0)
MATERIALS = (ALUMINIUM, COPPER, WATER, AIR, WOOD, BRICK)
