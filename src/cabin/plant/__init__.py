"""PLANT: a planted-signal testbed for portfolio-trade cost models.

>>> from cabin.plant import generate, get_world
>>> world = generate(get_world("W2"), seed=0)
>>> world.trades.head()  # observed columns plus ground truth in true_* columns
"""

from cabin.plant.config import Term, WorldConfig, with_overrides
from cabin.plant.world import World, generate, observed
from cabin.plant.worlds import WORLDS, get_world, small

__all__ = [
    "WORLDS",
    "Term",
    "World",
    "WorldConfig",
    "generate",
    "get_world",
    "observed",
    "small",
    "with_overrides",
]
