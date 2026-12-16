from collections.abc import Callable

import pytest

from cabin.plant import World, generate, get_world, small


@pytest.fixture(scope="session")
def make_world() -> Callable[..., World]:
    """Small worlds, generated once per session."""
    cache: dict[tuple[str, int], World] = {}

    def make(name: str, seed: int = 3) -> World:
        if (name, seed) not in cache:
            cache[name, seed] = generate(small(get_world(name)), seed)
        return cache[name, seed]

    return make
