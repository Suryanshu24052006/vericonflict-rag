from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from vericonflict.config import Settings
from vericonflict.pipeline import Engine


@pytest.fixture
def make_engine(tmp_path: Path) -> Iterator[Callable[..., Engine]]:
    engines: list[Engine] = []

    def make(**overrides: Any) -> Engine:
        settings = Settings(db_path=tmp_path / f"{len(engines)}.db", **overrides)
        engines.append(Engine(settings))
        return engines[-1]

    yield make
    for engine in engines:
        engine.close()
