from __future__ import annotations

from pathlib import Path

import pytest

from dserve.data.gold import GoldExample, load_gold_dir
from dserve.providers.pricing import PriceBook, load_prices
from dserve.task.catalog import Catalog, load_catalog

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def catalog() -> Catalog:
    return load_catalog(ROOT / "config" / "catalog.yaml")


@pytest.fixture(scope="session")
def prices() -> PriceBook:
    return load_prices(ROOT / "config" / "pricing.yaml")


@pytest.fixture(scope="session")
def golds() -> list[GoldExample]:
    return load_gold_dir(ROOT / "data" / "gold")
