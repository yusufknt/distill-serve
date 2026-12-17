"""Product catalog loaded from ``config/catalog.yaml``."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from dserve.task.schema import Sku


class CatalogItem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    sku: Sku
    en: str
    tr: str
    active: bool


class Catalog(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: int
    source: str
    items: tuple[CatalogItem, ...]

    def skus(self) -> frozenset[str]:
        return frozenset(i.sku for i in self.items)

    def get(self, sku: str) -> CatalogItem:
        for item in self.items:
            if item.sku == sku:
                return item
        raise KeyError(sku)


def load_catalog(path: Path) -> Catalog:
    catalog = Catalog.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    if len(catalog.skus()) != len(catalog.items):
        raise ValueError(f"duplicate SKU in {path}")
    return catalog
