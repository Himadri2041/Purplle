from __future__ import annotations

from api.intelligence import STORE


def get_metrics(store_id: str) -> dict:
    return STORE.metrics(store_id)


def get_zone_metrics(store_id: str) -> dict:
    return STORE.heatmap(store_id).get("zones", {})
