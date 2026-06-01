from __future__ import annotations

from api.intelligence import STORE


def get_anomalies(store_id: str) -> dict:
    return STORE.anomalies(store_id)
