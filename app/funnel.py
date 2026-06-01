from __future__ import annotations

from api.intelligence import STORE


def get_funnel(store_id: str) -> dict:
    return STORE.funnel(store_id)
