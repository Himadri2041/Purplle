from __future__ import annotations

from api.intelligence import STORE


def get_health() -> dict:
    return STORE.health()
