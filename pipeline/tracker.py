from __future__ import annotations

from reid_manager import ReIDManager

Tracker = ReIDManager


def create_tracker() -> ReIDManager:
    return ReIDManager()
