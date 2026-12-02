"""SQLite persistence layer for AutoAnalytics Platform."""

from backend.storage.database import (
    DEFAULT_PLATFORM_DB_PATH,
    PlatformStore,
    get_store,
)

__all__ = [
    "DEFAULT_PLATFORM_DB_PATH",
    "PlatformStore",
    "get_store",
]
