"""UI package for Waste_dumping_v2 (lazy package exports to keep startup fast)."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.ui.operator_menu import OperatorMenu, sanitize_stream_url, open_native_file_picker
    from app.ui.event_overlay import EventStatusOverlay

__all__ = ["OperatorMenu", "sanitize_stream_url", "open_native_file_picker", "EventStatusOverlay"]


def __getattr__(name: str):
    if name in ("OperatorMenu", "sanitize_stream_url", "open_native_file_picker"):
        from app.ui import operator_menu
        return getattr(operator_menu, name)
    if name == "EventStatusOverlay":
        from app.ui.event_overlay import EventStatusOverlay
        return EventStatusOverlay
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
