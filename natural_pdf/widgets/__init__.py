from .viewer import InteractiveViewerWidget

__all__ = ["InteractiveViewerWidget", "TableBuilder"]


def __getattr__(name: str):
    if name == "TableBuilder":
        from .table_builder import TableBuilder

        return TableBuilder
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
