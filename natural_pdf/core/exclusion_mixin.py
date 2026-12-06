from __future__ import annotations

import contextlib
from typing import Any, Iterator, List, Optional, Tuple, Union

ExclusionEntry = Tuple[Any, Optional[str], str]
ExclusionSpec = Union[ExclusionEntry, Tuple[Any, Optional[str]]]

__all__ = ["ExclusionEntry", "ExclusionSpec", "exclusion_evaluation_scope"]


def _supports_scope(candidate: Any) -> bool:
    return candidate is not None and callable(
        getattr(type(candidate), "_exclusion_evaluation_scope", None)
    )


def _add_page(page: Any, pages: List[Any], seen: set) -> None:
    if id(page) not in seen:
        seen.add(id(page))
        pages.append(page)


def _collect_pages(target: Any, pages: List[Any], seen: set, depth: int = 0) -> None:
    if _supports_scope(target):
        _add_page(target, pages, seen)
        return
    # Multi-page hosts (FlowRegion) list their parts; check before ``.page``,
    # which only names the first page.
    constituents = getattr(target, "constituent_regions", None)
    if isinstance(constituents, (list, tuple)):
        members: Any = constituents
    else:
        page = getattr(target, "page", None)
        if _supports_scope(page):
            _add_page(page, pages, seen)
            return
        if isinstance(target, (str, bytes, dict)) or not hasattr(type(target), "__len__"):
            # Never consume one-shot iterators the caller still needs.
            return
        members = target
    if depth >= 2:
        return
    try:
        member_list = list(members)
    except TypeError:
        return
    for member in member_list:
        _collect_pages(member, pages, seen, depth + 1)


@contextlib.contextmanager
def exclusion_evaluation_scope(*targets: Any) -> Iterator[None]:
    """Evaluate each touched page's exclusions at most once inside this block.

    ``targets`` may be pages, regions, flow regions, or collections of them.
    Hosts without a Page behind them are ignored. Scopes nest: an inner scope
    on an already scoped page reuses the outer memo.
    """

    pages: List[Any] = []
    seen: set = set()
    for target in targets:
        _collect_pages(target, pages, seen)
    with contextlib.ExitStack() as stack:
        for page in pages:
            stack.enter_context(page._exclusion_evaluation_scope())
        yield
